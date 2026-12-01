import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import numpy as np
import torch
from patch_attribution import sha, option_log_probs, validate_runtime_source, checkpoint_sources
from paper_config import capture_directory

ROOT=Path(__file__).resolve().parents[2]


def find_span(ids,needle):
    ids,needle=list(ids),list(needle)
    hits=[i for i in range(len(ids)-len(needle)+1) if ids[i:i+len(needle)]==needle]
    if not needle or len(hits)!=1:raise ValueError('Question token span must match exactly once')
    return hits[0],hits[0]+len(needle)


def splice_span(span,image_position,k):
    if span[0]<=image_position:raise ValueError('Question must follow the image placeholder')
    return span[0]+k-1,span[1]+k-1


def question_token_span(tokenizer,prompt,question,expected_ids):
    if prompt.count(question)!=1:raise ValueError('Question must occur once in full prompt')
    start=prompt.index(question);end=start+len(question)
    encoded=tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
    if encoded['input_ids']!=list(expected_ids):raise ValueError('Reconstructed prompt differs from model input')
    offsets=encoded['offset_mapping']
    selected=[i for i,(a,b) in enumerate(offsets) if a<end and b>start]
    if not selected:raise ValueError('Empty question token span')
    lo,hi=selected[0],selected[-1]+1


    if prompt[offsets[lo][0]:start].strip() or prompt[end:offsets[hi-1][1]].strip():
        raise ValueError('Question boundary token includes other content')
    return lo,hi


def attention_rollout(attentions):
    a=attentions.float().mean(1)
    eye=torch.eye(a.shape[-1],device=a.device)
    joint=eye
    for layer in a:
        augmented=layer+eye
        augmented=augmented/augmented.sum(-1,keepdim=True)
        joint=augmented@joint
    return joint


def summarize_attention(a,p,k,question_span,readout):
    q0,q1=question_span
    if not (0<=p<p+k<=q0<q1<=readout<a.shape[-1]):raise ValueError('Invalid causal token boundaries')
    av=a[:,:,readout,p:p+k]
    qv=a[:,:,q0:q1,p:p+k]
    return {'readout_head_mass':av.sum(-1), 'question_head_mass':qv.sum(-1).mean(-1),
            'readout_slot_attention':av,'question_slot_attention':qv.mean((0,1)),
            'rollout_readout':attention_rollout(a)[readout]}


def routing_backprojection(slot_attention,routing):
    s=np.asarray(slot_attention,dtype=np.float64);w=np.asarray(routing,dtype=np.float64)
    if w.ndim!=2 or s.shape!=(w.shape[1],) or not np.isfinite(w).all() or (w<0).any():
        raise ValueError('Invalid routing matrix or slot attention')
    mass=w.sum(0)
    normalized=np.divide(w,mass[None,:],out=np.zeros_like(w),where=mass[None,:]>0)
    return normalized@s


def edge_mask(length,q0,q1,keys,dtype,device):
    if not (0<=q0<q1<=length) or not keys or min(keys)<0 or max(keys)>=q0:
        raise ValueError('Only valid earlier keys may be blocked')
    out=torch.zeros((1,1,length,length),dtype=dtype,device=device)
    future=torch.arange(length,device=device)[None,:]>torch.arange(length,device=device)[:,None]
    out.masked_fill_(future,torch.finfo(dtype).min)
    out[:,:,q0:q1,keys]=torch.finfo(dtype).min
    return out


@contextmanager
def mask_layers(layers,indices,mask):
    handles=[]
    def hook(module,args,kwargs):
        kwargs=dict(kwargs);kwargs['attention_mask']=mask
        return args,kwargs
    try:
        for i in indices:handles.append(layers[i].self_attn.register_forward_pre_hook(hook,with_kwargs=True))
        yield
    finally:
        for handle in handles:handle.remove()


def prepare(out, patch_source=None):
    previous=Path(patch_source) if patch_source else capture_directory('patch_attribution')
    old=json.loads((previous/'protocol.json').read_text())
    protocol={'version':1,'source_protocol':str(previous/'protocol.json'),
              'source_protocol_sha256':sha(previous/'protocol.json'),
              'bench':old['bench'],'bench_sha256':old['bench_sha256'],'models':old['models'],
              'cases':old['cases'],'display_qids':old['display_qids'],
              'selection':old['selection'],'display_selection':old['display_selection'],
              'target':'Original eager predicted option fixed throughout attention interventions',
              'attention':'Full prefill forward attention, no gradients needed; save every head and layer.',
              'readout':'Final prompt token predicts next option letter; processed-letter attention is stored separately.',
              'rollout':'Head mean plus identity, row-normalized, composed in forward layer order; derived diagnostic.',
              'spatial':'Attention-to-slot weights projected through normalized compressor routing; not direct pixel attention.',
              'layer_groups':{'early':list(range(7)),'middle_early':list(range(7,14)),
                              'middle_late':list(range(14,21)),'late':list(range(21,28))},
              'layer_sweep_qids':old['display_qids'],
              'flash_eager_report':'Record all probability differences and prediction disagreements, do not silently assume equivalence.'}
    out.mkdir(parents=True,exist_ok=True);p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol
    else:p.write_text(json.dumps(protocol,indent=2)+'\n')
    print('Frozen attention protocol:',[c['qid'] for c in protocol['cases']],flush=True)


def run(args):
    sys.path.insert(0,str(ROOT/'research'))
    from src.data import FeatureStore,SlideBenchDataset,collate_eval,LETTERS,format_mc_prompt
    from src.vqa_model import WSIVQA
    out=Path(args.out);protocol=json.loads((out/'protocol.json').read_text())
    assert sha(protocol['bench'])==protocol['bench_sha256']
    ckpt=Path(protocol['models'][args.model]);cfg=json.loads((ckpt.parent/'args.json').read_text())
    assert cfg['num_slots']==8 and cfg['compressor']=='tcssa' and not cfg.get('recurrent_loops',0)
    assert sha(protocol['source_protocol'])==protocol['source_protocol_sha256']
    sources=checkpoint_sources(ckpt,cfg)
    code={str(p):sha(p) for p in [Path(__file__),ROOT/'research/analysis/patch_attribution.py',
           ROOT/'research/src/data.py',ROOT/'research/src/vqa_model.py',ROOT/'research/src/compressors.py']}
    store=FeatureStore();features={c['qid']:validate_runtime_source(store,c) for c in protocol['cases']}
    model=WSIVQA(cfg['llm_path'],num_slots=8,top_k=cfg.get('top_k',2),grad_ckpt=False,attn_impl='eager',
                 proj_norm=cfg.get('proj_norm',False),proj_center=cfg.get('proj_center',False))
    model.load_trainable(str(ckpt),lora=True);model.cuda().eval().requires_grad_(False)
    base=model._base();layers=base.model.layers
    assert len(layers)==28
    ds=SlideBenchDataset(protocol['bench'],model.tokenizer,store,keep_qids=[c['qid'] for c in protocol['cases']])
    lookup={int(q):i for i,q in enumerate(ds.df['_qid'])}
    destination=out/args.model;destination.mkdir(exist_ok=True)
    head_weights=base.lm_head.weight[model.letter_ids].float()
    def backend(name):
        base.config._attn_implementation=name;base.model.config._attn_implementation=name
        for layer in layers:layer.self_attn.config._attn_implementation=name
    for case in protocol['cases']:
        qid=case['qid']
        if args.qid is not None and args.qid!=qid:continue
        record_path=destination/f'q{qid}.json'
        if record_path.exists():
            record=json.loads(record_path.read_text())
            assert record['source_sha256']==sources and record['code_sha256']==code
            assert record['protocol_sha256']==sha(out/'protocol.json')
            assert record['tensors_sha256']==sha(destination/record['tensors'])
            print('Already complete',args.model,qid,flush=True);continue
        b=collate_eval([ds[lookup[qid]]],model.pad_id)
        assert b['slide_id'][0]==case['slide_id'] and b['answer'][0]==case['answer']
        ids,att=b['input_ids'].cuda(),b['attention_mask'].cuda()
        f,fm=b['feats'].cuda(),b['feat_mask'].cuda()
        p=int((ids[0]==model.img_id).nonzero().item());k=8;nopt=b['nopt'][0]
        user=format_mc_prompt(b['question'][0],b['options'][0],ds.style)
        prompt=model.tokenizer.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
        qspan=splice_span(question_token_span(model.tokenizer,prompt,b['question'][0],ids[0].tolist()),p,k)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            vis,_,stats,slots=model.encode_visual(f,fm,return_stats=True)
            E,M,_=model.splice(ids,att,None,vis)
        length=E.shape[1];readout=length-1;assert p>=k and qspan[1]<=readout
        def forward(embeds=E,attention=M,save=False):
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                return base.model(inputs_embeds=embeds,attention_mask=attention,use_cache=False,output_attentions=save)
        def logp(o):return option_log_probs(o.last_hidden_state[:,-1],head_weights,nopt)[0].detach().cpu().numpy()
        backend('flash_attention_2');flash=forward();lp_flash=logp(flash);del flash
        backend('eager')
        qkv={key:[None]*len(layers) for key in ['query_pre_rope','key_pre_rope','value']};handles=[]
        for i,layer in enumerate(layers):
            for attr,key in [('q_proj','query_pre_rope'),('k_proj','key_pre_rope'),('v_proj','value')]:
                def capture(module,inputs,output,i=i,key=key):qkv[key][i]=output[0].detach().float().cpu().numpy()
                handles.append(getattr(layer.self_attn,attr).register_forward_hook(capture))
        try:real=forward(save=True)
        finally:
            for handle in handles:handle.remove()
        lp=logp(real);target=int(lp.argmax());y=LETTERS.index(b['answer'][0])
        raw=torch.stack([a[0].float().cpu() for a in real.attentions])
        assert raw.ndim==4 and tuple(raw.shape[2:])==(length,length)
        assert raw.triu(1).abs().max()==0
        row_error=float((raw.sum(-1)-1).abs().max())
        assert row_error<.01
        summary=summarize_attention(raw,p,k,qspan,readout)
        tensors={'attention':raw.numpy(),'routing_weights':stats['routing_w'][0].float().cpu().numpy(),
                 'slot_tokens':slots[0].float().cpu().numpy(),'visual_tokens':vis[0].float().cpu().numpy(),
                 **{key:np.stack(value) for key,value in qkv.items()},
                 **{key:value.numpy() for key,value in summary.items()}}
        tensors['question_routing_projection']=routing_backprojection(summary['question_slot_attention'].mean(0).numpy(),tensors['routing_weights'])
        tensors['readout_routing_projection']=routing_backprojection(summary['readout_slot_attention'].mean((0,1)).numpy(),tensors['routing_weights'])
        tensors['rollout_routing_projection']=routing_backprojection(summary['rollout_readout'][p:p+k].numpy(),tensors['routing_weights'])
        del real,raw

        with torch.no_grad():letter=base.get_input_embeddings()(torch.tensor([[model.letter_ids[target]]],device=E.device))
        nextE=torch.cat([E,letter],1);nextM=torch.ones(1,length+1,dtype=M.dtype,device=M.device)
        letter_out=forward(nextE,nextM,True)
        tensors['processed_letter_attention']=torch.stack([a[0,:,-1].float().cpu() for a in letter_out.attentions]).numpy()
        del letter_out
        rows=[];all_layers=list(range(len(layers)));keys=list(range(p,p+k));prefix=list(range(k))
        order=np.argsort(-summary['question_slot_attention'].mean(0).numpy(),kind='stable').tolist()
        interventions=[('all_text_visual',all_layers,p+k,length,keys),
                       ('all_text_prefix',all_layers,p+k,length,prefix),
                       ('readout_visual',all_layers,readout,length,keys),
                       ('question_visual',all_layers,qspan[0],qspan[1],keys),
                       ('top2_slots',all_layers,p+k,length,[p+j for j in order[:2]]),
                       ('bottom2_slots',all_layers,p+k,length,[p+j for j in order[-2:]])]
        for name,indices in protocol['layer_groups'].items():
            interventions.append((name+'_visual',indices,p+k,length,keys))
            interventions.append((name+'_prefix',indices,p+k,length,prefix))
        if qid in protocol['layer_sweep_qids']:
            for i in all_layers:
                interventions += [(f'layer_{i}_visual',[i],p+k,length,keys),(f'layer_{i}_prefix',[i],p+k,length,prefix)]
        for name,indices,q0,q1,blocked_keys in interventions:
            mask=edge_mask(length,q0,q1,blocked_keys,E.dtype,E.device)
            with mask_layers(layers,indices,mask):
                o=forward(save=True)
            blocked_mass=max(float(o.attentions[i][0,:,q0:q1,blocked_keys].abs().max()) for i in indices)
            assert blocked_mass==0
            lpi=logp(o);del o
            rows.append({'name':name,'layers':indices,'query_span':[q0,q1],'blocked_keys':blocked_keys,
                         'blocked_attention_max':blocked_mass,'log_probs':lpi.tolist(),
                         'pred':int(lpi.argmax()),'target_drop':float(lp[target]-lpi[target]),
                         'gt_drop':float(lp[y]-lpi[y])})
        clean=forward();lp_restored=logp(clean);del clean
        np.testing.assert_array_equal(lp,lp_restored)
        tensor_path=destination/f'q{qid}.npz'
        if tensor_path.exists():raise FileExistsError('Unfinished tensor file exists; inspect it before retrying')
        np.savez_compressed(tensor_path,**tensors)
        tokenids=ids[0].tolist()
        tokenlabels=[model.tokenizer.decode([i]) for i in tokenids[:p]]+[f'[V{i+1}]' for i in range(k)]+[model.tokenizer.decode([i]) for i in tokenids[p+1:]]
        record={**case,'model':args.model,'checkpoint':str(ckpt),'source_sha256':sources,'code_sha256':code,
                'runtime_features':features[qid],'protocol_sha256':sha(out/'protocol.json'),
                'tokens':tokenlabels,'input_ids':tokenids,'question_span':list(qspan),'visual_span':[p,p+k],
                'readout_position':readout,'processed_letter_position':length,'processed_letter':LETTERS[target],
                'nopt':nopt,'options':b['options'][0],'target':target,'gt':y,'target_text':b['options'][0][target],
                'log_probs':lp.tolist(),'flash_log_probs':lp_flash.tolist(),
                'flash_eager_max_probability_difference':float(np.abs(np.exp(lp)-np.exp(lp_flash)).max()),
                'flash_eager_same_prediction':int(lp_flash.argmax())==target,
                'attention_shape':list(tensors['attention'].shape),'attention_row_sum_max_error':row_error,
                'all_head_question_visual_mean':float(summary['question_head_mass'].mean()),
                'all_head_readout_visual_mean':float(summary['readout_head_mass'].mean()),
                'uniform_question_visual':float(np.mean(k/(np.arange(qspan[0],qspan[1])+1))),
                'uniform_readout_visual':k/length,'slot_order_by_question_attention':order,
                'restored_output_exact':True,'interventions':rows,'tensors':tensor_path.name,
                'tensors_sha256':sha(tensor_path),'torch_version':torch.__version__}
        record_path.write_text(json.dumps(record,indent=2)+'\n')
        print(f'{args.model} q{qid} shape={record["attention_shape"]} '
              f'Qvis={record["all_head_question_visual_mean"]:.4f} '
              f'drop={rows[0]["target_drop"]:.4f} '
              f'backend_dp={record["flash_eager_max_probability_difference"]:.5f} '
              f'peakGiB={torch.cuda.max_memory_allocated()/1024**3:.2f}',flush=True)


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--out',required=True)
    ap.add_argument('--patch-source',type=Path,help='Frozen patch protocol used to select cases; defaults to current paper checkpoint tag')
    ap.add_argument('--prepare',action='store_true');ap.add_argument('--model',choices=['ours','tc8']);ap.add_argument('--qid',type=int)
    args=ap.parse_args();torch.set_num_threads(4)
    if args.prepare:prepare(Path(args.out),args.patch_source)
    elif args.model:run(args)
    else:ap.error('Use --prepare or --model')


if __name__=='__main__':main()
