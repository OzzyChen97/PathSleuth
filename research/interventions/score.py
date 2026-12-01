import argparse
import os
from collections import defaultdict
import random
import time

import numpy as np
import torch
from cohort import ARCHIVE, CKPT, RUN, SEED, read_json
from src.data import chat_encode, format_mc_prompt
from src.vqa_model import WSIVQA

def mask_paths(order):
    masks = [0]
    for slot in order:
        masks.append(masks[-1] | (1 << slot))
    return masks

def batches(tasks, batch_size):
    for i in range(0,len(tasks),batch_size):
        yield tasks[i:i+batch_size]

@torch.inference_mode()
def main(args):
    name=args.model
    ckpt=CKPT[name]
    train_cfg=read_json(ckpt.parent/'args.json')
    model=WSIVQA(train_cfg['llm_path'],num_slots=8,grad_ckpt=False)
    for file in ('compressor.pt','projector.pt','lora_adapter/adapter_model.safetensors'):
        assert (ckpt/file).is_file()
    model.load_trainable(str(ckpt))
    model.cuda().eval().requires_grad_(False)
    base=model._base()
    W=base.lm_head.weight[model.letter_ids].float()
    data=read_json(RUN/'cohort.json')
    pairs=read_json(RUN/'full_pairs.json')
    rows={r['qid']:r for r in data['questions']}
    cache=np.load(RUN/f'prefix_{name}.npz')
    idx={s:i for i,s in enumerate(cache['slides'])}
    V=torch.as_tensor(cache['vis'],device='cuda').to(torch.bfloat16)
    assert V.shape==(1425,8,model.llm.config.hidden_size)
    powers=torch.tensor([1<<i for i in range(8)],device='cuda')
    templates={}
    keys={}
    sr=[idx[r['source']] for r in pairs]
    dn=[idx[r['donor']] for r in pairs]
    ns=[len(rows[r['qid']]['options']) for r in pairs]
    for r in rows.values():
        key=(r['question'],tuple(r['options']))
        if key not in templates:
            prompt=format_mc_prompt(r['question'],r['options'])
            ids=torch.tensor([chat_encode(model.tokenizer,prompt)[0]],device='cuda')
            att=torch.ones_like(ids)
            E,M,_=model.splice(ids,att,None,V[0:1])
            p=(ids[0]==model.img_id).nonzero().flatten().tolist()
            assert len(p)==1 and M.all() and E.shape[1]==ids.shape[1]+7
            templates[key]=(E[0],p[0])
        keys[r['qid']]=key

    def forward(items, phase):
        lengths=defaultdict(list)
        for i,mask in items:
            lengths[templates[keys[pairs[i]['qid']]][0].shape[0]].append((i,mask))
        records=[]
        for n,item_group in enumerate(lengths.values()):
            for batch in batches(item_group,args.batch):
                ix=[i for i,_ in batch]
                masks=[m for _,m in batch]
                q=[pairs[i]['qid'] for i in ix]
                starts=torch.tensor([templates[keys[k]][1] for k in q],device='cuda')
                E=torch.stack([templates[keys[k]][0] for k in q])
                span=starts[:,None]+torch.arange(8,device='cuda')
                ar=torch.arange(len(ix),device='cuda')
                cond=(torch.tensor(masks,device='cuda')[:,None]&powers).bool()
                visual=torch.where(cond[:,:,None],V[[dn[i] for i in ix]],V[[sr[i] for i in ix]])
                E[ar[:,None],span]=visual
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    h=base.model(inputs_embeds=E,attention_mask=torch.ones(E.shape[:2],device='cuda',dtype=torch.long),use_cache=False).last_hidden_state[:,-1]
                logits=h.float()@W.T
                logits.masked_fill_(torch.arange(4,device='cuda')>=torch.tensor([ns[i] for i in ix],device='cuda')[:,None],-1e4)
                lp=logits.log_softmax(-1).cpu().numpy()
                records.extend(zip(q,masks,lp))
            print(name,phase,'bucket',n+1,'/',len(lengths),'rows',len(records),'/',len(items),flush=True)
        records.sort(key=lambda v:(v[0],v[1]))
        assert len(records)==len(items)==len({(q,m) for q,m,_ in records})
        dst=RUN/f'{phase}_{name}.npz'
        tmp=RUN/f'.{phase}_{name}.{os.getpid()}.tmp'
        with tmp.open('xb') as f:
            np.savez(f,qid=[x[0] for x in records],mask=[x[1] for x in records],lp=np.stack([x[2] for x in records]))
        os.link(tmp,dst)
        tmp.unlink()

    if not (RUN/f'endpoints_{name}.npz').exists():
        forward([(i,m) for i in range(len(pairs)) for m in (0,255)],'endpoints')
    probe_file=RUN/f'probes_{name}.json'
    while not probe_file.exists():
        time.sleep(3)

    for i in range(40):
        try:
            bank=read_json(probe_file)
            break
        except ValueError:
            time.sleep(1)
    ranks={int(q):g['order'] for g in bank for q in g['results']}
    tasks=[]
    for i,r in enumerate(pairs):
        if not r['historical']: continue
        top=ranks[r['qid']]
        if name=='sc8':
            masks={mask_paths(top)[3]}
        else:
            masks=set()
            for order in (top,top[::-1],r['random_order']):
                path=mask_paths(order)
                masks.update(path)
                masks.update(255^m for m in path)
            masks.difference_update((0,255))

            masks.update(1<<k for k in range(8))
        tasks.extend((i,m) for m in sorted(masks))
    if not (RUN/f'curves_{name}.npz').exists():
        forward(tasks,'curves')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=list(CKPT))
    p.add_argument('--batch',type=int,default=48)
    main(p.parse_args())
