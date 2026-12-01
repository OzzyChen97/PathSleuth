import argparse
import json
import os
import random
import sys
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as _tmp
_tmp.set_sharing_strategy('file_system')

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.data import FeatureStore, SlideBenchDataset, collate_eval, LETTERS
from src.vqa_model import WSIVQA

LSEL = list(range(0, 29, 2))


def letter_lp(model, hl, nopt):
    W = model._base().lm_head.weight[model.letter_ids].float()
    ll = hl.float() @ W.t()
    for i, k in enumerate(nopt):
        if k < 4:
            ll[i, k:] = -1e4
    return ll.log_softmax(-1)


@torch.no_grad()
def collect(args, model, ds, out):
    base = model._base()
    col = partial(collate_eval, pad_id=model.pad_id)
    df = ds.df
    H = model.llm.config.hidden_size
    K = model.compressor.num_slots
    g = torch.Generator(device='cuda').manual_seed(0)
    RP = (torch.randn(K * H, args.rp_dim, generator=g, device='cuda', dtype=torch.float16) / args.rp_dim ** 0.5)
    slides = sorted(df['Slide'].astype(str).unique())
    sidx = {s: i for i, s in enumerate(slides)}
    S = len(slides)
    raw = np.zeros((S, 512), np.float32)
    slot = np.zeros((S, K, 512), np.float16)
    load = np.zeros((S, K), np.float32)
    vis_rp = np.zeros((S, len(LSEL), args.rp_dim), np.float16)
    vis_mean = np.zeros((S, len(LSEL), H), np.float16)
    vis_norm = np.zeros((S, len(LSEL), K), np.float16)
    have_vis = np.zeros(S, bool)
    Q = len(ds)
    ans_h = np.zeros((Q, len(LSEL), H), np.float16)
    lp_real = np.zeros((Q, 4), np.float32)

    order = list(range(Q))
    for b0 in range(0, Q, args.bs):
        idx = order[b0:b0 + args.bs]
        b = col([ds[i] for i in idx])
        ids, att = b['input_ids'].cuda(), b['attention_mask'].cuda()
        feats, fm = b['feats'].cuda(), b['feat_mask'].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vis, _, st, tok = model.encode_visual(feats, fm, return_stats=True,
                                                  q_emb=model.question_embedding(ids, att) if model.uses_question else None)
            E, M, _ = model.splice(ids, att, None, vis)
            o = base.model(inputs_embeds=E, attention_mask=M, use_cache=False, output_hidden_states=True)
        hs = o.hidden_states
        last = M.sum(1) - 1
        ar = torch.arange(len(idx), device='cuda')
        for j, li in enumerate(LSEL):
            ans_h[idx, j] = hs[li][ar, last].float().cpu().numpy().astype(np.float16)
        lp_real[idx] = letter_lp(model, o.last_hidden_state[ar, last], b['nopt']).cpu().numpy()
        for r, i in enumerate(idx):
            s = sidx[b['slide_id'][r]]
            if have_vis[s]:
                continue
            p = int((ids[r] == model.img_id).nonzero()[0])
            n_real = int(fm[r].sum())
            raw[s] = (feats[r, :n_real].float().mean(0)).cpu().numpy()
            slot[s] = tok[r].float().cpu().numpy().astype(np.float16)
            load[s] = st['slot_load'][r].float().cpu().numpy() if 'slot_load' in st else 0
            for j, li in enumerate(LSEL):
                v = hs[li][r, p:p + K].float()
                vis_mean[s, j] = v.mean(0).cpu().numpy().astype(np.float16)
                vis_norm[s, j] = v.norm(dim=-1).cpu().numpy().astype(np.float16)
                vis_rp[s, j] = (v.half().reshape(1, -1) @ RP).float().cpu().numpy().astype(np.float16)[0]
            have_vis[s] = True
        if b0 % (args.bs * 50) == 0:
            print(f'collect {b0}/{Q}', flush=True)
    np.savez(os.path.join(out, 'slides.npz'), slides=np.array(slides), raw=raw, slot=slot, load=load,
             vis_rp=vis_rp, vis_mean=vis_mean, vis_norm=vis_norm)
    np.savez(os.path.join(out, 'questions.npz'), ans_h=ans_h, lp_real=lp_real, qid=df['_qid'].values,
             slide=df['Slide'].astype(str).values, attr=df['Narrow Category'].astype(str).values,
             answer=df['Answer'].astype(str).values,
             label=np.array([str(r[r['Answer']]) for _, r in df.iterrows()]))
    return slides


@torch.no_grad()
def patching(args, model, ds, out):

    col = partial(collate_eval, pad_id=model.pad_id)
    base = model._base()
    df = ds.df
    lab = [str(r[r['Answer']]) for _, r in df.iterrows()]
    rng = random.Random(0)
    by = defaultdict(list)
    for i, (a, t, l) in enumerate(zip(df['Narrow Category'], df['Tumor'], lab)):
        by[a].append((i, t, l))

    per = max(1, args.n_patch // len(by))
    qs = []
    for a, items in by.items():
        rng.shuffle(items); qs += items[:per]

    mean_tok = None
    sl = rng.sample(range(len(ds)), min(200, len(ds)))
    acc = []
    for i in sl:
        b = col([ds[i]])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            v, _ = model.visual(b['input_ids'].cuda(), b['attention_mask'].cuda(), b['feats'].cuda(), b['feat_mask'].cuda())
        acc.append(v.float())
    mean_tok = torch.cat(acc).mean(0)
    recs = []
    for n, (i, t, l) in enumerate(qs):
        a = df['Narrow Category'].iloc[i]
        cands = [j for j, tt, ll in by[a] if ll != l and tt == t and df['Slide'].iloc[j] != df['Slide'].iloc[i]]
        cands = cands or [j for j, tt, ll in by[a] if ll != l and df['Slide'].iloc[j] != df['Slide'].iloc[i]]
        if not cands:
            continue
        j = rng.choice(cands)
        bi, bj = col([ds[i]]), col([ds[j]])
        ids, att = bi['input_ids'].cuda(), bi['attention_mask'].cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vr, _ = model.visual(ids, att, bi['feats'].cuda(), bi['feat_mask'].cuda())
            vc, _ = model.visual(ids, att, bj['feats'].cuda(), bj['feat_mask'].cuda())
        K = vr.shape[1]
        V = [vr[0], vc[0], mean_tok.to(vr.dtype)]
        for k in range(K):
            x = vr[0].clone(); x[k] = vc[0, k]; V.append(x)
        for k in range(K):
            x = vc[0].clone(); x[k] = vr[0, k]; V.append(x)
        V = torch.stack(V)
        nV = V.shape[0]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            E, M, _ = model.splice(ids.repeat(nV, 1), att.repeat(nV, 1), None, V)
            h = base.model(inputs_embeds=E, attention_mask=M, use_cache=False).last_hidden_state
        last = M.sum(1) - 1
        lp = letter_lp(model, h[torch.arange(nV, device='cuda'), last], bi['nopt'] * nV).cpu().numpy()
        y = LETTERS.index(bi['answer'][0])
        recs.append({'qi': i, 'qid': int(df['_qid'].iloc[i]), 'attr': a, 'tumor': t, 'label': l, 'cf_label': lab[j],
                     'nopt': bi['nopt'][0], 'lp_real': lp[0].tolist(), 'lp_cf': lp[1].tolist(), 'lp_mean': lp[2].tolist(),
                     'd_swap': (lp[0, y] - lp[3:3 + K, y]).tolist(),
                     'd_restore': (lp[3 + K:3 + 2 * K, y] - lp[1, y]).tolist(),
                     'y': y})
        if n % 100 == 0:
            print(f'patch {n}/{len(qs)}', flush=True)
    json.dump(recs, open(os.path.join(out, 'patch.json'), 'w'))
    return recs


def attention_and_grad(args, model_eager, ds, out, qis):

    col = partial(collate_eval, pad_id=model_eager.pad_id)
    base = model_eager._base()
    emb = model_eager.llm.get_input_embeddings()
    res = []
    for i in qis[:args.n_attn]:
        b = col([ds[i]])
        ids, att = b['input_ids'].cuda(), b['attention_mask'].cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            vis, _ = model_eager.visual(ids, att, b['feats'].cuda(), b['feat_mask'].cuda())
        p = int((ids[0] == model_eager.img_id).nonzero()[0]); K = vis.shape[1]
        n = int(att[0].sum())
        txt = emb(ids[0, :n]).detach().float()
        E = torch.cat([txt[:p], vis[0].float(), txt[p + 1:]], 0).unsqueeze(0).requires_grad_(True)
        M = torch.ones(1, E.shape[1], dtype=torch.long, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = base.model(inputs_embeds=E, attention_mask=M, use_cache=False, output_attentions=True)
            hl = o.last_hidden_state[0, -1:]
        lp = letter_lp(model_eager, hl, b['nopt'])[0]
        y = LETTERS.index(b['answer'][0])
        lp[y].backward()
        gxi = (E.grad[0] * E[0]).sum(-1).abs().detach()
        att_slot = torch.stack([A[0, :, -1, p:p + K].float().mean(0) for A in o.attentions]).mean(0)
        att_tot = torch.stack([A[0, :, -1, :].float().mean(0) for A in o.attentions]).mean(0)
        res.append({'qi': int(i), 'attn_slot': att_slot.cpu().tolist(), 'attn_vis_total': float(att_slot.sum()),
                    'attn_uniform': K / E.shape[1], 'gxi_slot': gxi[p:p + K].cpu().tolist(),
                    'gxi_vis_share': float(gxi[p:p + K].sum() / gxi.sum())})
    json.dump(res, open(os.path.join(out, 'attn.json'), 'w'))
    return res


def probe_auc(X, y, n_pca=64):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    vc = pd.Series(y).value_counts()
    keep = np.isin(y, vc[vc >= 5].index)
    X, y = X[keep], y[keep]
    if len(set(y)) < 2:
        return float('nan')
    clf = make_pipeline(StandardScaler(), PCA(min(n_pca, X.shape[1], len(y) // 2), random_state=0),
                        LogisticRegression(max_iter=2000, C=0.1))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    pr = cross_val_predict(clf, X.astype(np.float32), y, cv=cv, method='predict_proba')
    cls = sorted(set(y))
    return float(roc_auc_score(y, pr[:, 1]) if len(cls) == 2 else roc_auc_score(y, pr, multi_class='ovr', labels=cls))


def analyse(args, out):
    S = np.load(os.path.join(out, 'slides.npz'), allow_pickle=True)
    Qz = np.load(os.path.join(out, 'questions.npz'), allow_pickle=True)
    sidx = {s: i for i, s in enumerate(S['slides'])}
    rep = {'layers': LSEL, 'probes': {}, 'output_acc': {}}
    attrs = [a for a in sorted(set(Qz['attr'])) if (Qz['attr'] == a).sum() >= 60]
    K = S['slot'].shape[1]
    for a in attrs:
        m = Qz['attr'] == a
        y = Qz['label'][m]
        si = np.array([sidx[s] for s in Qz['slide'][m]])
        r = {'n': int(m.sum()),
             'raw_mean': probe_auc(S['raw'][si], y),
             'slots': probe_auc(S['slot'][si].reshape(len(si), -1), y),
             'vis_layers_rp': [probe_auc(S['vis_rp'][si, j], y) for j in range(len(LSEL))],
             'answer_layers': [probe_auc(Qz['ans_h'][m, j], y) for j in range(len(LSEL))],
             'slot_k': [probe_auc(S['slot'][si, k], y, n_pca=32) for k in range(K)]}
        rep['probes'][a] = r
        pred = np.array(LETTERS)[Qz['lp_real'][m].argmax(1)]
        rep['output_acc'][a] = float(np.mean(pred == Qz['answer'][m]))
        print(a, {k: (round(v, 3) if isinstance(v, (int, float)) else [round(x, 3) for x in v]) for k, v in r.items() if k != 'slot_k'},
              'acc', round(rep['output_acc'][a], 3), flush=True)

    vn = S['vis_norm'].astype(np.float32)
    rep['vis_norm_per_layer'] = vn.mean((0, 2)).round(3).tolist()

    pf = os.path.join(out, 'patch.json')
    if os.path.exists(pf):
        P = json.load(open(pf))
        tot = np.array([r['lp_real'][r['y']] - r['lp_cf'][r['y']] for r in P])
        dsw = np.array([r['d_swap'] for r in P]); drs = np.array([r['d_restore'] for r in P])
        absd = np.abs(dsw) + 1e-9
        pnorm = absd / absd.sum(1, keepdims=True)
        eff_n = np.exp(-(pnorm * np.log(pnorm)).sum(1))
        flip_cf = np.mean([np.argmax(r['lp_real']) != np.argmax(r['lp_cf']) for r in P])
        rep['causal'] = {'n': len(P), 'total_effect_mean': float(tot.mean()), 'total_effect_median': float(np.median(tot)),
                         'frac_total_gt_0.1': float(np.mean(tot > 0.1)), 'answer_flip_rate_cf': float(flip_cf),
                         'max_single_slot_effect_mean': float(np.abs(dsw).max(1).mean()),
                         'sum_slot_effect_over_total': float(np.nanmedian(dsw.sum(1) / np.where(np.abs(tot) > 1e-3, tot, np.nan))),
                         'effective_num_slots': float(np.median(eff_n)),
                         'restore_max_mean': float(drs.max(1).mean())}

        link = {}
        for a in attrs:
            Pa = [r for r in P if r['attr'] == a]
            if len(Pa) < 10:
                continue
            ce = np.abs(np.array([r['d_swap'] for r in Pa])).mean(0)
            sk = np.array(rep['probes'][a]['slot_k'])
            from scipy.stats import spearmanr
            top = np.argsort(-np.nan_to_num(sk))[:3]
            link[a] = {'spearman_slotAUC_vs_causal': float(spearmanr(np.nan_to_num(sk), ce).correlation),
                       'causal_on_top3_informative': float(ce[top].mean()), 'causal_on_others': float(np.delete(ce, top).mean()),
                       'best_slot_auc': float(np.nanmax(sk)), 'total_effect_mean': float(np.mean([r['lp_real'][r['y']] - r['lp_cf'][r['y']] for r in Pa]))}
        rep['slot_label_vs_use'] = link
        print(json.dumps(rep['causal'], indent=1)); print(json.dumps(link, indent=1))
    af = os.path.join(out, 'attn.json')
    if os.path.exists(af) and os.path.exists(pf):
        A = {r['qi']: r for r in json.load(open(af))}
        P = {r['qi']: r for r in json.load(open(pf))}
        from scipy.stats import spearmanr
        rho_a, rho_g = [], []
        for qi in set(A) & set(P):
            ce = np.abs(P[qi]['d_swap'])
            if np.ptp(ce) > 0:
                rho_a.append(spearmanr(A[qi]['attn_slot'], ce).correlation)
                rho_g.append(spearmanr(A[qi]['gxi_slot'], ce).correlation)
        rep['attribution_vs_causal'] = {'n': len(rho_a), 'spearman_attention_vs_causal': float(np.nanmean(rho_a)),
                                        'spearman_gradxinput_vs_causal': float(np.nanmean(rho_g)),
                                        'attn_vis_total_mean': float(np.mean([r['attn_vis_total'] for r in A.values()])),
                                        'attn_uniform_mean': float(np.mean([r['attn_uniform'] for r in A.values()])),
                                        'gxi_vis_share_mean': float(np.mean([r['gxi_vis_share'] for r in A.values()]))}
        print(json.dumps(rep['attribution_vs_causal'], indent=1))
    json.dump(rep, open(os.path.join(out, 'report.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/stage2/final')
    ap.add_argument('--out', required=True)
    ap.add_argument('--llm_path', default='inputs/models/Qwen2.5-7B-Instruct')
    ap.add_argument('--bench', default='inputs/bench/SlideBench-Evidence-TCGA.csv')
    ap.add_argument('--compressor', default='tcssa')
    ap.add_argument('--num_slots', type=int, default=8)
    ap.add_argument('--num_evidence', type=int, default=0)
    ap.add_argument('--proj_norm', action='store_true')
    ap.add_argument('--proj_center', action='store_true')
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--rp_dim', type=int, default=2048)
    ap.add_argument('--n_patch', type=int, default=780)
    ap.add_argument('--n_attn', type=int, default=150)
    ap.add_argument('--steps', default='collect,patch,attn,analyse')
    ap.add_argument('--max_q', type=int, default=0, help='subsample questions (testing)')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    steps = args.steps.split(',')
    kw = dict(compressor=args.compressor, num_slots=args.num_slots, num_evidence=args.num_evidence,
              proj_norm=args.proj_norm, proj_center=args.proj_center, grad_ckpt=False)
    store = FeatureStore()
    if any(s in steps for s in ('collect', 'patch')):
        model = WSIVQA(args.llm_path, **kw); model.load_trainable(args.ckpt, lora=True); model.cuda().eval()
        ds = SlideBenchDataset(args.bench, model.tokenizer, store, visual_mode='real')
        if args.max_q:
            ds.df = ds.df.sample(n=min(args.max_q, len(ds.df)), random_state=0).reset_index(drop=True)
        if 'collect' in steps:
            collect(args, model, ds, args.out)
        if 'patch' in steps:
            patching(args, model, ds, args.out)
        del model; torch.cuda.empty_cache()
    if 'attn' in steps:
        me = WSIVQA(args.llm_path, attn_impl='eager', **kw); me.load_trainable(args.ckpt, lora=True); me.cuda().eval()
        for p in me.parameters():
            p.requires_grad_(False)
        ds = SlideBenchDataset(args.bench, me.tokenizer, store, visual_mode='real')
        if args.max_q:
            ds.df = ds.df.sample(n=min(args.max_q, len(ds.df)), random_state=0).reset_index(drop=True)
        P = json.load(open(os.path.join(args.out, 'patch.json')))
        attention_and_grad(args, me, ds, args.out, [r['qi'] for r in P])
        del me; torch.cuda.empty_cache()
    if 'analyse' in steps:
        analyse(args, args.out)


if __name__ == '__main__':
    main()
