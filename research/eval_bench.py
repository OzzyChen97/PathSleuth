import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from functools import partial

import numpy as np
import torch
import torch.multiprocessing as _tmp
_tmp.set_sharing_strategy('file_system')
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data import FeatureStore, SlideBenchDataset, collate_eval, LETTERS
from src.vqa_model import WSIVQA


def extract_answer(text):

    text = text.strip()
    first_line = text.split('\n')[0].strip()
    tu = first_line.upper()
    if len(first_line) <= 3:
        for ch in tu:
            if ch in LETTERS:
                return ch
    m = re.match(r'^([A-D])[\.):\s]', tu)
    if m:
        return m.group(1)
    m = re.search(r'(?:ANSWER\s*(?:IS)?[:\s]*)([A-D])', tu)
    if m:
        return m.group(1)
    m = re.search(r'(?:OPTION|CHOICE)\s*([A-D])', tu)
    if m:
        return m.group(1)
    m = re.search(r'\b([A-D])\b', tu)
    if m:
        return m.group(1)
    if tu and tu[0] in LETTERS:
        return tu[0]
    return None


def _norm(s):
    s = str(s).lower().strip()
    s = re.sub(r'[\s ]+', ' ', s)
    return s.strip(' .;:,"\'')


def parse_choice(text, options):


    L = LETTERS[:len(options)]
    t = text.strip()
    if not t:
        return None, 'empty'
    first = t.split('\n')[0].strip()
    m = re.match(r'^\(?\s*([A-D])\s*(?:[\.\)\]:：,]|$|\s)', first)
    if m and m.group(1) in L and not m.group(0).startswith('(') and re.match(r'^[A-D]\s+[a-z]', first) \
            and _norm(first[m.end():]) not in [_norm(o) for o in options]:
        m = None
    if m and m.group(1) in L:
        letter = m.group(1)
        rest = _norm(first[m.end():])
        if rest:
            hits = [l for l, o in zip(L, options) if _norm(o) == rest]
            if hits and hits[0] != letter:
                return letter, 'conflict'
        return letter, 'letter'
    nt = _norm(first)
    exact = [l for l, o in zip(L, options) if _norm(o) == nt]
    if len(exact) == 1:
        return exact[0], 'text_exact'
    m = re.search(r'(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\b', t, re.I)
    if m and m.group(1).upper() in L:
        return m.group(1).upper(), 'pattern'
    nt_all = _norm(t)
    cont = [(len(_norm(o)), l) for l, o in zip(L, options) if _norm(o) and _norm(o) in nt_all]
    if cont:
        cont.sort(reverse=True)
        if len(cont) == 1 or cont[0][0] > cont[1][0]:

            best = dict((l, o) for l, o in zip(L, options))[cont[0][1]]
            if all(_norm(dict(zip(L, options))[l]) in _norm(best) for _, l in cont[1:]):
                return cont[0][1], 'text_contains'
        return None, 'ambiguous'
    return None, 'unparsed'


def feat_stats(store, slides, n=200, seed=0):
    rng = np.random.RandomState(seed)
    xs = []
    for s in rng.choice(slides, min(n, len(slides)), replace=False):
        f = np.load(store.path(s), mmap_mode='r')
        idx = rng.choice(f.shape[0], min(256, f.shape[0]), replace=False)
        xs.append(np.asarray(f[np.sort(idx)], np.float32))
    x = np.concatenate(xs)
    return torch.from_numpy(x.mean(0)), torch.from_numpy(x.std(0))


def summarize(recs, key='pred_logit'):
    out = {}
    tot = defaultdict(lambda: [0, 0])
    for r in recs:
        ok = int(r[key] == r['answer'])
        for k in ('all', 'B:' + r['broad'], 'N:' + r['narrow']):
            tot[k][0] += ok; tot[k][1] += 1
    for k, (c, n) in tot.items():
        out[k] = round(100.0 * c / n, 2)
    out['n'] = tot['all'][1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/stage2/final', help='dir with projector.pt / compressor.pt / lora_adapter')
    ap.add_argument('--llm_path', default='inputs/models/Qwen2.5-7B-Instruct')
    ap.add_argument('--bench', default='inputs/SlideChat/SlideBench-VQA-TCGA.csv')
    ap.add_argument('--cohort', default='TCGA')
    ap.add_argument('--compressor', default='tcssa')
    ap.add_argument('--num_slots', type=int, default=8)
    ap.add_argument('--top_k', type=int, default=2)
    ap.add_argument('--num_evidence', type=int, default=0)
    ap.add_argument('--proj_norm', action='store_true')
    ap.add_argument('--proj_center', action='store_true')
    ap.add_argument('--recurrent_loops', type=int, default=0)
    ap.add_argument('--recurrent_independent', action='store_true')
    ap.add_argument('--register_mode', choices=['off', 'static', 'conditioned'], default='off')
    ap.add_argument('--register_count', type=int, default=4)
    ap.add_argument('--register_width', type=int, default=128)
    ap.add_argument('--register_seed', type=int, default=43)
    ap.add_argument('--register_location', choices=['postcompress', 'precompress'], default='postcompress')
    ap.add_argument('--loop_index', type=int, default=None, help='evaluate an intermediate refiner state; 0 is the unrefined anchor')
    ap.add_argument('--modes', default='real,shuffle,shuffle_same,noise,zero,blind')
    ap.add_argument('--circular', action='store_true', help='also evaluate 4 cyclic option permutations (real only)')
    ap.add_argument('--circular_modes', default='real')
    ap.add_argument('--generate', action='store_true', help='also run greedy generation (TC-SSA protocol)')
    ap.add_argument('--style', default='tcssa')
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--max_patches', type=int, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--tag', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--blind_all', action='store_true', help='blind mode on all questions (ignore feature availability)')
    ap.add_argument('--system', default='default', choices=['default', 'none'],
                    help="default: Qwen default system prompt (= our training format); none: SlideChat xtuner (no system)")
    ap.add_argument('--max_new_tokens', type=int, default=64)
    ap.add_argument('--rep_penalty', type=float, default=1.0, help='SlideChat: 1.0 (none); TC-SSA test script: 1.2')
    args = ap.parse_args()

    loop_tag = f'_loop{args.loop_index}' if args.loop_index is not None else ''
    out_path = args.out or os.path.join(args.ckpt, f'eval_{os.path.basename(args.bench).replace(".csv","")}{args.tag}{loop_tag}.json')
    model = WSIVQA(args.llm_path, compressor=args.compressor, num_slots=args.num_slots, top_k=args.top_k, grad_ckpt=False,
                   num_evidence=args.num_evidence, proj_norm=args.proj_norm, proj_center=args.proj_center,
                   recurrent_loops=args.recurrent_loops, recurrent_independent=args.recurrent_independent,
                   register_mode=args.register_mode, register_count=args.register_count,
                   register_width=args.register_width, register_seed=args.register_seed,
                   register_location=args.register_location)
    if args.ckpt != 'none':
        model.load_trainable(args.ckpt, lora=True)
    else:
        assert args.out, '--out required with --ckpt none'
    model.cuda().eval()
    store = FeatureStore(cohort=args.cohort, max_patches=args.max_patches, per_slide=True)
    store.blind_all = args.blind_all
    import pandas as pd
    bdf = pd.read_csv(args.bench)
    slides = [s for s in bdf['Slide'].astype(str).unique() if store.exists(s)]
    stats = feat_stats(store, slides) if slides else None

    have = set(slides)
    keep_qids = None if args.blind_all else set(int(i) for i, s in enumerate(bdf['Slide'].astype(str)) if s in have)

    results = {'ckpt': args.ckpt, 'bench': args.bench, 'recurrent_loops': args.recurrent_loops,
               'recurrent_independent': args.recurrent_independent, 'loop_index': args.loop_index, 'conditions': {}}
    results['register_config'] = model.register_config
    results['visual_tokens'] = args.num_slots + (args.register_count if args.register_mode != 'off' else 0)
    records = {}
    jobs = [(m, None) for m in args.modes.split(',') if m]
    if args.circular:
        for m in args.circular_modes.split(','):
            for s in range(1, 4):
                jobs.append((m, [(j + s) % 4 for j in range(4)]))
    for mode, perm in jobs:
        name = mode if perm is None else f'{mode}_perm{perm[0]}'
        ds = SlideBenchDataset(args.bench, model.tokenizer, store, visual_mode=mode, perm=perm,
                               style=args.style, feat_stats=stats, keep_qids=keep_qids)
        ds.system = '' if args.system == 'none' else None
        if args.limit:
            ds.df = ds.df.iloc[:args.limit]
        dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=4,
                        collate_fn=partial(collate_eval, pad_id=model.pad_id))
        recs = []
        t0 = time.time()
        for b in dl:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ll, _ = model.letter_logits(b['input_ids'].cuda(), b['attention_mask'].cuda(),
                                            b['feats'].cuda(), b['feat_mask'].cuda(), loop_index=args.loop_index)
                if args.generate:
                    gens, ftok = model.generate(b['input_ids'].cuda(), b['attention_mask'].cuda(), b['feats'].cuda(),
                                                b['feat_mask'].cuda(), max_new_tokens=args.max_new_tokens,
                                                repetition_penalty=args.rep_penalty, return_first_token=True)
                else:
                    gens, ftok = [None] * len(b['idx']), [None] * len(b['idx'])
            ll = ll.float()
            for i, k in enumerate(b['nopt']):
                if k < 4:
                    ll[i, k:] = -1e4
            pl = ll.log_softmax(-1).cpu()
            for i in range(len(b['idx'])):
                r = {'idx': b['idx'][i], 'qid': b['qid'][i], 'answer': b['answer'][i], 'broad': b['broad'][i], 'narrow': b['narrow'][i],
                     'tumor': b['tumor'][i], 'slide': b['slide_id'][i],
                     'logp': [round(v, 4) for v in pl[i].tolist()],
                     'pred_logit': LETTERS[int(pl[i].argmax())]}
                if perm is not None:
                    r['perm'] = perm
                if gens[i] is not None:
                    r['gen'] = gens[i]
                    r['pred_gen'], r['parse'] = parse_choice(gens[i], b['options'][i])
                    r['pred_gen_tcssa'] = extract_answer(gens[i])
                    r['first_tok'] = model.tokenizer.decode([ftok[i]]) if ftok[i] is not None and ftok[i] >= 0 else ''
                    r['options'] = b['options'][i]
                recs.append(r)
        summ = {'logit': summarize(recs, 'pred_logit')}
        if args.generate:
            summ['gen'] = summarize(recs, 'pred_gen')
            summ['gen_tcssa_parser'] = summarize(recs, 'pred_gen_tcssa')
            import collections
            summ['parse_methods'] = dict(collections.Counter(r['parse'] for r in recs))
            summ['first_token_is_letter'] = round(100.0 * np.mean([r['first_tok'].strip() in LETTERS for r in recs]), 2)
            summ['gen_vs_logit_agree'] = round(100.0 * np.mean([r['pred_gen'] == r['pred_logit'] for r in recs]), 2)
        summ['coverage'] = ds.coverage
        results['conditions'][name] = summ
        records[name] = recs
        print(f'[{name}] logit acc={summ["logit"]["all"]} '
              + (f'gen acc={summ["gen"]["all"]} (tcssa-parser {summ["gen_tcssa_parser"]["all"]}) '
                 f'parse={summ["parse_methods"]} first_tok_letter={summ["first_token_is_letter"]} '
                 f'gen=logit {summ["gen_vs_logit_agree"]} ' if args.generate else '')
              + f'B:Micro={summ["logit"].get("B:Microscopy")} B:Diag={summ["logit"].get("B:Diagnosis")} '
              f'({time.time()-t0:.0f}s)', flush=True)
    if args.circular:
        for m in args.circular_modes.split(','):
            names = [m] + [f'{m}_perm{s}' for s in range(1, 4)]
            if all(n in records for n in names):
                maps = [{r['qid']: r for r in records[nm]} for nm in names]
                common = set.intersection(*[set(mp) for mp in maps])
                n = len(common)
                ok = sum(all(mp[q]['pred_logit'] == mp[q]['answer'] for mp in maps) for q in common)
                results['conditions'][f'{m}_circular'] = {'logit': {'all': round(100.0 * ok / n, 2), 'n': n}}
                print(f'[{m}] CircularEval acc = {100.0*ok/n:.2f}')
    json.dump(results, open(out_path, 'w'), indent=1)
    json.dump(records, open(out_path.replace('.json', '_records.json'), 'w'))
    print('saved', out_path)


if __name__ == '__main__':
    main()
