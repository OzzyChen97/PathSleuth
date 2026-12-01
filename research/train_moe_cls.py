import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.compressors import MaskedSlotCompressor
from src.data import FEAT_DIM, FeatureStore


class SlideClassifier(nn.Module):
    def __init__(self, num_classes, input_dim=512, num_slots=32, top_k=2):
        super().__init__()
        self.compressor = MaskedSlotCompressor(num_slots=num_slots, top_k=top_k, input_dim=input_dim)
        self.classifier = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, 512), nn.GELU(),
                                        nn.Dropout(0.3), nn.Linear(512, num_classes))

    def forward(self, x, mask=None, return_stats=False):
        if return_stats:
            tok, aux, st = self.compressor(x, mask, return_stats=True)
            return self.classifier(tok.mean(1)), aux, st
        tok, aux = self.compressor(x, mask)
        return self.classifier(tok.mean(1)), aux


def build_split(seed=0, val_frac=0.15):
    D = 'inputs/SlideChat/'
    s1 = json.load(open(D + 'SlideInstruct_train_stage1_caption.json'))
    store = FeatureStore()
    items = {}
    for x in s1:
        p = x['image'][0].lstrip('./')
        t, sid = p.split('/')[0], p.split('/')[1].replace('.csv', '')
        if store.exists(sid):
            items[sid] = t
    classes = sorted(set(items.values()))
    by_t = defaultdict(lambda: defaultdict(list))
    for sid, t in items.items():
        by_t[t]['-'.join(sid.split('-')[:3])].append(sid)
    rng = random.Random(seed)
    tr, va = [], []
    for t, pats in by_t.items():
        ps = sorted(pats); rng.shuffle(ps)
        nv = max(1, int(round(len(ps) * val_frac)))
        for i, p in enumerate(ps):
            (va if i < nv else tr).extend((sid, classes.index(t)) for sid in pats[p])
    return tr, va, classes


PRIORITY9 = {'BLCA': 'TCGA-BLCA', 'BRCA': 'TCGA-BR', 'COAD': 'TCGA-COAD', 'READ': 'TCGA-COAD', 'GBM': 'TCGA-GBM',
             'HNSC': 'TCGA-HNSC', 'LGG': 'TCGA-LGG', 'LUAD': 'TCGA-LUNG', 'LUSC': 'TCGA-LUNG', 'SKCM': 'TCGA-SKCM'}


def build_split_all(seed=0, val_frac=0.15, exclude_bench=False):


    import glob
    import pandas as pd
    store = FeatureStore()
    lm = json.load(open('inputs/TCGA_priority/label_map.json'))
    classes = sorted(lm, key=lm.get)
    pid = lambda s: '-'.join(s.split('-')[:3])
    bench_p = set()
    if exclude_bench:
        D = 'inputs/SlideChat/'
        for f in ('SlideBench-VQA-TCGA.csv', 'SlideBench-Caption-TCGA.csv'):
            bench_p |= set(map(pid, pd.read_csv(D + f)['Slide'].astype(str)))
    items = {}
    for mf in glob.glob('inputs/feats/manifest_*.tsv'):
        for l in open(mf):
            sid, t = l.rstrip('\n').split('\t')
            if store.exists(sid) and pid(sid) not in bench_p:
                items[sid] = lm[PRIORITY9.get(t, 'TCGA-Rest')]
    by_c = defaultdict(lambda: defaultdict(list))
    for sid, y in items.items():
        by_c[y][pid(sid)].append(sid)
    rng = random.Random(seed)
    tr, va = [], []
    for y, pats in by_c.items():
        ps = sorted(pats); rng.shuffle(ps)
        nv = max(1, int(round(len(ps) * val_frac)))
        for i, p in enumerate(ps):
            (va if i < nv else tr).extend((sid, y) for sid in pats[p])
    return tr, va, classes


def slot_stats(loads):

    L = loads.sum(0)
    p = L / L.sum()
    ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
    per_slide_max = float(np.mean(loads.max(1) / loads.sum(1)))
    idle = int((L < 1e-6).sum())
    per_slide_ent = np.mean([float(-(q * np.log(q + 1e-12)).sum() / np.log(len(q)))
                             for q in (loads / loads.sum(1, keepdims=True))])
    return {'global_load_entropy': round(ent, 4), 'per_slide_load_entropy': round(per_slide_ent, 4),
            'mean_max_slot_share': round(per_slide_max, 4), 'idle_slots': idle}


@torch.no_grad()
def evaluate(model, items, store, dev, ncls):
    model.eval()
    probs, ys, loads = [], [], []
    for sid, y in items:
        x = store.load(sid).unsqueeze(0).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg, _, st = model(x, return_stats=True)
        probs.append(F.softmax(lg.float(), -1)[0].cpu().numpy()); ys.append(y)
        loads.append(st['slot_load'][0].float().cpu().numpy())
    probs = np.stack(probs); ys = np.array(ys)
    try:
        auc = roc_auc_score(ys, probs, multi_class='ovr', average='macro')
    except ValueError:
        auc = float('nan')
    return {'acc': float((probs.argmax(1) == ys).mean()), 'bacc': float(balanced_accuracy_score(ys, probs.argmax(1))),
            'auc': float(auc), **slot_stats(np.stack(loads))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--num_slots', type=int, default=32)
    ap.add_argument('--top_k', type=int, default=2)
    ap.add_argument('--aux_weight', type=float, default=0.1)
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=1e-5)
    ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--max_patches', type=int, default=None)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--data', default='train10', choices=['train10', 'all9', 'all9_nobench'],
                    help='train10: 4,181 SlideInstruct slides, 10 projects; all9: all SlideChat slides, TCGA_priority '
                         '9 classes (author setting); all9_nobench: all9 minus SlideBench patients')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    dev = torch.device('cuda')
    if args.data == 'train10':
        tr, va, classes = build_split(seed=0)
    else:
        tr, va, classes = build_split_all(seed=0, exclude_bench=args.data == 'all9_nobench')
    print(f'train {len(tr)} val {len(va)} classes {classes}', flush=True)
    store = FeatureStore(max_patches=args.max_patches, seed=args.seed)
    model = SlideClassifier(len(classes), input_dim=FEAT_DIM, num_slots=args.num_slots, top_k=args.top_k).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5, min_lr=1e-6)
    best, bad, hist = -1, 0, []
    import threading, queue
    for ep in range(1, args.epochs + 1):
        model.train(); random.shuffle(tr)
        t0 = time.time(); ce_m = aux_m = 0.0
        q = queue.Queue(maxsize=16)

        def producer():
            for sid, y in tr:
                q.put((store.load(sid), y))
            q.put(None)
        th = threading.Thread(target=producer, daemon=True); th.start()
        n = 0
        while True:
            it = q.get()
            if it is None:
                break
            x, y = it
            x = x.unsqueeze(0).to(dev, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lg, aux = model(x)
                ce = F.cross_entropy(lg.float(), torch.tensor([y], device=dev))
            loss = ce + args.aux_weight * aux
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            ce_m += ce.item(); aux_m += float(aux); n += 1
        v = evaluate(model, va, store, dev, len(classes))
        v.update({'epoch': ep, 'train_ce': ce_m / n, 'train_aux': aux_m / n, 'time': time.time() - t0})
        hist.append(v)
        print(json.dumps(v), flush=True)
        sch.step(v['auc'])
        if v['auc'] > best:
            best, bad = v['auc'], 0
            torch.save({'model_state_dict': model.state_dict(), 'classes': classes, 'args': vars(args), 'val': v},
                       os.path.join(args.out, 'best_model.pth'))
        else:
            bad += 1
            if bad >= args.patience:
                break
    json.dump({'history': hist, 'best_auc': best, 'classes': classes}, open(os.path.join(args.out, 'history.json'), 'w'), indent=1)
    print('best val auc', best)


if __name__ == '__main__':
    main()
