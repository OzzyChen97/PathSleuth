import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'research'), str(ROOT / 'research/analysis')]
import paper_config

WORK = Path(__file__).resolve().parent
RUN = Path('runs/interventions')
TRACE = Path(paper_config.RU) / 'trace'
BENCH = Path('inputs/bench/SlideBench-Evidence-TCGA.csv')
CKPT = {'tc8': Path(paper_config.TC8), 'ps8': Path(paper_config.OURS), 'sc8': Path('runs/domain_reader/final')}
ARCHIVE = {'tc8': TRACE / 'evp_tcssa_k8', 'ps8': TRACE / paper_config.TRACE_OURS}
SEED = 20261115
LETTERS = 'ABCD'


def digest(path):
    sha = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def make():
    df = pd.read_csv(BENCH)
    with np.load(ARCHIVE['ps8'] / 'questions.npz', allow_pickle=True) as q:
        ids = q['qid']
        df = df.iloc[ids].copy()
        df['qid'] = ids
        assert list(q['slide']) == list(df.Slide)
        assert list(q['attr']) == list(df['Narrow Category'])
        assert list(q['answer']) == list(df.Answer)
    rows = []
    for _, r in df.iterrows():
        options = [str(r[x]) for x in LETTERS if pd.notna(r[x])]
        y = LETTERS.index(r.Answer)
        rows.append(dict(qid=int(r.qid), slide=r.Slide, patient='-'.join(r.Slide.split('-')[:3]),
                         attr=r['Narrow Category'], tumor=r.Tumor, options=options,
                         label=options[y], y=y, question=r.Question))
    assert len(rows) == len({r['qid'] for r in rows}) == 3994
    assert len({r['patient'] for r in rows}) == len({r['slide'] for r in rows})
    assert len({(r['patient'],r['attr']) for r in rows}) == len(rows)
    rng = random.Random(0)
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r['attr']].append(i)
    subset = []
    for ids in by.values():
        rng.shuffle(ids)
        subset.extend(ids[:780 // len(by)])
    rng.sample(range(len(rows)), 200)
    pairs = []
    archives = {model: read_json(path/'patch.json') for model,path in ARCHIVE.items()}
    for n,i in enumerate(subset):
        r = rows[i]
        cand = [j for j in by[r['attr']] if rows[j]['label'] != r['label'] and rows[j]['slide'] != r['slide']]
        j = rng.choice([j for j in cand if rows[j]['tumor'] == r['tumor']] or cand)
        d = rows[j]
        assert d['patient'] != r['patient']
        for recs in archives.values():
            old = recs[n]
            assert (i, r['qid'], r['attr'], r['label'], d['label'],r['y']) == (
                old['qi'],old['qid'],old['attr'],old['label'],old['cf_label'],old['y'])
        order = np.random.default_rng(np.random.SeedSequence([SEED, r['qid']])).permutation(8).tolist()
        pairs.append(dict(qid=r['qid'],donor_qid=d['qid'],source=r['slide'],donor=d['slide'],
                          patient=r['patient'],donor_patient=d['patient'],same_tumor=r['tumor']==d['tumor'],
                          attr=r['attr'],label=r['label'],donor_label=d['label'],y=r['y'],random_order=order))
    assert len(pairs) == len({r['qid'] for r in pairs}) == 780
    save_json(RUN/'cohort.json', dict(questions=rows,pairs=pairs,
              hashes={str(p):digest(p) for p in [BENCH]+[a/'patch.json' for a in ARCHIVE.values()]}))


if __name__ == '__main__':
    RUN.mkdir(parents=True, exist_ok=True)
    make()
