import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import label_contrastive_partners

def indexed(rows):
    result = {int(r['qid']): r for r in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate question IDs')
    return result

def audit(rows, frame, expected, rotation=0):
    records = indexed(rows)
    if set(records) != set(expected):
        raise ValueError(f'Coverage mismatch: {len(records)} vs {len(expected)}')
    for q, row in records.items():
        source = frame.iloc[q]
        if row['slide'] != str(source['Slide']) or row['narrow'] != source['Narrow Category']:
            raise ValueError(f'Wrong source slide/category qid {q}')
        nopt = sum(pd.notna(source[x]) for x in 'ABCD')
        if rotation and nopt != 4:
            raise ValueError('Table1 four-order audit requires four options')
        target = 'ABCD'[('ABCD'.index(source['Answer']) - rotation) % nopt]
        if row['answer'] != target or row['pred_logit'] not in 'ABCD'[:nopt]:
            raise ValueError(f'Wrong target/options qid {q}')
        if len(row['logp']) < nopt or not np.isfinite(row['logp'][:nopt]).all():
            raise ValueError(f'Invalid scores qid {q}')
        scores = np.asarray(row['logp'][:nopt], dtype=float)
        if scores['ABCD'.index(row['pred_logit'])] < scores.max() - 1e-6:
            raise ValueError(f'Prediction does not maximize saved scores qid {q}')
        expected_perm = [(j + rotation) % 4 for j in range(4)] if rotation else None
        if row.get('perm') != expected_perm:
            raise ValueError(f'Wrong rotation metadata qid {q}')
    return records

def pair_ids(frame):
    frame = frame.copy()
    frame['_qid'] = np.arange(len(frame))
    partners = label_contrastive_partners(frame)
    key = {(str(row['Slide']), row['Narrow Category']): int(row['_qid']) for _, row in frame.iterrows()}
    pairs = [(q, key[(slide, frame.iloc[q]['Narrow Category'])]) for q, (slide, _) in partners.items()
             if (slide, frame.iloc[q]['Narrow Category']) in key]
    for a, b in pairs:
        if str(frame.iloc[a]['Slide'])[:12] == str(frame.iloc[b]['Slide'])[:12]:
            raise ValueError('Same-patient evidence pair')
    return pairs

def metrics(vqa, evidence, vr, pairs):
    maps = [indexed(vqa['real' if i == 0 else f'real_perm{i}']) for i in range(4)]
    correctness = np.array([[m[q]['pred_logit'] == m[q]['answer'] for m in maps] for q in sorted(vr)])
    ev = indexed(evidence['real'])
    ok = {q: r['pred_logit'] == r['answer'] for q, r in ev.items()}
    covered = [(a, b) for a, b in pairs if a in ok and b in ok]
    return dict(vr_accuracy=100 * float(correctness.mean()),
                vr_all_orders=100 * float(correctness.all(1).mean()),
                evidence_accuracy=100 * float(np.mean(list(ok.values()))),
                both_correct=100 * float(np.mean([ok[a] and ok[b] for a, b in covered])),
                n_vr=len(vr), n_evidence=len(ev), n_pairs=len(covered))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vqa', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--vqa-csv', type=Path, default=Path('inputs/SlideChat/SlideBench-VQA-TCGA.csv'))
    parser.add_argument('--evidence-csv', type=Path, default=Path('inputs/bench/SlideBench-Evidence-TCGA.csv'))
    parser.add_argument('--vr-ids', type=Path, default=Path('inputs/vr_questions.json'))
    args = parser.parse_args()
    vqa = json.loads(args.vqa.read_text())
    evidence = json.loads(args.evidence.read_text())
    fv = pd.read_csv(args.vqa_csv)
    fe = pd.read_csv(args.evidence_csv)
    qids = set(indexed(vqa['real']))
    for i in range(4):
        audit(vqa['real' if i == 0 else f'real_perm{i}'], fv, qids, i)
    audit(evidence['real'], fe, set(indexed(evidence['real'])))
    vr = set(json.loads(args.vr_ids.read_text())) & qids
    result = metrics(vqa, evidence, vr, pair_ids(fe))
    expected = {'n_vr': 1178, 'n_evidence': 3994, 'n_pairs': 3811}
    for field, count in expected.items():
        if result[field] != count:
            raise ValueError(f'Incomplete Table 1 coverage for {field}: {result[field]} of {count}')
    if any(q < 0 or q >= len(fe) for q in indexed(evidence['real'])) or any(q < 0 or q >= len(fv) for q in qids):
        raise ValueError('Question index outside the benchmark')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
