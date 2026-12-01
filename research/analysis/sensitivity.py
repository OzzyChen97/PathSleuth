import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from table1 import audit, pair_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bench', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    questions = pd.read_csv(args.bench)
    pairs = np.array(pair_ids(questions))
    patient = questions.Slide.str[:12].to_numpy()
    frame = pd.DataFrame({'source': patient[pairs[:, 0]], 'donor': patient[pairs[:, 1]]})
    rows = json.loads(args.model.read_text())['real']
    records = audit(rows, questions, range(len(questions)))
    correct = np.array([records[i]['pred_logit'] == records[i]['answer'] for i in range(len(questions))])
    n_correct = correct[pairs].sum(axis=1)
    frame['both_correct'] = n_correct == 2
    print('Pairs by number correct:', np.bincount(n_correct, minlength=3))
    print('pair', len(frame), 100 * frame.both_correct.mean())
    for group in ('source', 'donor'):
        print(group, frame[group].nunique(), 100 * frame.groupby(group).both_correct.mean().mean())



if __name__ == '__main__':
    main()
