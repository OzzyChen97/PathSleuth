import hashlib
import numpy as np
from cohort import RUN, SEED, read_json, save_json

def patient_fold(patient):
    return int.from_bytes(hashlib.sha256(f'{SEED}/{patient}'.encode()).digest()[:8], 'big') % 5

def extend():
    cohort = read_json(RUN/'cohort.json')
    original = {r['qid']:r for r in cohort['pairs']}
    rows = cohort['questions']
    groups = {}
    for r in rows:
        groups.setdefault(r['attr'], []).append(r)
    out = []
    for r in rows:
        if r['qid'] in original:
            p = dict(original[r['qid']], historical=True)
        else:
            c = [h for h in groups[r['attr']] if h['label'] != r['label'] and h['patient'] != r['patient']]
            c = [h for h in c if h['tumor'] == r['tumor']] or c
            rng = np.random.default_rng(np.random.SeedSequence([SEED, r['qid'], 99]))
            d = c[int(rng.integers(len(c)))]
            p = dict(qid=r['qid'],donor_qid=d['qid'],source=r['slide'],donor=d['slide'],attr=r['attr'],
                     patient=r['patient'],donor_patient=d['patient'],same_tumor=d['tumor']==r['tumor'],
                     label=r['label'],donor_label=d['label'],y=r['y'],historical=False)
        p.update(sf=patient_fold(p['patient']),df=patient_fold(p['donor_patient']))
        out.append(p)
    save_json(RUN/'full_pairs.json',out)

if __name__ == '__main__':
    extend()
