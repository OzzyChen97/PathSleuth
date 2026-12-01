from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path('runs/interventions/curves')
sys.path.insert(0, str(ROOT / 'research/analysis'))
import paper_config as config

SOURCE = ROOT / 'research/interventions'
RUNS = Path(config.RU)
RUN = RUNS / 'interventions'
BENCH = Path('inputs') / 'bench/SlideBench-Evidence-TCGA.csv'
MODELS = {'tc8': ('TC-SSA-8', Path(config.TC8), 'evp_tcssa_k8'),
          'ps8': ('PathSleuth-8', Path(config.OURS), config.TRACE_OURS)}
ORDERS = ('highest', 'lowest', 'random')
OPS = ('deletion', 'restoration')
SEED = 20261115
BOOT_SEED, BOOT_N = 20261116, 10000


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def patient_fold(pid):
    hash8 = hashlib.sha256(f'{SEED}/{pid}'.encode()).digest()[:8]
    return int.from_bytes(hash8, 'big') % 5


def audit_pairs(cohort, all_pairs):
    bench = pd.read_csv(BENCH)
    questions = cohort['questions']
    assert len(questions) == len(all_pairs) == len(bench) == 3994
    groups = defaultdict(list)
    for i, (q, p) in enumerate(zip(questions, all_pairs)):
        row = bench.loc[i]
        assert i == row.ID == q['qid'] == p['qid']
        assert q['slide'] == p['source'] == row.Slide and q['patient'] == p['patient'] == row.Slide[:12]
        assert q['attr'] == p['attr'] == row['Narrow Category'] and q['tumor'] == row.Tumor
        assert q['options'] == row[list('ABCD')].dropna().tolist() and q['question'] == row.Question
        assert q['label'] == p['label'] == row[row.Answer] and q['y'] == p['y'] == 'ABCD'.index(row.Answer)
        assert p['sf'] == patient_fold(p['patient']) and p['df'] == patient_fold(p['donor_patient'])
        groups[q['attr']].append(i)
    assert len({(q['patient'], q['attr']) for q in questions}) == len(questions)
    assert len({q['slide'] for q in questions}) == len({q['patient'] for q in questions}) == 1425
    rng = random.Random(0)
    selected = []
    for ids in groups.values():
        rng.shuffle(ids)
        selected.extend(ids[:60])
    rng.sample(range(len(questions)), 200)
    pairs = cohort['pairs']
    assert selected == [r['qid'] for r in pairs]
    assert len(pairs) == len(set(selected)) == 780
    assert set(selected) == {p['qid'] for p in all_pairs if p['historical']}
    for q, r in zip(selected, pairs):
        v = questions[q]
        pool = [i for i in groups[v['attr']] if questions[i]['label'] != v['label']
                and questions[i]['slide'] != v['slide']]
        same = [i for i in pool if questions[i]['tumor'] == v['tumor']]
        j = rng.choice(same or pool)
        d = questions[j]
        assert (r['donor_qid'], r['donor'], r['donor_label']) == (j, d['slide'], d['label'])
        assert v['patient'] != d['patient'] and r['same_tumor'] == bool(same)
        assert d['question'] == v['question'] and set(d['options']) == set(v['options'])
        assert all(all_pairs[q][k] == x for k, x in r.items())
        rnd = np.random.default_rng(np.random.SeedSequence([SEED, q])).permutation(8)
        np.testing.assert_array_equal(rnd, r['random_order'])
    return sorted(pairs, key=lambda r: r['qid'])


def audit_ranks(name, all_pairs, selected):
    bank = read(RUN / f'probes_{name}.json')
    family = defaultdict(list)
    for p in all_pairs:
        family[p['attr']].append(p)
    ranks = {}
    n_ties = 0
    supported = set()
    for g in bank:
        attr, excluding = g['attr'], set(g['excluding'])
        eligible = [p for p in family[attr] if p['sf'] not in excluding]
        counts = Counter(p['label'] for p in eligible)
        train = [p for p in eligible if counts[p['label']] >= 3]
        train_ids = {p['qid'] for p in train}
        train_patients = {p['patient'] for p in train}
        assert len(train_ids) == len(train_patients) == g['train_n']
        assert train_ids == set(g['train_qids']) and Counter(p['label'] for p in train) == g['counts']
        auc = np.asarray(g['auc'])
        assert auc.shape == (8,) and np.isfinite(auc).all() and np.all((0 <= auc) & (auc <= 1))
        np.testing.assert_array_equal(np.argsort(-auc, kind='stable'), g['order'])
        test = [p for p in family[attr] if {p['sf'], p['df']} == excluding]
        assert {p['qid'] for p in test} == set(map(int, g['results']))
        for p in test:
            q = p['qid']
            assert q not in ranks and not {p['patient'], p['donor_patient']} & train_patients
            ranks[q] = g['order']
            if q in selected:
                n_ties += len(np.unique(auc)) < 8
                supported.add((attr, tuple(sorted(excluding))))
    assert len(ranks) == len(all_pairs)
    return ranks, dict(n_attribute_fold_groups=len(supported), n_pairs_tied_auc=n_ties)


def scores(name, phase):
    with np.load(RUN / f'{phase}_{name}.npz') as z:
        q, m, lp = z['qid'], z['mask'], z['lp'].astype(np.float64)
    keys = list(zip(q.tolist(), m.tolist()))
    assert len(set(keys)) == len(keys) == len(lp) and lp.shape[1] == 4 and np.isfinite(lp).all()
    np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1., atol=3e-7, rtol=0)
    return dict(zip(keys, lp))


def agreement(old, new):
    old, new = np.asarray(old), np.asarray(new)
    diff = new - old
    return dict(n=len(diff), archive_mean=old.mean(), current_mean=new.mean(),
                mean_difference=diff.mean(), mean_absolute_difference=np.abs(diff).mean(),
                max_absolute_difference=np.abs(diff).max(), correlation=np.corrcoef(old, new)[0, 1])


def extract(name, all_pairs, pairs, checkpoint, trace, files):
    qids = {r['qid'] for r in pairs}
    ranks, audit = audit_ranks(name, all_pairs, qids)
    base = scores(name, 'endpoints')
    inner = scores(name, 'curves')
    assert set(base) == {(q, m) for q in range(len(all_pairs)) for m in [0, 255]}
    assert {q for q, m in inner} == qids and not set(base) & set(inner)
    files.update(RUN / f'{k}_{name}.{s}' for k, s in [
        ('endpoints', 'npz'), ('curves', 'npz'), ('prefix', 'npz'), ('probes', 'json')])
    files.update(checkpoint / f for f in ['compressor.pt', 'projector.pt', 'lora_adapter/adapter_model.safetensors',
                                          'lora_adapter/adapter_config.json'])
    files.update([checkpoint.parent / 'args.json', trace / 'patch.json'])
    archive = {r['qid']: r for r in read(trace / 'patch.json')}
    assert len(archive) == len(qids) and set(archive) == qids
    scores_by_mask = {**base, **inner}
    checks = defaultdict(lambda: ([], []))
    def compare(key, old, new):
        checks[key][0].append(old)
        checks[key][1].append(new)

    values = np.empty((len(pairs), 2, 3, 9))
    used = set()
    rows = []
    for i, r in enumerate(pairs):
        q, y = r['qid'], r['y']
        ref = archive[q]
        assert (ref['qid'], ref['attr'], ref['label'], ref['cf_label'], ref['y']) == (
            q, r['attr'], r['label'], r['donor_label'], y)
        nopt = ref['nopt']
        def target(mask):
            v = scores_by_mask[q, mask]
            assert 0 <= y < nopt <= 4 and (v[nopt:] < -9000).all() and (v[:nopt] > -9000).all()
            if mask not in (0, 255):
                used.add((q, mask))
            return v[y]
        real, donor = target(0), target(255)
        compare('real', ref['lp_real'][y], real)
        compare('donor', ref['lp_cf'][y], donor)
        for k in range(8):
            compare('single_deletion', ref['d_swap'][k], real - target(1 << k))
            if (q, 255 ^ (1 << k)) in inner:
                compare('single_restoration_scored', ref['d_restore'][k], target(255 ^ (1 << k)) - donor)
        for j, order in enumerate((ranks[q], ranks[q][::-1], r['random_order'])):
            assert sorted(order) == list(range(8))
            masks = np.cumsum([0] + [1 << k for k in order])
            for m, mask in enumerate(masks.tolist()):
                assert mask.bit_count() == m
                dlp, rlp = target(mask), target(255 ^ mask)
                values[i, :, j, m] = [real - dlp, rlp - donor]
                rows.append(dict(qid=q, donor_qid=r['donor_qid'], attribute=r['attr'], target='ABCD'[y],
                                 model=MODELS[name][0], order=ORDERS[j], m=m, donor_mask_delete=mask,
                                 donor_mask_restore=255 ^ mask, real_logp=real, donor_logp=donor,
                                 deletion_logp=dlp, restoration_logp=rlp))
        assert (values[i, :, :, 0] == 0).all() and (values[i, :, :, -1] == real - donor).all()

        np.testing.assert_allclose(values[i, 0, 0] + values[i, 1, 1, ::-1], real - donor, atol=1e-13)
        np.testing.assert_allclose(values[i, 0, 1] + values[i, 1, 0, ::-1], real - donor, atol=1e-13)
    assert used == set(inner)
    stats = {k: agreement(*v) for k, v in checks.items()}
    for s in stats.values():
        assert s['correlation'] > .995 and abs(s['mean_difference']) < .003
    audit.update(checkpoint=str(checkpoint), n_scored_interior_masks=len(inner),
                 archive_agreement=stats, endpoint_checks='exact at every qid / order / direction')
    return rows, values, audit


def intervals(values, pairs):


    patient = np.array([r['patient'] for r in pairs])
    patids, ix = np.unique(patient, return_inverse=True)
    n = len(patids)
    cluster = np.zeros((n, *values.shape[1:]))
    np.add.at(cluster, ix, values)
    count = np.bincount(ix)
    rng = np.random.default_rng(BOOT_SEED)
    boot = []
    for offset in range(0, BOOT_N, 200):
        indices = rng.integers(n, size=(min(200, BOOT_N-offset), n))
        freq = np.zeros((len(indices), n))
        np.add.at(freq, (np.arange(len(indices))[:, None], indices), 1)
        draw = (freq @ cluster.reshape(n, -1)) / (freq @ count)[:, None]
        boot.append(draw.reshape(len(indices), *values.shape[1:]))
    return np.concatenate(boot)


def estimate(val, draw):
    lo, hi = np.quantile(draw, [.025, .975])
    return dict(mean=float(val), ci_low=float(lo), ci_high=float(hi))


def main():
    cohort = read(RUN / 'cohort.json')
    all_pairs = read(RUN / 'full_pairs.json')
    pairs = audit_pairs(cohort, all_pairs)
    files = {BENCH, Path(__file__), ROOT / 'research/analysis/paper_config.py',
             ROOT / 'research/analysis/evidence_trace.py', ROOT / 'research/src/data.py',
             ROOT / 'research/src/vqa_model.py', ROOT / 'research/src/compressors.py',
             RUN / 'cohort.json', RUN / 'full_pairs.json'}
    files.update(SOURCE / p for p in ['protocol.txt','cohort.py','full_pairs.py','cache_prefix.py','probes.py','score.py'])
    for s, value in cohort['hashes'].items():
        assert sha(Path(s)) == value
    rows, matrices, details = [], [], {}
    for name, (display, checkpoint, trace) in MODELS.items():
        result, v, checks = extract(name, all_pairs, pairs, checkpoint, RUNS / 'trace' / trace, files)
        rows.extend(result)
        matrices.append(v)
        details[display] = checks
    a = np.stack(matrices, axis=1)
    boot = intervals(a, pairs)
    mean = a.mean(axis=0)
    curve, contrast, by_family, between = [], [], [], []
    for i, display in enumerate(v[0] for v in MODELS.values()):
        for op, oper in enumerate(OPS):
            for j, order in enumerate(ORDERS):
                for m in range(9):
                    av = mean[i, op, j, m]
                    draws = boot[:, i, op, j, m]
                    ratios = draws / boot[:, i, op, j, 8]
                    s = dict(model=display, operation=oper, order=order, m=m)
                    curve.append(dict(**s, **estimate(av, draws), fraction_of_full=av / mean[i,op,j,8],
                                      fraction_ci_low=np.quantile(ratios,.025), fraction_ci_high=np.quantile(ratios,.975)))
                    for attr in sorted(set(r['attr'] for r in pairs)):
                        subset = [k for k, r in enumerate(pairs) if r['attr'] == attr]
                        by_family.append(dict(**s, attribute=attr, n_pairs=len(subset), mean=a[subset,i,op,j,m].mean()))
            for k in (1, 2):
                for m in range(1, 8):
                    contrast.append(dict(model=display, operation=oper, m=m,
                        contrast=f'highest minus {ORDERS[k]}', **estimate(mean[i,op,0,m]-mean[i,op,k,m],
                                                 boot[:,i,op,0,m]-boot[:,i,op,k,m])))
    pd.DataFrame(rows).to_csv(OUT / 'qid_curves.csv.gz', index=False, compression={'method':'gzip','mtime':0})
    pd.DataFrame(curve).to_csv(OUT / 'curves.csv', index=False)
    pd.DataFrame(contrast).to_csv(OUT / 'paired_contrasts.csv', index=False)
    pd.DataFrame(by_family).to_csv(OUT / 'attribute_curves.csv', index=False)
    for op, oper in enumerate(OPS):
        for j, order in enumerate(ORDERS):
            for m in range(9):
                delta = mean[1,op,j,m] - mean[0,op,j,m]
                delta_boot = boot[:,1,op,j,m] - boot[:,0,op,j,m]
                fraction = mean[:,op,j,m] / mean[:,op,j,8]
                fraction_boot = boot[:,:,op,j,m] / boot[:,:,op,j,8]
                for scale, point, draws in [('nats', delta, delta_boot),
                        ('fraction of full', fraction[1]-fraction[0], fraction_boot[:,1]-fraction_boot[:,0])]:
                    between.append(dict(operation=oper, order=order, m=m, scale=scale, **estimate(point,draws)))
    pd.DataFrame(between).to_csv(OUT / 'pathsleuth_minus_tcssa.csv', index=False)
    audit = dict(questions=len(pairs), attributes=dict(Counter(r['attr'] for r in pairs)),
        source_patients=len(set(r['patient'] for r in pairs)), donor_patients=len(set(r['donor_patient'] for r in pairs)),
        same_tumor=sum(r['same_tumor'] for r in pairs), random_seed=SEED, bootstrap_draws=BOOT_N,
        bootstrap_seed=BOOT_SEED, bootstrap_unit='source patient, conditional on fixed donor, random order, and ranks',
        ranking='Descending nested-CV per-family per-slot AUC. The low-first order exactly reverses this order, including ties.',
        details=details, source_sha256={str(p):sha(p) for p in sorted(files)})
    write(OUT / 'audit.json', audit)
    print(f"{len(pairs)} questions, {len(rows)} joint path records, {len(curve)} means, {len(contrast)} paired contrasts.")


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    main()
