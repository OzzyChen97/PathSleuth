import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def checkpoint_sources(ckpt, cfg):
    ckpt = Path(ckpt)
    reader = Path(cfg['llm_path'])
    paths = [ckpt.parent / 'args.json', ckpt / 'compressor.pt', ckpt / 'projector.pt',
             *sorted((ckpt / 'lora_adapter').glob('*')), *sorted(reader.glob('*.safetensors')),
             *[reader / n for n in ['config.json', 'tokenizer.json', 'tokenizer_config.json',
                                    'special_tokens_map.json', 'model.safetensors.index.json']]]
    return {str(p): sha(p) for p in paths if p.is_file()}


def validate_runtime_source(store, case):
    index_file = Path(case['index_file'])
    if sha(index_file) != case['index_sha256']:
        raise ValueError('Frozen geometry index changed')
    index = json.loads(index_file.read_text())
    actual = Path(store.path(case['slide_id'])).resolve()
    expected = Path(index['feature_path']).resolve()
    if actual != expected or sha(actual) != case['feature_sha256']:
        raise ValueError('Runtime feature file does not match the frozen spatial index')
    coords = Path(index['coordinate_path'])
    if sha(coords) != index['source_sha256'][str(coords)]:
        raise ValueError('Coordinate rows changed since geometry indexing')
    return {'path': str(actual), 'sha256': sha(actual), 'coordinates': str(coords),
            'coordinates_sha256': sha(coords)}


def validate_interventions(record, protocol):
    kinds = ['high', 'low'] + [f'random_{i}' for i in range(protocol['random_repeats'])]
    expected = {(f, k) for f in protocol['fractions'] for k in kinds}
    rows = record['interventions']
    identities = [(r['fraction'], r['kind']) for r in rows]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError('Missing or duplicate intervention condition')
    if len({r['rows_key'] for r in rows}) != len(rows):
        raise ValueError('Intervention tensor keys must be unique')
    for r in rows:
        budget = min(record['npatch'] - 1, max(1, round(record['npatch'] * r['fraction'])))
        lp = np.asarray(r['log_probs'])
        if r['n_deleted'] != budget or lp.shape != (record['nopt'],):
            raise ValueError('Wrong intervention budget or option count')
        if not np.isfinite(lp).all() or not np.isclose(np.exp(lp).sum(), 1., atol=1e-6):
            raise ValueError('Invalid intervention probability vector')


def option_log_probs(hidden, weights, nopt):
    if not 2 <= nopt <= len(weights):
        raise ValueError('nopt must cover only the present answer options')
    with torch.autocast(hidden.device.type, enabled=False):
        return (hidden.float() @ weights[:nopt].float().T).log_softmax(-1)


def deletion_sets(scores, valid, fraction, seed, repeats=5):
    scores, valid = np.asarray(scores), np.asarray(valid, dtype=bool)
    if scores.shape != valid.shape or not np.isfinite(scores).all():
        raise ValueError('scores and validity must be finite, aligned vectors')
    rows = np.flatnonzero(valid)
    if not 0 < fraction < 1 or len(rows) < 2:
        raise ValueError('delete a nonempty proper subset of valid patches')
    count = min(len(rows) - 1, max(1, int(round(len(rows) * fraction))))
    rng = np.random.default_rng(seed)
    result = {'high': rows[np.argsort(-scores[rows], kind='stable')[:count]],
              'low': rows[np.argsort(scores[rows], kind='stable')[:count]]}
    for j in range(repeats):
        result[f'random_{j}'] = rng.choice(rows, count, replace=False)
    return result


def capture_gradients(forward, features, valid, target=None):
    x = features.detach().clone().requires_grad_(True)
    gates = valid.detach().clone().requires_grad_(True)
    lp, visual, slots, stats = forward(x, gates * valid)
    if target is None:
        target = int(lp[0].argmax())
    if not 0 <= target < lp.shape[-1]:
        raise ValueError('target is not a present option')
    gx, ga, gv, gs = torch.autograd.grad(lp[0, target], (x, gates, visual, slots))
    def array(t):
        return t.detach().float().cpu().numpy()[0]
    result = {'target': target, 'log_probs': array(lp),
              'gate_gradient': array(ga), 'feature_gradient': array(gx),
              'feature_grad_input': array((gx * x).sum(-1)),
              'visual_tokens': array(visual), 'visual_gradient': array(gv),
              'slot_tokens': array(slots), 'slot_gradient': array(gs)}
    if 'routing_w' in stats:
        result['routing_weights'] = array(stats['routing_w'])
    for key, value in result.items():
        if isinstance(value, np.ndarray) and not np.isfinite(value).all():
            raise RuntimeError(f'Nonfinite captured tensor: {key}')
    return result


def prepare(out):
    import pandas as pd
    import paper_config as pc
    bench = Path('inputs/bench/SlideBench-Evidence-TCGA.csv')
    df = pd.read_csv(bench)
    cases = []
    for index_file in sorted((ROOT / 'inputs/geometry').glob('*/index.json')):
        index = json.loads(index_file.read_text())
        rows = df[(df.Slide == index['slide_id']) & (df['Narrow Category'] == 'subtype_brca')]
        for qid, row in rows.iterrows():
            geometry = np.load(index['index_path'])
            feats = np.load(index['feature_path'], mmap_mode='r')
            coords = np.load(index['coordinate_path'])
            assert np.array_equal(geometry['feature_index'], np.arange(len(feats)))
            assert geometry['valid'].all() and np.array_equal(geometry['grid_xy'], coords)
            assert sha(index['index_path']) == index['index_sha256']
            for path in (index['feature_path'], index['coordinate_path']):
                assert sha(path) == index['source_sha256'][path]
            cases.append({'qid': int(qid), 'slide_id': index['slide_id'],
                          'patient': '-'.join(index['slide_id'].split('-')[:3]),
                          'case_id': index['case_id'], 'index_file': str(index_file),
                          'index_sha256': sha(index_file), 'geometry_sha256': index['index_sha256'],
                          'feature_sha256': sha(index['feature_path']),
                          'npatch': len(feats), 'answer': str(row['Answer']),
                          'question': str(row['Question'])})
    cases.sort(key=lambda c: c['qid'])
    assert len({c['qid'] for c in cases}) == len(cases) and cases
    protocol = {'version': 1, 'bench': str(bench), 'bench_sha256': sha(bench), 'cases': cases,
                'models': {'ours': pc.OURS, 'tc8': pc.TC8},
                'selection': 'All locally geometry-indexed subtype_brca questions, no prediction filter.',
                'target': 'Original predicted option, fixed for all interventions; ground truth also retained.',
                'fractions': [.05, .10, .20], 'random_repeats': 5, 'seed': 20261109,
                'display_qids': [318, 530],
                'display_selection': 'Existing published main and non-following cases, fixed before this inference.',
                'scope': 'Exploratory local-feature dependence; one original option order, no benchmark score or expert ROI claim.',
                'sources': {'saliency_checks': 'Sanity Checks for Saliency Maps, NeurIPS 2018'}}
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Do not change a frozen protocol'
    else:
        path.write_text(json.dumps(protocol, indent=2) + '\n')
    print(f'Frozen {len(cases)} cases: {[c["qid"] for c in cases]}', flush=True)


def run(args):
    sys.path.insert(0, str(ROOT / 'research'))
    from src.data import FeatureStore, SlideBenchDataset, collate_eval, LETTERS
    from src.vqa_model import WSIVQA
    out = Path(args.out)
    protocol = json.loads((out / 'protocol.json').read_text())
    assert sha(protocol['bench']) == protocol['bench_sha256']
    ckpt = Path(protocol['models'][args.model])
    config_file = ckpt.parent / 'args.json'
    cfg = json.loads(config_file.read_text())
    assert cfg['compressor'] == 'tcssa' and cfg['num_slots'] == 8
    assert not cfg.get('recurrent_loops', 0)
    destination = out / args.model
    destination.mkdir(exist_ok=True)
    sources = checkpoint_sources(ckpt, cfg)
    code_sources = {str(p): sha(p) for p in [Path(__file__), ROOT / 'research/src/vqa_model.py',
                    ROOT / 'research/src/compressors.py', ROOT / 'research/src/data.py']}
    store = FeatureStore()
    runtime_sources = {c['qid']: validate_runtime_source(store, c) for c in protocol['cases']}
    model = WSIVQA(cfg['llm_path'], num_slots=8, top_k=cfg.get('top_k', 2), grad_ckpt=False,
                   proj_norm=cfg.get('proj_norm', False), proj_center=cfg.get('proj_center', False))
    model.load_trainable(str(ckpt), lora=True)
    model.cuda().eval().requires_grad_(False)
    ds = SlideBenchDataset(protocol['bench'], model.tokenizer, store,
                           keep_qids=[c['qid'] for c in protocol['cases']])
    lookup = {int(q): i for i, q in enumerate(ds.df['_qid'])}
    weights = model._base().lm_head.weight[model.letter_ids].detach().float()
    for case in protocol['cases']:
        qid = case['qid']
        if args.qid is not None and qid != args.qid:
            continue
        record_path = destination / f'q{qid}.json'
        if record_path.exists():
            r = json.loads(record_path.read_text())
            assert r['protocol_sha256'] == sha(out / 'protocol.json') and r['checkpoint_sha256'] == sources
            assert r['runtime_code_sha256'] == code_sources and r['runtime_features'] == runtime_sources[qid]
            assert sha(destination / r['tensors']) == r['tensors_sha256']
            print(f'Already complete {args.model} q{qid}', flush=True)
            continue
        b = collate_eval([ds[lookup[qid]]], model.pad_id)
        assert b['slide_id'][0] == case['slide_id'] and b['answer'][0] == case['answer']
        ids, att = b['input_ids'].cuda(), b['attention_mask'].cuda()
        feats, mask = b['feats'].cuda(), b['feat_mask'].cuda()
        assert feats.shape[1] == case['npatch']
        nopt = b['nopt'][0]
        def forward(x, gates):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                vis, _, stats, slots = model.encode_visual(x, gates, return_stats=True)
                E, M, _ = model.splice(ids, att, None, vis)
                hidden = model.hidden(E, M)[:, -1]
            return option_log_probs(hidden, weights, nopt), vis, slots, stats
        captured = capture_gradients(forward, feats, mask)
        target, lp0 = captured['target'], captured['log_probs']
        y = LETTERS.index(b['answer'][0])
        interventions, row_arrays = [], {}

        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            ordinary, _ = model.letter_logits(ids, att, feats, mask)
        ordinary = ordinary[0, :nopt].float().log_softmax(-1).cpu().numpy()
        np.testing.assert_allclose(lp0, ordinary, atol=1e-5, rtol=1e-5)
        with torch.no_grad():
            for fraction in protocol['fractions']:
                sets = deletion_sets(captured['gate_gradient'], mask[0].cpu().numpy(), fraction,
                                     protocol['seed'] + qid, protocol['random_repeats'])
                for name, selected in sets.items():
                    gate = mask.clone(); gate[0, selected] = 0
                    lp = forward(feats, gate)[0][0].float().cpu().numpy()
                    key = f'delete_{fraction:.2f}_{name}'
                    row_arrays[key] = selected
                    interventions.append({'fraction': fraction, 'kind': name, 'rows_key': key,
                                          'n_deleted': len(selected), 'log_probs': lp.tolist(),
                                          'target_drop': float(lp0[target] - lp[target]),
                                          'gt_drop': float(lp0[y] - lp[y]),
                                          'pred': LETTERS[int(lp.argmax())]})

            top = deletion_sets(captured['gate_gradient'], mask[0].cpu().numpy(), .10, 0)['high']
            soft = mask.clone(); soft[0, top] -= .05
            lp_soft = forward(feats, soft)[0][0].float().cpu().numpy()
        tensor_path = destination / f'q{qid}.npz'
        np.savez_compressed(tensor_path, **{k: v for k, v in captured.items() if isinstance(v, np.ndarray)},
                            **row_arrays)
        record = {**case, 'model': args.model, 'checkpoint': str(ckpt), 'checkpoint_sha256': sources,
                  'runtime_code_sha256': code_sources, 'runtime_features': runtime_sources[qid],
                  'protocol_sha256': sha(out / 'protocol.json'), 'analysis_code_sha256': sha(__file__),
                  'target_kind': 'original_prediction', 'target': target, 'target_letter': LETTERS[target],
                  'target_text': b['options'][0][target], 'options': b['options'][0], 'nopt': nopt,
                  'gt': y, 'original_correct': target == y, 'log_probs': lp0.tolist(),
                  'tensors': tensor_path.name, 'tensors_sha256': sha(tensor_path),
                  'interventions': interventions,
                  'local_check': {'epsilon': .05, 'gradient_prediction': float(.05 * captured['gate_gradient'][top].sum()),
                                  'measured_drop': float(lp0[target] - lp_soft[target])},
                  'ordinary_api_max_error': float(np.max(np.abs(lp0 - ordinary))),
                  'gate_gradient_abs_sum': float(np.abs(captured['gate_gradient']).sum()),
                  'gate_gradient_sum': float(captured['gate_gradient'].sum()),
                  'torch_version': torch.__version__, 'device': torch.cuda.get_device_name()}
        validate_interventions(record, protocol)
        record_path.write_text(json.dumps(record, indent=2) + '\n')
        print(f'{args.model} q{qid} {record["target_text"]} correct={target == y} '
              f'drop10={interventions[7]["target_drop"]:.4f} peakGiB={torch.cuda.max_memory_allocated()/1024**3:.2f}', flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--model', choices=['ours', 'tc8'])
    parser.add_argument('--qid', type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.prepare:
        prepare(Path(args.out))
    elif args.model:
        run(args)
    else:
        parser.error('Specify --prepare or --model')


if __name__ == '__main__':
    main()
