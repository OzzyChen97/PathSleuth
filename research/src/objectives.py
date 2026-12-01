import random

import torch
import torch.nn as nn
import torch.nn.functional as F


def add_args(p):
    p.add_argument('--objective', default='lm', choices=['lm', 'cea', 'pw', 'pwcea', 'rea', 'rel'])
    p.add_argument('--supervision_control', default='off', choices=['off', 'aux_only', 'paired_ce', 'no_kl', 'full'],
                   help='REA matched-view control: retain full view construction/routing/forward budget; '
                        'change only supervised relation weights. All arms retain real LM and attribute loss.')
    p.add_argument('--lm_sample_mean', action='store_true',
                   help="objective lm: mean of per-sample token-mean losses (every sample weighs equally, as SlideChat's "
                        'per-device batch of 1 with gradient accumulation) instead of the token mean over the micro-batch')

    p.add_argument('--role_tokens', action='store_true', help='attribute heads read only the role token(s) of their evidence group')
    p.add_argument('--rel_w_ce', type=float, default=0.25, help='CE of the hybrid / counterfactual views to their canonical answers')
    p.add_argument('--rel_w_did', type=float, default=0.5, help='difference-in-differences margin between paired views')
    p.add_argument('--rel_margin', type=float, default=1.0, help='required log-odds shift (nats) towards the swapped-in evidence')

    p.add_argument('--rea_keep', type=float, default=0.5, help='patch keep ratio of the evidence-preserving view')
    p.add_argument('--rea_w_pre', type=float, default=0.5, help='paired-view LM loss on the preserving view')
    p.add_argument('--rea_w_kl', type=float, default=1.0, help='answer-letter KL(preserving view || sg real)')
    p.add_argument('--rea_w_alt', type=float, default=0.5, help='CE to the counterfactual slide\'s canonical answer')
    p.add_argument('--rea_w_abs', type=float, default=0.2, help='non-committal answer without evidence (evidence q.)')

    p.add_argument('--rea_w_keep', type=float, default=0.0, help='KEEP: label-matched slide (same report label) -> same answer')
    p.add_argument('--rea_w_hy', type=float, default=0.0, help='TRANSPLANT: context of A + evidence of B -> y_B; '
                                                                'context of B + evidence of A -> y_A')
    p.add_argument('--rea_hy_classes', default='0,2,3', help='evidence classes used for transplants (src/evidence.CLASSES '
                                                              'indices; 0 = tumour only: the validated locator region)')
    p.add_argument('--rea_w_perm', type=float, default=0.0,
                   help='OPTION ORDER: the same closed-form question with its options randomly permuted (evidence unchanged) '
                        '-> the same answer content: rea_w_kl * KL(sg real, re-indexed || permuted) + rea_w_pre * LM(permuted)')
    p.add_argument('--rea_pre_scope', default='all', choices=['all', 'mc'],
                   help="rows that get the preserving view: all (as in the mc_only protocol) or only closed-form rows")


    p.add_argument('--rea_alt_balance', action='store_true',
                   help='weight every ALTER row and every TRANSPLANT-alter (hya) row by w_a(y) = pi_a(y) / psi_a(y): pi_a = label '
                        'distribution of the evidence rows of attribute a, psi_a = target distribution of the view under the '
                        'partner sampler (exact, from the label pools); E_psi[w] = 1, bounds --rea_alt_wclip')
    p.add_argument('--rea_alt_wclip', default='0.2,5', help="lo,hi bounds of the --rea_alt_balance weights ('none': no clipping)")

    p.add_argument('--pw_prior_tok', default=None, help='pkl {orig_idx: per-answer-token blind NLL}')
    p.add_argument('--pw_gamma', type=float, default=1.0)
    p.add_argument('--pw_floor', type=float, default=0.1)


    p.add_argument('--epf', action='store_true')

    p.add_argument('--attr_aux_weight', type=float, default=0.0)
    p.add_argument('--attr_labels', default='inputs/bench/slide_attr_labels.json')

    p.add_argument('--cea_weight', type=float, default=0.5)
    p.add_argument('--cea_margin', type=float, default=1.0, help='required log-likelihood gap (nats) real vs counterfactual')
    p.add_argument('--cea_scope', default='mc', choices=['mc', 'all', 'evq'],
                   help="mc: answer-letter LLR on closed-form samples; all: per-token mean NLL gap on all samples; "
                        "evq: only evidence-required questions, with label-aware counterfactuals (different answer)")
    p.add_argument('--cea_neg', default='mixed', choices=['same_tumor', 'other_tumor', 'mixed'])
    p.add_argument('--prior_file', default=None, help='npy of per-sample blind NLL (text prior) for gating')
    p.add_argument('--prior_center', type=float, default=0.3)
    p.add_argument('--prior_temp', type=float, default=0.1)


class AttrHeads(nn.Module):


    def __init__(self, hidden, attrs):
        super().__init__()
        self.names = list(attrs)
        self.norm = nn.LayerNorm(hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, len(attrs[a])) for a in self.names])

    def forward(self, vis, y):
        z = self.norm(vis.float().mean(1))
        losses = []
        for i, h in enumerate(self.heads):
            m = y[:, i] >= 0
            if m.any():
                losses.append(F.cross_entropy(h(z[m]), y[m, i]))
        return torch.stack(losses).mean() if losses else vis.new_zeros(()).float()


ROLE_GROUPS = [
    ('grade / differentiation', ['grade', 'grade4', 'grade_bin', 'llm_organ_specific_grade', 'llm_differentiation']),
    ('cytology', ['llm_mitotic_activity', 'llm_nuclear_pleomorphism']),
    ('histologic type / pattern', ['subtype_brca', 'subtype_lgg', 'llm_histologic_subtype', 'llm_growth_pattern']),
    ('vascular / perineural invasion', ['lvi', 'pni', 'llm_lymphovascular_invasion', 'llm_perineural_invasion']),
    ('extent / stage', ['pT', 'pN', 'llm_depth_of_invasion', 'llm_tumor_border', 'llm_in_situ_component']),
    ('necrosis', ['necrosis', 'llm_tumor_necrosis']),
    ('immune infiltrate', ['llm_inflammatory_infiltrate']),
    ('receptor status', ['er', 'pr', 'her2'])]
ROLE_OF = {a: g for g, (_, attrs) in enumerate(ROLE_GROUPS) for a in attrs}


def role_tokens(group, K, G=len(ROLE_GROUPS)):
    per = max(1, K // G)
    return list(range(group * per, min(K, (group + 1) * per)))


class RoleAttrHeads(nn.Module):


    def __init__(self, hidden, attrs, K):
        super().__init__()
        self.names = list(attrs)
        self.K = K
        self.tok = [role_tokens(ROLE_OF[a], K) if a in ROLE_OF else list(range(K)) for a in self.names]
        self.norm = nn.LayerNorm(hidden)
        self.heads = nn.ModuleList([nn.Linear(hidden, len(attrs[a])) for a in self.names])

    def logits(self, vis):
        return [h(self.norm(vis[:, t].float().mean(1))) for h, t in zip(self.heads, self.tok)]

    def forward(self, vis, y):
        losses = []
        for i, (h, t) in enumerate(zip(self.heads, self.tok)):
            m = y[:, i] >= 0
            if m.any():
                losses.append(F.cross_entropy(h(self.norm(vis[m][:, t].float().mean(1))), y[m, i]))
        return torch.stack(losses).mean() if losses else vis.new_zeros(()).float()


def build(args, model):
    if getattr(args, 'supervision_control', 'off') != 'off':
        supervision_weights(args)
    if getattr(args, 'attr_aux_weight', 0) > 0:
        import json
        meta = json.load(open(args.attr_labels))
        args._attr_meta = meta
        if getattr(args, 'role_tokens', False):
            return RoleAttrHeads(model.llm.config.hidden_size, meta['attrs'], model.compressor.num_slots)
        return AttrHeads(model.llm.config.hidden_size, meta['attrs'])
    return None


def _balance_weights(pi, psi, lo, hi):


    r = {y: pi.get(y, 0.0) / p for y, p in psi.items() if p > 0}
    if not r:
        return {}, 1.0
    E = lambda c: sum(psi[y] * min(max(c * v, lo), hi) for y, v in r.items())
    c = 1.0 / max(sum(psi[y] * v for y, v in r.items()), 1e-12)
    if not all(lo <= c * v <= hi for v in r.values()):
        a, b = 1e-6, 1e6
        for _ in range(200):
            c = (a * b) ** 0.5
            a, b = (c, b) if E(c) < 1 else (a, c)
    return {y: min(max(c * v, lo), hi) for y, v in r.items()}, c


def _alt_balance_tables(args, ds, alt_pool, opts, lab_labels, hy_classes):


    import collections
    import os
    import numpy as np
    from .data import slide_id_from_image_path
    clip = str(getattr(args, 'rea_alt_wclip', '0.2,5')).strip().lower()
    lo, hi = (0.0, float('inf')) if clip in ('', 'none') else tuple(float(v) for v in clip.split(','))
    if not lo <= 1.0 <= hi:
        raise ValueError('--rea_alt_wclip must contain 1')
    rows = []
    for i, x in enumerate(ds.data):
        xid = str(x.get('id', ''))
        if xid.startswith(('evq::', 'llmq::')):
            s = slide_id_from_image_path(x['image'][0])
            rows.append((i, s) + alt_pool(x, xid, s))
    hya_keys, ok = None, {}
    if hy_classes:
        from concurrent.futures import ThreadPoolExecutor
        from .evidence import EV_CLASS, EvidenceLocator
        st, memo = ds.store, {}

        def nrow(sid):
            if sid not in memo:
                n = np.load(st.path(sid), mmap_mode='r').shape[0] if st.exists(sid) else None
                memo[sid] = min(n, st.max_patches) if (n is not None and st.max_patches is not None) else n
            return memo[sid]

        def hya_keys(s, a_, ans, qopts, pool_):


            cls = EV_CLASS.get(a_)
            if cls not in hy_classes or not pool_ or ans not in qopts:
                return None
            na = nrow(s) if ds.load_feats else 1
            return (s, cls, na), [(c, cls, na if nrow(c) is None else nrow(c)) for c in pool_]

        keys = set()
        for i, s, a_, ans, qopts, y_, pool_ in rows:
            k = hya_keys(s, a_, ans, qopts, pool_)
            if k is not None:
                keys.add(k[0]); keys.update(k[1])
        keys = sorted(keys)
        loc_ = EvidenceLocator()
        with ThreadPoolExecutor(16) as ex:
            ok = dict(zip(keys, ex.map(lambda k: loc_.mask(*k) is not None, keys)))
    pi = collections.defaultdict(collections.Counter)
    psi = {'cf': collections.defaultdict(collections.Counter), 'hya': collections.defaultdict(collections.Counter)}
    for i, s, a_, ans, qopts, y_, pool_ in rows:
        if y_ >= 0:
            pi[a_][y_] += 1
        if not pool_:
            continue
        for yy, n in collections.Counter(lab_labels[c][a_] for c in pool_).items():
            psi['cf'][a_][yy] += n / len(pool_)
        k = hya_keys(s, a_, ans, qopts, pool_) if hya_keys is not None else None
        if k is not None and ok[k[0]]:
            for yy, n in collections.Counter(lab_labels[c][a_] for c, kc in zip(pool_, k[1]) if ok[kc]).items():
                psi['hya'][a_][yy] += n / len(pool_)
    W, summary = {v: {} for v in psi}, {v: {} for v in psi}
    for v in psi:
        for a_, cnt in psi[v].items():
            n_pi = sum(pi[a_].values())
            if n_pi == 0:
                continue
            p = {y: n / n_pi for y, n in pi[a_].items()}
            q = {y: n / sum(cnt.values()) for y, n in cnt.items()}
            W[v][a_], k = _balance_weights(p, q, lo, hi)
            summary[v][a_] = {'n_targets': sum(cnt.values()), 'pi': p, 'psi': q, 'w': W[v][a_], 'k': k,
                              'weighted': {y: q[y] * W[v][a_][y] for y in q},
                              'n_clipped': sum(1 for y in q if not lo <= k * p.get(y, 0.0) / q[y] <= hi)}
    tab = {v: np.ones((len(ds.data), 4), dtype=np.float32) for v in psi}
    for i, s, a_, ans, qopts, y_, pool_ in rows:
        for o, l in qopts.items():
            if o in opts[a_]:
                for v in psi:
                    tab[v][i, 'ABCD'.index(l)] = W[v].get(a_, {}).get(opts[a_].index(o), 1.0)
    if int(os.environ.get('RANK', '0')) == 0:
        for v in psi:
            for a_, sm in sorted(summary[v].items()):
                ws = sm['w'].values()
                tv = 0.5 * sum(abs(sm['weighted'].get(y, 0.0) - sm['pi'].get(y, 0.0)) for y in set(sm['pi']) | set(sm['weighted']))
                tv0 = 0.5 * sum(abs(sm['psi'].get(y, 0.0) - sm['pi'].get(y, 0.0)) for y in set(sm['pi']) | set(sm['psi']))
                print(f'[rea_alt_balance] {v:3s} {a_:28s} targets {sm["n_targets"]:7.1f}  w in [{min(ws):.3f}, {max(ws):.3f}] '
                      f'clipped {sm["n_clipped"]}  TV(psi, pi) {tv0:.3f} -> TV(w psi, pi) {tv:.3f}', flush=True)
    return {v: torch.from_numpy(t) for v, t in tab.items()}, summary


_OPT_RE = None


def permuted_mc(q, a, rng):


    global _OPT_RE
    import re as _re
    if _OPT_RE is None:
        _OPT_RE = _re.compile(r'([A-D])\. (.*?)(?= [A-D]\. |$)')
    m = list(_OPT_RE.finditer(q))
    n = len(m)
    if n < 2 or [x.group(1) for x in m] != list('ABCD'[:n]):
        return None
    stem, opts = q[:m[0].start()].rstrip(), [x.group(2) for x in m]
    fmt = lambda os_: (stem + ' ' if stem else '') + ' '.join(f'{l}. {o}' for l, o in zip('ABCD', os_))
    if fmt(opts) != q:
        return None
    a = a.strip()
    if _re.fullmatch(r'[A-D]', a):
        y, with_text = 'ABCD'.index(a), False
    elif _re.fullmatch(r'[A-D]\. .+', a, _re.S) and a[0] in 'ABCD'[:n] and a[3:] == opts['ABCD'.index(a[0])]:
        y, with_text = 'ABCD'.index(a[0]), True
    else:
        return None
    if y >= n:
        return None
    pm = list(range(n))
    while pm == list(range(n)):
        rng.shuffle(pm)
    y2 = 'ABCD'[pm.index(y)]
    return fmt([opts[k] for k in pm]), (f'{y2}. {opts[y]}' if with_text else y2), pm + list(range(n, 4)), n


def attach_dataset(args, ds, store):

    need_cf = args.objective in ('cea', 'pwcea', 'rea', 'rel')
    if args.objective in ('rea', 'rel'):
        args.cea_scope = 'evq'
    need_tok = args.objective in ('pw', 'pwcea')
    need_attr = getattr(args, 'attr_aux_weight', 0) > 0
    need_epf = getattr(args, 'epf', False)
    if not (need_cf or need_tok or need_attr or need_epf):
        return
    attr_lab, attr_names = None, None
    if need_attr:
        attr_lab = args._attr_meta['labels']; attr_names = list(args._attr_meta['attrs'])
    tok_prior = None
    if need_tok:
        import pickle
        tok_prior = pickle.load(open(args.pw_prior_tok, 'rb'))
    from .data import FEAT_DIM, slide_id_from_image_path, tumor_from_image_path
    by_tumor = {}
    for x in ds.data:
        t = tumor_from_image_path(x['image'][0]); s = slide_id_from_image_path(x['image'][0])
        by_tumor.setdefault(t, set()).add(s)
    by_tumor = {t: sorted(v) for t, v in by_tumor.items()}
    tumors = sorted(by_tumor)
    pid = lambda s: '-'.join(s.split('-')[:3])
    orig_getitem = ds.__class__.__getitem__
    prior = None
    if args.prior_file:
        import numpy as np
        prior = np.load(args.prior_file)
        prior = np.nan_to_num(prior, nan=10.0)

    lab_pool = None
    if need_cf and args.cea_scope == 'evq':
        import json as _json
        meta = _json.load(open(args.attr_labels))
        opts = meta['attrs']
        lab_pool = {}
        for sid_, labs in meta['labels'].items():
            for a_, y_ in labs.items():
                lab_pool.setdefault(a_, {}).setdefault(y_, []).append(sid_)
        slide_tumor = {slide_id_from_image_path(x['image'][0]): tumor_from_image_path(x['image'][0]) for x in ds.data}
        lab_labels = meta['labels']

    def alt_pool(x, xid, s):


        import re as _re
        a_ = ('llm_' + x['attr']) if xid.startswith('llmq::') else x['attr']
        ans = x['conversations'][1]['value'].split('. ', 1)[1]
        q_ = x['conversations'][0]['value'].replace('<image>', '').strip()
        qopts = dict((o, l) for l, o in _re.findall(r'([A-D])\. (.*?)(?= [A-D]\. |$)', q_))
        t = slide_tumor.get(s)
        y_ = opts[a_].index(ans) if ans in opts[a_] else -1
        ok_y = {yy for yy, v in enumerate(opts[a_]) if v in qopts and yy != y_}
        cands = [c for yy, ss in lab_pool.get(a_, {}).items() if yy in ok_y for c in ss if pid(c) != pid(s)]
        same_t = [c for c in cands if slide_tumor.get(c) == t]
        return a_, ans, qopts, y_, same_t or cands

    log_pi = None
    if need_epf:
        import json as _json
        import math
        meta_e = _json.load(open(args.attr_labels))
        st = {slide_id_from_image_path(x['image'][0]): tumor_from_image_path(x['image'][0]) for x in ds.data}
        cnt = {}
        for sid_, labs in meta_e['labels'].items():
            for a_, y_ in labs.items():
                for key in ((a_, st.get(sid_)), (a_, None)):
                    c = cnt.setdefault(key, [1.0] * len(meta_e['attrs'][a_]))
                    c[y_] += 1
        log_pi = {k: [math.log(v / sum(c)) for v in c] for k, c in cnt.items()}
        epf_opts = meta_e['attrs']

    def epf_prior(x, xid, item):

        import re as _re
        a_ = ('llm_' + x['attr']) if xid.startswith('llmq::') else x['attr']
        q_ = x['conversations'][0]['value'].replace('<image>', '').strip()
        qopts = _re.findall(r'([A-D])\. (.*?)(?= [A-D]\. |$)', q_)
        lp = log_pi.get((a_, tumor_from_image_path(x['image'][0]))) or log_pi.get((a_, None))
        out = [0.0] * 4
        if lp is None:
            return out, len(qopts) or 4
        for l, o in qopts:
            j = epf_opts[a_].index(o) if o in epf_opts[a_] else -1
            out['ABCD'.index(l)] = lp[j] if j >= 0 else math.log(1.0 / len(lp))
        return out, len(qopts) or 4

    w_keep, w_hy = getattr(args, 'rea_w_keep', 0.0), getattr(args, 'rea_w_hy', 0.0)
    w_perm = getattr(args, 'rea_w_perm', 0.0) if args.objective == 'rea' else 0.0
    if w_perm > 0:
        from .data import IMG_PLACEHOLDER, chat_encode
    hy_classes = {int(c) for c in str(getattr(args, 'rea_hy_classes', '0,2,3')).split(',') if c != ''}
    loc = None
    if w_hy > 0:
        import numpy as np
        from .evidence import EvidenceLocator, EV_CLASS, transplant
        loc = EvidenceLocator()
    alt_w = None
    if getattr(args, 'rea_alt_balance', False):
        if args.objective != 'rea' or lab_pool is None:
            raise ValueError('--rea_alt_balance reweights the label-aware ALTER targets of --objective rea')
        alt_w, args._rea_alt_summary = _alt_balance_tables(args, ds, alt_pool, opts, lab_labels,
                                                           hy_classes if w_hy > 0 else set())
        args._rea_alt_w = alt_w

    def getitem(self, i):
        item = orig_getitem(self, i)
        x = self.data[i]
        xid = str(x.get('id', ''))
        item['is_evq'] = float(xid.startswith(('evq::', 'llmq::')))
        if need_epf:
            if item['is_evq'] > 0:
                pl, nopt_ = epf_prior(x, xid, item)
                item['prior_letter'] = torch.tensor(pl, dtype=torch.float)
                item.setdefault('nopt', nopt_)
            else:
                item['prior_letter'] = torch.zeros(4)
                item.setdefault('nopt', 4)
        if item['is_evq'] > 0:
            a0 = ('llm_' + x['attr']) if xid.startswith('llmq::') else x.get('attr', '')
            item['role'] = ROLE_OF.get(a0, -1)
        else:
            item['role'] = -1
        if need_cf and lab_pool is not None and item['is_evq'] > 0:


            s = item['slide_id']; t = slide_tumor.get(s)
            a_, ans, qopts, y_, pool_ = alt_pool(x, xid, s)
            item['nopt'] = len(qopts) or len(opts[a_])
            item['cf_letter'] = -1
            c = random.choice(pool_) if pool_ else s
            item['cf_feats'] = self.store.load(c) if (pool_ and self.store.exists(c)) else item['feats']
            if pool_:
                item['cf_letter'] = 'ABCD'.index(qopts[opts[a_][lab_labels[c][a_]]])
            letA = 'ABCD'.index(qopts[ans]) if ans in qopts else -1
            if w_keep > 0:
                kc = [k for k in lab_pool.get(a_, {}).get(y_, []) if pid(k) != pid(s) and self.store.exists(k)]
                kc_t = [k for k in kc if slide_tumor.get(k) == t]
                kp = random.choice(kc_t or kc) if (kc and letA >= 0) else None
                item['kp_feats'] = self.store.load(kp) if kp else torch.zeros(1, FEAT_DIM)
                item['kp_letter'] = letA if kp else -1
            if w_hy > 0:
                cls = EV_CLASS.get(a_)
                cls = cls if cls in hy_classes else None
                ma = loc.mask(s, cls, item['feats'].shape[0]) if (cls is not None and pool_ and letA >= 0) else None
                mc = loc.mask(c, cls, item['cf_feats'].shape[0]) if ma is not None else None
                if mc is not None:
                    rng_ = np.random.RandomState(random.randrange(2 ** 31))
                    item['hya_feats'] = transplant(item['feats'], ma, item['cf_feats'], mc, rng_)
                    item['hyp_feats'] = transplant(item['cf_feats'], mc, item['feats'], ma, rng_)
                    item['hya_letter'], item['hyp_letter'] = item['cf_letter'], letA
                else:
                    item['hya_feats'] = item['hyp_feats'] = torch.zeros(1, FEAT_DIM)
                    item['hya_letter'] = item['hyp_letter'] = -1
        elif need_cf and lab_pool is not None:
            item['cf_feats'] = torch.zeros(1, FEAT_DIM)
            item['cf_letter'], item['nopt'] = -1, 4
            if w_keep > 0:
                item['kp_feats'], item['kp_letter'] = torch.zeros(1, FEAT_DIM), -1
            if w_hy > 0:
                item['hya_feats'] = item['hyp_feats'] = torch.zeros(1, FEAT_DIM)
                item['hya_letter'] = item['hyp_letter'] = -1
        if need_cf and lab_pool is not None and item['is_evq'] > 0 and 'kp_letter' not in item and w_keep > 0:
            item['kp_feats'], item['kp_letter'] = torch.zeros(1, FEAT_DIM), -1
        if need_cf and lab_pool is not None and item['is_evq'] > 0 and 'hya_letter' not in item and w_hy > 0:
            item['hya_feats'] = item['hyp_feats'] = torch.zeros(1, FEAT_DIM)
            item['hya_letter'] = item['hyp_letter'] = -1


        if need_cf and lab_pool is None:
            t = tumor_from_image_path(x['image'][0]); s = item['slide_id']
            mode = args.cea_neg if args.cea_neg != 'mixed' else random.choice(['same_tumor', 'other_tumor'])
            if mode == 'same_tumor' and len(by_tumor[t]) > 1:
                pool = by_tumor[t]
            else:
                pool = by_tumor[random.choice([u for u in tumors if u != t] or tumors)]
            for _ in range(10):
                c = random.choice(pool)
                if pid(c) != pid(s):
                    break
            item['cf_feats'] = self.store.load(c)
        item['prior_nll'] = float(prior[x['_orig_idx']]) if prior is not None else -1.0
        if need_tok:
            a = tok_prior.get(x['_orig_idx'])
            item['prior_tok'] = torch.tensor(a.astype('float32')) if a is not None else torch.zeros(0)
        if need_attr:
            lab = attr_lab.get(item['slide_id'], {})
            item['attr_y'] = torch.tensor([lab.get(a, -1) for a in attr_names], dtype=torch.long)
        if w_perm > 0:
            q_ = a_ = None
            for c_ in x['conversations']:
                if c_['from'] == 'human':
                    q_ = c_['value']
                elif c_['from'] == 'gpt':
                    a_ = c_['value']
            pv = permuted_mc(q_.replace('<image>', '').strip(), a_, random) if (q_ and a_) else None
            if pv is not None:
                ids_, npre_ = chat_encode(self.tok, f'{IMG_PLACEHOLDER} {pv[0]}', pv[1])
                ids_ = ids_[:self.max_len]
                lab_ = ([-100] * npre_ + ids_[npre_:])[:len(ids_)]
                pv = pv if any(t_ != -100 for t_ in lab_) else None
            if pv is not None:
                item['pm_ids'], item['pm_lab'] = torch.tensor(ids_), torch.tensor(lab_)
                item['pm_map'], item['pm_n'], item['pm_ok'] = torch.tensor(pv[2]), pv[3], 1
            else:
                item['pm_ids'], item['pm_lab'] = torch.zeros(1, dtype=torch.long), torch.full((1,), -100)
                item['pm_map'], item['pm_n'], item['pm_ok'] = torch.arange(4), 4, 0
        if alt_w is not None:

            item['cf_w'] = float(alt_w['cf'][i, item['cf_letter']]) if item.get('cf_letter', -1) >= 0 else 0.0
            if w_hy > 0:
                item['hya_w'] = float(alt_w['hya'][i, item['hya_letter']]) if item.get('hya_letter', -1) >= 0 else 0.0
        return item

    ds.__class__ = type('CEADataset', (ds.__class__,), {'__getitem__': getitem})


def drop_placeholder(ids, att, lab, keep, pad_id):
    B, L = ids.shape
    out_ids = torch.full_like(ids, pad_id); out_att = torch.zeros_like(att); out_lab = torch.full_like(lab, -100)
    for b in range(B):
        k = keep[b] & (att[b] > 0)
        n = int(k.sum())
        out_ids[b, :n] = ids[b][k]; out_att[b, :n] = 1; out_lab[b, :n] = lab[b][k]
    return out_ids, out_att, out_lab


def _pad_to(x, m, N):
    if x.shape[1] == N:
        return x, m
    B, n, D = x.shape
    return (torch.cat([x, x.new_zeros(B, N - n, D)], 1), torch.cat([m, m.new_zeros(B, N - n)], 1))


def _pw_weights(batch, bidx, rank, dev, gamma, floor):

    pt = batch['prior_tok'].to(dev)
    r = rank.clamp_max(pt.shape[1] - 1)
    nll = pt[bidx, r]
    nll = torch.where(rank < pt.shape[1], nll, torch.full_like(nll, float('nan')))
    p = torch.exp(-nll.float())
    w = (1 - p).clamp_min(0) ** gamma
    w = torch.where(torch.isnan(w), torch.ones_like(w), w).clamp_min(floor)
    return w / w.mean().clamp_min(1e-6)


def _epf_tok(args, core, tok, bidx, rank, tgt, lg, batch, B, dev, src_map=None, n_rows=None):


    if not getattr(args, 'epf', False) or 'prior_letter' not in batch:
        return tok
    if src_map is None:
        src_map = torch.arange(B, device=dev); n_rows = B
    ev = batch['is_evq'].to(dev) > 0
    inr = bidx < n_rows
    src = src_map[bidx.clamp_max(n_rows - 1)]
    sel = (rank == 0) & inr & ev[src]
    if not sel.any():
        return tok
    lid = torch.as_tensor(core.letter_ids, device=dev)
    hit = tgt[sel][:, None] == lid[None]
    valid = hit.any(1)
    y = hit.float().argmax(1)
    b, s_ = bidx[sel], src[sel]
    nopt = batch['nopt'].to(dev)[s_] if 'nopt' in batch else torch.full_like(s_, 4)
    vm = torch.arange(4, device=dev)[None] < nopt[:, None]
    z = (lg[b].float() + batch['prior_letter'].to(dev)[s_]).masked_fill(~vm, -1e4)
    ce = F.cross_entropy(z, y, reduction='none')
    tok = tok.clone()
    pos = sel.nonzero().flatten()
    tok[pos[valid]] = ce[valid].to(tok.dtype)
    return tok


def _attr_loss(args, extra, out, batch, dev):
    if getattr(args, 'attr_aux_weight', 0) <= 0 or out.vis is None:
        return torch.zeros((), device=dev)
    return args.attr_aux_weight * extra(out.vis, batch['attr_y'].to(dev))


def _alt_row_w(args, batch, rows, key):


    if not getattr(args, 'rea_alt_balance', False):
        return None
    tab = getattr(args, '_rea_alt_w', None)
    if tab is None:
        raise RuntimeError('--rea_alt_balance: no weight tables (objectives.attach_dataset was not run on this args)')
    r = rows.cpu()
    return tab[key][batch['idx'][r], batch[f'{key}_letter'][r]].to(rows.device)


def supervision_weights(args):


    mode = getattr(args, 'supervision_control', 'off')
    if mode not in ('off', 'aux_only', 'paired_ce', 'no_kl', 'full'):
        raise ValueError(f'Unknown supervision control {mode}')
    if mode != 'off' and (args.objective != 'rea' or getattr(args, 'epf', False)
                          or getattr(args, 'rea_alt_balance', False)
                          or getattr(args, 'rea_w_perm', 0) != 0 or args.rea_w_abs != 0):
        raise ValueError('Matched supervision controls require REA, no EPF/balance/permutation/absent loss')
    weights = {'pre': args.rea_w_pre, 'kl': args.rea_w_kl, 'alt': args.rea_w_alt,
               'abs': args.rea_w_abs, 'kp': getattr(args, 'rea_w_keep', 0.),
               'hya': getattr(args, 'rea_w_hy', 0.), 'hyp': getattr(args, 'rea_w_hy', 0.)}
    if mode in ('aux_only', 'paired_ce'):
        weights = {k: v if mode == 'paired_ce' and k == 'alt' else 0. for k, v in weights.items()}
    elif mode == 'no_kl':
        weights['kl'] = 0.
    return weights


def _rea_loss(args, ddp, core, extra, batch, ids, att, lab, feats, fm, dev):


    weights = supervision_weights(args)
    B = ids.shape[0]
    use_attr = getattr(args, 'attr_aux_weight', 0) > 0
    lid = torch.as_tensor(core.letter_ids, device=dev)
    sup = lab != -100
    first_lab = lab.gather(1, sup.float().argmax(1, keepdim=True)).squeeze(1)
    mc_row = sup.any(1) & torch.isin(first_lab, lid)
    prows = mc_row.nonzero().flatten() if getattr(args, 'rea_pre_scope', 'all') == 'mc' else torch.arange(B, device=dev)
    P = len(prows)
    keep = (torch.rand(fm.shape, device=dev) < args.rea_keep).float() * fm
    keep[torch.arange(B, device=dev), fm.argmax(1)] = fm[torch.arange(B, device=dev), fm.argmax(1)]
    rows = ((batch['is_evq'] > 0) & (batch['cf_letter'] >= 0)).nonzero().flatten().to(dev) if 'cf_letter' in batch \
        else torch.zeros(0, dtype=torch.long, device=dev)
    R = len(rows)
    segs_f, segs_m = [feats], [fm]
    if P:
        segs_f.append(feats[prows]); segs_m.append(keep[prows])
    if R:
        cf = batch['cf_feats'].to(dev)[rows]; cfm = batch['cf_feats_mask'].to(dev)[rows]
        z = torch.zeros(R, 1, feats.shape[2], device=dev); zm = torch.ones(R, 1, device=dev)
        segs_f += [cf, z]; segs_m += [cfm, zm]

    exv = []
    for key, w in (('kp', getattr(args, 'rea_w_keep', 0.0)), ('hya', getattr(args, 'rea_w_hy', 0.0)),
                   ('hyp', getattr(args, 'rea_w_hy', 0.0))):
        if w > 0 and f'{key}_letter' in batch:
            r_ = (batch[f'{key}_letter'] >= 0).nonzero().flatten().to(dev)
            if len(r_):
                exv.append((r_, batch[f'{key}_letter'].to(dev)[r_], weights[key], _alt_row_w(args, batch, r_, key) if key == 'hya' else None))
                segs_f.append(batch[f'{key}_feats'].to(dev)[r_]); segs_m.append(batch[f'{key}_feats_mask'].to(dev)[r_])

    w_perm = getattr(args, 'rea_w_perm', 0.0)
    qrows = (batch['pm_ok'] > 0).nonzero().flatten().to(dev) if (w_perm > 0 and 'pm_ok' in batch) \
        else torch.zeros(0, dtype=torch.long, device=dev)
    Q = len(qrows)
    if Q:
        segs_f.append(feats[qrows]); segs_m.append(fm[qrows])
    N = max(f.shape[1] for f in segs_f)
    F_ = torch.cat([_pad_to(f, m, N)[0] for f, m in zip(segs_f, segs_m)])
    M_ = torch.cat([_pad_to(f, m, N)[1] for f, m in zip(segs_f, segs_m)])
    src_map = torch.cat([torch.arange(B, device=dev), prows, rows, rows] + [e[0] for e in exv])
    rep = lambda x: x[src_map.to(x.device)]
    I_, A_, L_ = rep(ids), rep(att), rep(lab)
    if Q:
        pi_, pa_, pl_ = (batch[k].to(dev)[qrows] for k in ('pm_ids', 'pm_att', 'pm_lab'))
        Lm = max(I_.shape[1], pi_.shape[1])
        padr = lambda x, v: F.pad(x, (0, Lm - x.shape[1]), value=v)
        I_ = torch.cat([padr(I_, core.pad_id), padr(pi_, core.pad_id)])
        A_ = torch.cat([padr(A_, 0), padr(pa_, 0)])
        L_ = torch.cat([padr(L_, -100), padr(pl_, -100)])
    out, aux = ddp(I_, A_, L_, F_, M_, reduction='tokens', return_vis=use_attr, return_letter=True)
    tok, bidx, rank, tgt = out.loss
    tok = _epf_tok(args, core, tok, bidx, rank, tgt, out.letter, batch, B, dev, src_map=src_map, n_rows=B + P)
    lm = tok[bidx < B].mean()
    pre_tok = tok[(bidx >= B) & (bidx < B + P)]
    extra_loss = weights['pre'] * (pre_tok.mean() if len(pre_tok) else 0.0)
    lg = out.letter

    pm = mc_row[prows] if P else mc_row[:0]
    if P and pm.any():
        nopt = batch['nopt'].to(dev)[prows] if 'nopt' in batch else torch.full((P,), 4, device=dev)
        vmask = torch.arange(4, device=dev)[None] < nopt[:, None]
        p_real = lg[prows].masked_fill(~vmask, -1e4).log_softmax(-1).detach()
        p_pre = lg[B:B + P].masked_fill(~vmask, -1e4).log_softmax(-1)
        kl = (p_real.exp() * (p_real - p_pre)).sum(-1)
        extra_loss = extra_loss + weights['kl'] * kl[pm].mean()
    if R:
        nopt_r = batch['nopt'].to(dev)[rows]
        vm = torch.arange(4, device=dev)[None] < nopt_r[:, None]
        zcf = lg[B + P:B + P + R]
        if getattr(args, 'epf', False) and 'prior_letter' in batch:
            zcf = zcf + batch['prior_letter'].to(dev)[rows]
        lcf = zcf.masked_fill(~vm, -1e4).log_softmax(-1)
        labs_ = lg[B + P + R:B + P + 2 * R].masked_fill(~vm, -1e4).log_softmax(-1)
        w_cf = _alt_row_w(args, batch, rows, 'cf')
        if w_cf is None:
            alt = F.nll_loss(lcf, batch['cf_letter'].to(dev)[rows])
        else:
            alt = (F.nll_loss(lcf, batch['cf_letter'].to(dev)[rows], reduction='none') * w_cf).mean()
        absn = -(labs_.masked_fill(~vm, 0).sum(-1) / nopt_r).mean()
        extra_loss = extra_loss + weights['alt'] * alt + weights['abs'] * absn
    off = B + P + 2 * R
    for r_, y_, w, w_r in exv:
        n_ = len(r_)
        nopt_e = batch['nopt'].to(dev)[r_] if 'nopt' in batch else torch.full((n_,), 4, device=dev)
        vm_e = torch.arange(4, device=dev)[None] < nopt_e[:, None]
        lsm_e = lg[off:off + n_].masked_fill(~vm_e, -1e4).log_softmax(-1)
        if w_r is None:
            extra_loss = extra_loss + w * F.nll_loss(lsm_e, y_)
        else:
            extra_loss = extra_loss + w * (F.nll_loss(lsm_e, y_, reduction='none') * w_r).mean()
        off += n_
    if Q:
        vm_q = torch.arange(4, device=dev)[None] < batch['pm_n'].to(dev)[qrows][:, None]
        p_real = lg[qrows].masked_fill(~vm_q, -1e4).log_softmax(-1).detach()
        p_al = p_real.gather(1, batch['pm_map'].to(dev)[qrows])
        p_q = lg[off:off + Q].masked_fill(~vm_q, -1e4).log_softmax(-1)
        kl_q = (p_al.exp() * (p_al - p_q)).masked_fill(~vm_q, 0).sum(-1).mean()
        extra_loss = extra_loss + w_perm * (args.rea_w_kl * kl_q + args.rea_w_pre * tok[bidx >= off].mean())
    if use_attr:
        out.vis = out.vis[:B]
        extra_loss = extra_loss + _attr_loss(args, extra, out, batch, dev)
    if getattr(args, 'supervision_control', 'off') != 'off':
        counts = {'micro_batches': 1, 'forward_calls': 1, 'real_rows': B, 'preserve_rows': P,
                  'alter_rows': R, 'absent_rows': R, 'extra_relation_rows': sum(len(x[0]) for x in exv),
                  'forward_rows': len(I_), 'real_lm_tokens': int((bidx < B).sum()),
                  'preserve_lm_tokens': int(((bidx >= B) & (bidx < B + P)).sum()),
                  'active_preserve_rows': P if weights['pre'] else 0,
                  'active_kl_rows': int(pm.sum()) if weights['kl'] else 0,
                  'active_alter_rows': R if weights['alt'] else 0,
                  'active_extra_relation_rows': sum(len(x[0]) for x in exv if x[2])}
        totals = getattr(args, '_supervision_totals', {})
        for key, value in counts.items():
            totals[key] = totals.get(key, 0) + value
        args._supervision_totals = totals
    return lm, aux, extra_loss


def _rel_loss(args, ddp, core, extra, batch, ids, att, lab, feats, fm, dev):


    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise RuntimeError("objective 'rel' computes the visual pathway outside the DDP wrapper: run single-GPU")
    B = ids.shape[0]
    use_attr = getattr(args, 'attr_aux_weight', 0) > 0
    lid = torch.as_tensor(core.letter_ids, device=dev)
    sup = lab != -100
    first_lab = lab.gather(1, sup.float().argmax(1, keepdim=True)).squeeze(1)
    mc_row = sup.any(1) & torch.isin(first_lab, lid)
    prows = mc_row.nonzero().flatten() if getattr(args, 'rea_pre_scope', 'all') == 'mc' else torch.arange(B, device=dev)
    P = len(prows)
    ar = torch.arange(B, device=dev)
    keep = (torch.rand(fm.shape, device=dev) < args.rea_keep).float() * fm
    keep[ar, fm.argmax(1)] = fm[ar, fm.argmax(1)]
    role = batch['role'].to(dev) if 'role' in batch else torch.full((B,), -1, device=dev, dtype=torch.long)
    ok = (batch['is_evq'].to(dev) > 0) & (batch['cf_letter'].to(dev) >= 0) & (role >= 0) & mc_row if 'cf_letter' in batch \
        else torch.zeros(B, dtype=torch.bool, device=dev)
    rows = ok.nonzero().flatten()
    R = len(rows)

    segs_f, segs_m = [feats], [fm]
    if P:
        segs_f.append(feats[prows]); segs_m.append(keep[prows])
    if R:
        segs_f.append(batch['cf_feats'].to(dev)[rows]); segs_m.append(batch['cf_feats_mask'].to(dev)[rows])
    N = max(f.shape[1] for f in segs_f)
    F_ = torch.cat([_pad_to(f, m, N)[0] for f, m in zip(segs_f, segs_m)])
    M_ = torch.cat([_pad_to(f, m, N)[1] for f, m in zip(segs_f, segs_m)])
    vis, aux = core.encode_visual(F_, M_)
    vA, vP, vB = vis[:B], vis[B:B + P], vis[B + P:]
    views, src = [vA, vP], [ar, prows]
    if R:
        K = vA.shape[1]
        tm = torch.zeros(R, K, 1, device=dev, dtype=vA.dtype)
        for j in range(R):
            tm[j, role_tokens(int(role[rows[j]]), K)] = 1
        vAr = vA[rows]
        H_alt = vAr * (1 - tm) + vB * tm
        H_pre = vB * (1 - tm) + vAr * tm
        views += [vB, H_alt, H_pre]; src += [rows, rows, rows]
    V = torch.cat(views)
    smap = torch.cat(src)
    out, _ = ddp(ids[smap], att[smap], lab[smap], None, None, vis_override=V, reduction='tokens', return_vis=False,
                 return_letter=True)
    tok, bidx, rank, tgt = out.loss
    lm = tok[bidx < B].mean()
    pre_tok = tok[(bidx >= B) & (bidx < B + P)]
    extra_loss = args.rea_w_pre * (pre_tok.mean() if len(pre_tok) else 0.0)
    lg = out.letter
    first = rank == 0
    ftok = torch.full((lg.shape[0],), -1, dtype=torch.long, device=dev); ftok[bidx[first]] = tgt[first]
    nopt_all = batch['nopt'].to(dev) if 'nopt' in batch else torch.full((B,), 4, device=dev)
    pm = mc_row[prows] if P else mc_row[:0]
    if P and pm.any():
        vm = torch.arange(4, device=dev)[None] < nopt_all[prows][:, None]
        p_real = lg[prows].masked_fill(~vm, -1e4).log_softmax(-1).detach()
        p_pre = lg[B:B + P].masked_fill(~vm, -1e4).log_softmax(-1)
        extra_loss = extra_loss + args.rea_w_kl * (p_real.exp() * (p_real - p_pre)).sum(-1)[pm].mean()
    stats = {}
    if R:
        vm = torch.arange(4, device=dev)[None] < nopt_all[rows][:, None]
        lsm = lambda z: z.masked_fill(~vm, -1e4).log_softmax(-1)
        o = B + P
        sA, sB, sHa, sHp = lg[rows], lg[o:o + R], lg[o + R:o + 2 * R], lg[o + 2 * R:o + 3 * R]
        iA = (ftok[rows][:, None] == lid[None]).float().argmax(1)
        iB = batch['cf_letter'].to(dev)[rows]
        ce = (F.nll_loss(lsm(sB), iB) + F.nll_loss(lsm(sHa), iB) + F.nll_loss(lsm(sHp), iA)) / 3
        d = lambda z: z.gather(1, iB[:, None]).squeeze(1) - z.gather(1, iA[:, None]).squeeze(1)
        did = (F.softplus(args.rel_margin - (d(sHa) - d(sA))) + F.softplus(args.rel_margin - (d(sB) - d(sHp)))).mean() / 2
        extra_loss = extra_loss + args.rel_w_ce * ce + args.rel_w_did * did
    if use_attr:
        extra_loss = extra_loss + args.attr_aux_weight * extra(vA, batch['attr_y'].to(dev))
    return lm, aux, extra_loss


def compute_loss(args, ddp, core, extra, batch, ids, att, lab, feats, fm, dev):
    use_attr = getattr(args, 'attr_aux_weight', 0) > 0
    if args.objective == 'rea':
        return _rea_loss(args, ddp, core, extra, batch, ids, att, lab, feats, fm, dev)
    if args.objective == 'rel':
        return _rel_loss(args, ddp, core, extra, batch, ids, att, lab, feats, fm, dev)
    if args.objective == 'lm':
        if getattr(args, 'epf', False):
            B = ids.shape[0]
            out, aux = ddp(ids, att, lab, feats, fm, reduction='tokens', return_vis=use_attr, return_letter=True)
            tok, bidx, rank, tgt = out.loss
            tok = _epf_tok(args, core, tok, bidx, rank, tgt, out.letter, batch, B, dev)
            return tok.mean(), aux, _attr_loss(args, extra, out, batch, dev)
        if getattr(args, 'lm_sample_mean', False):
            out, aux = ddp(ids, att, lab, feats, fm, reduction='sample', return_vis=use_attr)
            return out.loss.mean(), aux, _attr_loss(args, extra, out, batch, dev)
        out, aux = ddp(ids, att, lab, feats, fm, return_vis=use_attr)
        return out.loss, aux, _attr_loss(args, extra, out, batch, dev)
    if args.objective == 'pw':
        out, aux = ddp(ids, att, lab, feats, fm, reduction='tokens', return_vis=use_attr)
        tok, bidx, rank, _ = out.loss
        w = _pw_weights(batch, bidx, rank, dev, args.pw_gamma, args.pw_floor)
        return (w * tok).sum() / w.sum(), aux, _attr_loss(args, extra, out, batch, dev)
    if args.objective == 'pwcea':
        B = ids.shape[0]
        cf = batch['cf_feats'].to(dev, non_blocking=True); cfm = batch['cf_feats_mask'].to(dev, non_blocking=True)
        N = max(feats.shape[1], cf.shape[1])
        f1, m1 = _pad_to(feats, fm, N); f2, m2 = _pad_to(cf, cfm, N)
        out, aux = ddp(torch.cat([ids, ids]), torch.cat([att, att]), torch.cat([lab, lab]),
                       torch.cat([f1, f2]), torch.cat([m1, m2]), reduction='tokens')
        tok, bidx, rank, tgt = out.loss
        real = bidx < B
        w = _pw_weights(batch, bidx[real], rank[real], dev, args.pw_gamma, args.pw_floor)
        lm = (w * tok[real]).sum() / w.sum()
        first = rank == 0
        f_nll = torch.full((2 * B,), float('nan'), device=dev); f_tok = torch.full((2 * B,), -1, dtype=torch.long, device=dev)
        f_nll[bidx[first]] = tok[first]; f_tok[bidx[first]] = tgt[first]
        is_mc = torch.isin(f_tok[:B], torch.as_tensor(core.letter_ids, device=dev))
        gap = torch.nan_to_num(f_nll[B:] - f_nll[:B], nan=0.0)
        wc = is_mc.float()
        if 'prior_nll' in batch and args.prior_file:
            pn = torch.as_tensor(batch['prior_nll'], device=dev, dtype=torch.float)
            wc = wc * torch.sigmoid((pn - args.prior_center) / args.prior_temp)
        cea = (wc * F.relu(args.cea_margin - gap)).sum() / wc.sum().clamp_min(1.0)
        return lm, aux, args.cea_weight * cea

    B = ids.shape[0]
    cf = batch['cf_feats'].to(dev, non_blocking=True); cfm = batch['cf_feats_mask'].to(dev, non_blocking=True)
    if args.cea_scope == 'evq':
        rows = (batch['is_evq'] > 0).nonzero().flatten().to(dev)
        if len(rows) == 0:
            out, aux = ddp(ids, att, lab, feats, fm)

            return out.loss, aux, torch.zeros((), device=dev)
        R = len(rows)
        N = max(feats.shape[1], cf.shape[1])
        f1, m1 = _pad_to(feats, fm, N); f2, m2 = _pad_to(cf[rows], cfm[rows], N)
        out, aux = ddp(torch.cat([ids, ids[rows]]), torch.cat([att, att[rows]]), torch.cat([lab, lab[rows]]),
                       torch.cat([f1, f2]), torch.cat([m1, m2]), reduction='sum_count')
        s, n, f_nll, _ = out.loss
        lm = s[:B].sum() / n[:B].sum().clamp_min(1)
        gap = torch.nan_to_num(f_nll[B:] - f_nll[:B][rows], nan=0.0)
        cea = F.relu(args.cea_margin - gap).mean()
        return lm, aux, args.cea_weight * cea
    N = max(feats.shape[1], cf.shape[1])
    f1, m1 = _pad_to(feats, fm, N); f2, m2 = _pad_to(cf, cfm, N)
    out, aux = ddp(torch.cat([ids, ids]), torch.cat([att, att]), torch.cat([lab, lab]),
                   torch.cat([f1, f2]), torch.cat([m1, m2]), reduction='sum_count')
    s, n, f_nll, f_tok = out.loss
    tok_mean_real = s[:B].sum() / n[:B].sum().clamp_min(1)
    if args.cea_scope == 'mc':

        is_mc = torch.isin(f_tok[:B], torch.as_tensor(core.letter_ids, device=dev))
        gap = f_nll[B:] - f_nll[:B]
        w = is_mc.float()
    else:
        per_sample = s / n.clamp_min(1)
        gap = per_sample[B:] - per_sample[:B]
        w = torch.ones(B, device=dev)
    gap = torch.nan_to_num(gap, nan=0.0)
    if 'prior_nll' in batch and args.prior_file:
        pn = torch.as_tensor(batch['prior_nll'], device=dev, dtype=torch.float)
        w = w * torch.sigmoid((pn - args.prior_center) / args.prior_temp)
    cea = (w * F.relu(args.cea_margin - gap)).sum() / w.sum().clamp_min(1.0)
    return tok_mean_real, aux, args.cea_weight * cea
