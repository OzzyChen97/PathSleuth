import json
import os

import numpy as np
import torch


_V = os.environ.get('TCSSA_TISSUE', 'v2')
TISSUE_DIR = 'inputs/tissue/TCGA' + ('_v2' if _V == 'v2' else '')
CALIB = 'inputs/tissue/calib' + ('_v2' if _V == 'v2' else '') + '.json'
CLASSES = ['tumor', 'stroma', 'necrosis', 'lymphocytes', 'normal epithelium', 'adipose', 'muscle', 'blood', 'mucin']
_T, _N, _L = 0, 2, 3
EV_CLASS = {'grade': _T, 'grade_bin': _T, 'er': _T, 'pr': _T, 'her2': _T, 'subtype_brca': _T, 'necrosis': _N,
            'llm_organ_specific_grade': _T, 'llm_differentiation': _T, 'llm_histologic_subtype': _T,
            'llm_nuclear_pleomorphism': _T, 'llm_mitotic_activity': _T, 'llm_growth_pattern': _T,
            'llm_tumor_necrosis': _N, 'llm_inflammatory_infiltrate': _L}
MIN_EV = {_T: 64, _N: 16, _L: 32}
MIN_CTX = 64
MARGIN = 1.0
EV_MODES = ('tr_alt', 'tr_pre', 'tr_same_alt', 'tr_same_pre', 'tr_ctx_alt', 'tr_ctx_pre', 'del_ev', 'del_ctx')


class EvidenceLocator:
    def __init__(self, tissue_dir=TISSUE_DIR, calib=CALIB, margin=MARGIN):
        self.dir, self.margin = tissue_dir, margin
        self.bias = np.array(json.load(open(calib))['bias'], dtype=np.float32)
        self._cache = {}

    def mask(self, sid, cls, n_expected=None):


        key = (sid, cls)
        if key in self._cache:
            return self._cache[key]
        f = f'{self.dir}/{sid}.npy'
        m = None
        if os.path.exists(f):
            s = np.log(np.load(f).astype(np.float32) + 1e-6) - self.bias
            srt = np.sort(s, 1)
            m = (s.argmax(1) == cls) & ((srt[:, -1] - srt[:, -2]) > self.margin)
            if (n_expected is not None and len(m) != n_expected) or m.sum() < MIN_EV[cls] or (~m).sum() < MIN_CTX:
                m = None
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = m
        return m


def transplant(xa, ma, xb, mb, rng):

    out = xa.clone()
    ia, ib = np.where(ma)[0], np.where(mb)[0]
    if not len(ia) or not len(ib):
        raise ValueError('Transplant source and destination masks must be non-empty')
    pick = rng.choice(ib, len(ia), replace=len(ib) < len(ia))
    out[torch.from_numpy(ia)] = xb[torch.from_numpy(pick)]
    return out


def delete(xa, ma, what, rng):

    ie, ic = np.where(ma)[0], np.where(~ma)[0]
    if what == 'ev':
        keep = ic
    else:
        drop = rng.choice(ic, min(len(ie), len(ic) - 1), replace=False)
        keep = np.setdiff1d(np.arange(len(ma)), drop)
    return xa[torch.from_numpy(np.sort(keep))]


def attr_of(row):

    a = str(row.get('Narrow Category', ''))
    return a if a in EV_CLASS else ('llm_' + a if ('llm_' + a) in EV_CLASS else a)


def build_view(mode, qid, sid_a, sid_b, attr, store, loc, seed=0):

    cls = EV_CLASS.get(attr)
    if cls is None:
        return None
    full = lambda sid: torch.from_numpy(np.ascontiguousarray(np.load(store.path(sid), mmap_mode='r'))).float()
    xa = full(sid_a)
    ma = loc.mask(sid_a, cls, xa.shape[0])
    if ma is None:
        return None
    rng = np.random.RandomState(seed * 100003 + int(qid))
    cap = getattr(store, 'max_patches', None)
    capf = lambda x: x[torch.from_numpy(np.sort(rng.choice(x.shape[0], cap, replace=False)))] if cap and x.shape[0] > cap else x
    if mode not in EV_MODES:
        raise ValueError(mode)
    if mode in ('del_ev', 'del_ctx'):
        return capf(delete(xa, ma, 'ev' if mode == 'del_ev' else 'ctx', rng))
    xb = full(sid_b)
    mb = loc.mask(sid_b, cls, xb.shape[0])
    if mb is None:
        return None
    source_a = ~ma if mode.startswith('tr_ctx_') else ma
    source_b = ~mb if mode.startswith('tr_ctx_') else mb
    out = transplant(xa, ma, xb, source_b, rng) if mode.endswith('_alt') else transplant(xb, mb, xa, source_a, rng)
    return capf(out)


def eligible(qid, sid_a, sid_b, attr, store, loc):
    cls = EV_CLASS.get(attr)
    if cls is None or sid_b is None:
        return False
    na = np.load(store.path(sid_a), mmap_mode='r').shape[0]
    nb = np.load(store.path(sid_b), mmap_mode='r').shape[0]
    return loc.mask(sid_a, cls, na) is not None and loc.mask(sid_b, cls, nb) is not None
