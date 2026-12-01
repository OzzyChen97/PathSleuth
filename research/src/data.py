import json
import os
import random
import zlib
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FEAT_ROOT = 'inputs/feats'


FEAT_DIR = os.environ.get('TCSSA_FEAT_DIR') or None
FEAT_DIM = int(os.environ.get('TCSSA_FEAT_DIM', '512'))
IMG_PLACEHOLDER = '<|image_pad|>'


def slide_id_from_image_path(p):
    return os.path.basename(p).replace('.csv', '')


def tumor_from_image_path(p):
    return p.lstrip('./').split('/')[0]


class FeatureStore:
    def __init__(self, root=FEAT_ROOT, cohort='TCGA', max_patches=None, seed=0, per_slide=False):
        self.dir = FEAT_DIR if (FEAT_DIR and cohort == 'TCGA' and root == FEAT_ROOT) else os.path.join(root, cohort)
        self.max_patches = max_patches
        self.rng = np.random.RandomState(seed)
        self.seed, self.per_slide = seed, per_slide

    def path(self, sid):
        return os.path.join(self.dir, f'{sid}.npy')

    def exists(self, sid):
        return os.path.exists(self.path(sid))

    def load(self, sid, coords=False):
        f = np.load(self.path(sid), mmap_mode='r')
        idx = None
        if self.max_patches is not None and f.shape[0] > self.max_patches:
            rng = np.random.RandomState((zlib.crc32(sid.encode()) + self.seed) % (2 ** 32)) if self.per_slide else self.rng
            idx = np.sort(rng.choice(f.shape[0], self.max_patches, replace=False))
            f = f[idx]
        t = torch.from_numpy(np.ascontiguousarray(f)).float()
        if coords:
            cp = os.path.join(self.dir, f'{sid}.coords.npy')
            c = np.load(cp) if os.path.exists(cp) else np.zeros((t.shape[0], 2), np.int32)
            if idx is not None:
                c = c[idx]
            return t, torch.from_numpy(c)
        return t


def chat_encode(tokenizer, user, assistant=None, system=None):


    msgs = [{'role': 'user', 'content': user}]
    if system == '':
        prefix = f'<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n'
    else:
        prefix = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pre_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
    if assistant is None:
        return pre_ids, len(pre_ids)


    ans_ids = tokenizer(assistant, add_special_tokens=False)['input_ids']
    end_ids = tokenizer('<|im_end|>', add_special_tokens=False)['input_ids']
    return pre_ids + ans_ids + end_ids, len(pre_ids)


class SlideInstructDataset(Dataset):


    def __init__(self, json_path, tokenizer, store, max_len=1024, filter_missing=True,
                 subset=None, seed=0, mc_only=False, load_feats=True, split_mod=0, split_rem=0,
                 split_invert=False):
        data = json.load(open(json_path))
        for j, x in enumerate(data):
            x['_orig_idx'] = j
        if split_mod > 0:
            data = [x for x in data if (x['_orig_idx'] % split_mod == split_rem) != split_invert]
        self.load_feats = load_feats
        if mc_only:
            data = [x for x in data if re.search(r' A\. .* B\. ', x['conversations'][0]['value'])]
        if filter_missing and load_feats:
            n0 = len(data)
            data = [x for x in data if store.exists(slide_id_from_image_path(x['image'][0]))]
            print(f'[SlideInstruct] {json_path}: {len(data)}/{n0} samples have features')
        if subset is not None and subset < len(data):
            random.Random(seed).shuffle(data)
            data = data[:subset]
        self.data = data
        self.tok = tokenizer
        self.store = store
        self.max_len = max_len
        tumors = sorted(set(tumor_from_image_path(x['image'][0]) for x in data))
        self.tumor2id = {t: i for i, t in enumerate(tumors)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = self.data[i]
        q = a = None
        for c in x['conversations']:
            if c['from'] == 'human':
                q = c['value']
            elif c['from'] == 'gpt':
                a = c['value']
        q = q.replace('<image>', '').strip()
        user = f'{IMG_PLACEHOLDER} {q}'
        ids, npre = chat_encode(self.tok, user, a)
        if getattr(self, 'legacy_mask', False):

            npre = len(self.tok(f'<image> {q}', add_special_tokens=False)['input_ids'])
        ids = ids[:self.max_len]
        labels = [-100] * npre + ids[npre:]
        labels = labels[:len(ids)]
        sid = slide_id_from_image_path(x['image'][0])
        feats = self.store.load(sid) if self.load_feats else torch.zeros(1, FEAT_DIM)
        return {'input_ids': torch.tensor(ids), 'labels': torch.tensor(labels),
                'feats': feats, 'slide_id': sid,
                'tumor': self.tumor2id[tumor_from_image_path(x['image'][0])],
                'idx': i}


def pad_feats(feat_list):
    B = len(feat_list)
    N = max(f.shape[0] for f in feat_list)
    D = feat_list[0].shape[1]
    out = torch.zeros(B, N, D)
    mask = torch.zeros(B, N)
    for b, f in enumerate(feat_list):
        out[b, :f.shape[0]] = f
        mask[b, :f.shape[0]] = 1
    return out, mask


def collate_train(batch, pad_id):
    L = max(len(b['input_ids']) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    lab = torch.full((B, L), -100, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b['input_ids'])
        ids[i, :n] = b['input_ids']; lab[i, :n] = b['labels']; att[i, :n] = 1
    feats, fmask = pad_feats([b['feats'] for b in batch])
    out = {'input_ids': ids, 'labels': lab, 'attention_mask': att, 'feats': feats, 'feat_mask': fmask,
           'slide_id': [b['slide_id'] for b in batch], 'tumor': torch.tensor([b['tumor'] for b in batch]),
           'idx': torch.tensor([b['idx'] for b in batch])}
    for k in ('cf_feats', 'kp_feats', 'hya_feats', 'hyp_feats'):
        if k in batch[0]:
            out[k], out[k + '_mask'] = pad_feats([b[k] for b in batch])
    if 'prior_nll' in batch[0]:
        out['prior_nll'] = torch.tensor([b['prior_nll'] for b in batch], dtype=torch.float)
    for k in ('cf_letter', 'nopt', 'role', 'kp_letter', 'hya_letter', 'hyp_letter'):
        if k in batch[0]:
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
    if 'is_evq' in batch[0]:
        out['is_evq'] = torch.tensor([b['is_evq'] for b in batch], dtype=torch.float)
    if 'pm_ids' in batch[0]:
        L2 = max(len(b['pm_ids']) for b in batch)
        out['pm_ids'] = torch.full((B, L2), pad_id, dtype=torch.long)
        out['pm_lab'] = torch.full((B, L2), -100, dtype=torch.long)
        out['pm_att'] = torch.zeros((B, L2), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b['pm_ids'])
            out['pm_ids'][i, :n] = b['pm_ids']; out['pm_lab'][i, :n] = b['pm_lab']; out['pm_att'][i, :n] = 1
        out['pm_map'] = torch.stack([b['pm_map'] for b in batch])
        out['pm_n'] = torch.tensor([b['pm_n'] for b in batch], dtype=torch.long)
        out['pm_ok'] = torch.tensor([b['pm_ok'] for b in batch], dtype=torch.long)
    if 'attr_y' in batch[0]:
        out['attr_y'] = torch.stack([b['attr_y'] for b in batch])
    if 'prior_letter' in batch[0]:
        out['prior_letter'] = torch.stack([b['prior_letter'] for b in batch])
    if 'prior_tok' in batch[0]:
        T = max(1, max(len(b['prior_tok']) for b in batch))
        pt = torch.full((B, T), float('nan'))
        for i, b in enumerate(batch):
            pt[i, :len(b['prior_tok'])] = b['prior_tok']
        out['prior_tok'] = pt
    return out


LETTERS = ['A', 'B', 'C', 'D']


def format_mc_prompt(question, options, style='tcssa'):

    if style == 'tcssa':
        choices = '\n'.join(f'{l}) {o}' for l, o in zip(LETTERS, options))
        return f'{IMG_PLACEHOLDER} {question}\n{choices}'
    if style == 'train':
        choices = ' '.join(f'{l}. {o}' for l, o in zip(LETTERS, options))
        return f'{IMG_PLACEHOLDER} {question} {choices}'
    if style == 'slidechat':
        choices = '\n'.join(f'{l}. {o}' for l, o in zip(LETTERS, options))
        return f'{IMG_PLACEHOLDER}\n{question}\n{choices}'
    if style == 'instruct':
        choices = '\n'.join(f'{l}. {o}' for l, o in zip(LETTERS, options))
        return f"{IMG_PLACEHOLDER} {question}\n{choices}\nAnswer with the option's letter from the given choices directly."
    raise ValueError(style)


def label_contrastive_partners(df, seed=0):


    import random as _r
    rng = _r.Random(seed + 7)
    pid = lambda s: '-'.join(str(s).split('-')[:3])
    lab = {}
    for _, r in df.iterrows():
        a = str(r['Answer']).strip()
        if a in LETTERS and isinstance(r[a], str):
            lab.setdefault((r['Narrow Category'], r['Tumor']), []).append((str(r['Slide']), r[a]))
    out = {}
    for _, r in df.iterrows():
        a = str(r['Answer']).strip()
        if a not in LETTERS or not isinstance(r[a], str):
            continue
        opts = {str(r[l]) for l in LETTERS if isinstance(r[l], str)}
        cands = [(s, y) for s, y in lab.get((r['Narrow Category'], r['Tumor']), [])
                 if pid(s) != pid(r['Slide']) and y != r[a] and y in opts]
        if cands:
            out[int(r['_qid'])] = rng.choice(sorted(cands))
    return out


def label_matched_partners(df, seed=0):


    import random as _r
    rng = _r.Random(seed + 11)
    pid = lambda s: '-'.join(str(s).split('-')[:3])
    lab = {}
    for _, r in df.iterrows():
        a = str(r['Answer']).strip()
        if a in LETTERS and isinstance(r[a], str):
            lab.setdefault((r['Narrow Category'], r['Tumor']), []).append((str(r['Slide']), r[a]))
    out = {}
    for _, r in df.iterrows():
        a = str(r['Answer']).strip()
        if a not in LETTERS or not isinstance(r[a], str):
            continue
        cands = [(s, y) for s, y in lab.get((r['Narrow Category'], r['Tumor']), []) if pid(s) != pid(r['Slide']) and y == r[a]]
        if cands:
            out[int(r['_qid'])] = rng.choice(sorted(set(cands)))
    return out


class SlideBenchDataset(Dataset):


    def __init__(self, csv_path, tokenizer, store, visual_mode='real', perm=None, style='tcssa',
                 seed=0, feat_stats=None, cf_policy='other_tumor', keep_qids=None):
        df = pd.read_csv(csv_path)
        df['_qid'] = np.arange(len(df))
        n0 = len(df)
        if keep_qids is not None:
            df = df[df['_qid'].isin(keep_qids)].reset_index(drop=True)
        elif visual_mode != 'blind' or not getattr(store, 'blind_all', False):
            df = df[df['Slide'].astype(str).map(store.exists)].reset_index(drop=True)
        if visual_mode in ('swap_label', 'swap_match'):
            self.partners = (label_contrastive_partners if visual_mode == 'swap_label' else label_matched_partners)(df)
            df = df[df['_qid'].isin(set(self.partners)) & df['_qid'].map(lambda q: store.exists(self.partners.get(q, ('', ''))[0]))]
            df = df.reset_index(drop=True)
        evidence_modes = ('tr_alt', 'tr_pre', 'tr_same_alt', 'tr_same_pre', 'tr_ctx_alt', 'tr_ctx_pre', 'del_ev', 'del_ctx')
        if visual_mode in evidence_modes:
            from .evidence import EvidenceLocator, eligible, attr_of
            partner_fn = label_matched_partners if visual_mode.startswith('tr_same_') else label_contrastive_partners
            self.partners = partner_fn(df)
            self.loc = EvidenceLocator()
            okq = [bool(int(r['_qid']) in self.partners and store.exists(self.partners[int(r['_qid'])][0]) and
                        eligible(int(r['_qid']), str(r['Slide']), self.partners[int(r['_qid'])][0], attr_of(r), store, self.loc))
                   for _, r in df.iterrows()]
            df = df[okq].reset_index(drop=True)
        self.coverage = (len(df), n0)
        print(f'[SlideBench] {csv_path}: {len(df)}/{n0} questions have features')
        self.df = df
        self.tok = tokenizer
        self.store = store
        self.mode = visual_mode
        self.perm = perm
        self.style = style
        self.rng = random.Random(seed)
        self.feat_stats = feat_stats
        slides = df['Slide'].astype(str).tolist()
        tumors = df['Tumor'].astype(str).tolist() if 'Tumor' in df.columns else ['NA'] * len(df)
        self.slide_tumor = dict(zip(slides, tumors))
        uniq = sorted(set(slides))
        pid = lambda s: '-'.join(s.split('-')[:3])


        self.cf, self.cf_same = {}, {}
        r = random.Random(seed + 1)
        by_t = {}
        for u in uniq:
            by_t.setdefault(self.slide_tumor[u], []).append(u)
        for i, s in enumerate(slides):
            t = self.slide_tumor[s]
            other = [u for u in uniq if self.slide_tumor[u] != t] or [u for u in uniq if pid(u) != pid(s)]
            self.cf[i] = r.choice(other)
            same = [u for u in by_t[t] if pid(u) != pid(s)]
            self.cf_same[i] = r.choice(same) if same else self.cf[i]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        opts = [row[l] for l in LETTERS]
        nopt = sum(1 for o in opts if isinstance(o, str) or not pd.isna(o))
        opts = [str(o) for o in opts[:nopt]]
        ans = str(row['Answer']).strip()
        if self.mode in ('swap_label', 'tr_alt', 'tr_ctx_alt'):
            ans = LETTERS[opts.index(self.partners[int(row['_qid'])][1])]
        if self.perm is not None:
            perm = [j for j in self.perm if j < nopt] if nopt < 4 else self.perm
            opts = [opts[j] for j in perm]
            ans = LETTERS[perm.index(LETTERS.index(ans))]
        user = format_mc_prompt(str(row['Question']), opts, self.style)
        sid = str(row['Slide'])
        if self.mode == 'blind':
            user = user.replace(IMG_PLACEHOLDER + ' ', '').replace(IMG_PLACEHOLDER + '\n', '').replace(IMG_PLACEHOLDER, '')
            feats = torch.zeros(1, FEAT_DIM)
        elif self.mode == 'real':
            feats = self.store.load(sid)
        elif self.mode == 'shuffle':
            feats = self.store.load(self.cf[i])
        elif self.mode == 'shuffle_same':
            feats = self.store.load(self.cf_same[i])
        elif self.mode in ('swap_label', 'swap_match'):
            feats = self.store.load(self.partners[int(row['_qid'])][0])
        elif self.mode in ('tr_alt', 'tr_pre', 'tr_same_alt', 'tr_same_pre', 'tr_ctx_alt', 'tr_ctx_pre', 'del_ev', 'del_ctx'):
            from .evidence import build_view, attr_of
            feats = build_view(self.mode, int(row['_qid']), sid, self.partners[int(row['_qid'])][0], attr_of(row), self.store, self.loc)
        elif self.mode in ('noise', 'zero'):
            n = np.load(self.store.path(sid), mmap_mode='r').shape[0]
            if self.store.max_patches:
                n = min(n, self.store.max_patches)
            if self.mode == 'zero':
                feats = torch.zeros(n, FEAT_DIM)
            else:
                g = torch.Generator().manual_seed(1000 + i)
                mu, sd = self.feat_stats if self.feat_stats is not None else (torch.zeros(FEAT_DIM), torch.ones(FEAT_DIM))
                feats = torch.randn(n, FEAT_DIM, generator=g) * sd + mu
        else:
            raise ValueError(self.mode)
        ids, _ = chat_encode(self.tok, user, system=getattr(self, 'system', None))
        return {'input_ids': torch.tensor(ids), 'feats': feats, 'answer': ans, 'nopt': nopt, 'options': opts,
                'slide_id': sid, 'idx': i, 'qid': int(row['_qid']),
                'broad': str(row.get('Broad Category', row.get('Task', 'NA'))),
                'narrow': str(row.get('Narrow Category', row.get('Task', 'NA'))),
                'tumor': self.slide_tumor.get(sid, 'NA'), 'question': str(row['Question']),
                'has_image': self.mode != 'blind'}


def collate_eval(batch, pad_id):
    L = max(len(b['input_ids']) for b in batch)
    B = len(batch)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    att = torch.zeros((B, L), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b['input_ids'])
        ids[i, :n] = b['input_ids']; att[i, :n] = 1
    feats, fmask = pad_feats([b['feats'] for b in batch])
    out = {'input_ids': ids, 'attention_mask': att, 'feats': feats, 'feat_mask': fmask}
    for k in ('answer', 'slide_id', 'idx', 'qid', 'broad', 'narrow', 'tumor', 'question', 'has_image', 'nopt', 'options'):
        out[k] = [b[k] for b in batch]
    return out
