import glob, json, os, sys, time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tissue_prompts import CLASSES, TEMPLATES

FD, OUT = 'inputs/feats/TCGA', 'inputs/tissue/TCGA_v2'
TUM = {'BRCA': ['invasive ductal carcinoma', 'invasive lobular carcinoma', 'breast carcinoma'], 'LUAD': ['lung adenocarcinoma', 'adenocarcinoma'],
       'LUSC': ['lung squamous cell carcinoma', 'squamous cell carcinoma'], 'COAD': ['colon adenocarcinoma', 'colorectal adenocarcinoma'],
       'READ': ['rectal adenocarcinoma', 'colorectal adenocarcinoma'], 'STAD': ['gastric adenocarcinoma', 'adenocarcinoma'],
       'ESCA': ['esophageal carcinoma', 'esophageal adenocarcinoma', 'esophageal squamous cell carcinoma'],
       'UCEC': ['endometrial carcinoma', 'endometrioid adenocarcinoma'], 'UCS': ['uterine carcinosarcoma'],
       'CESC': ['cervical squamous cell carcinoma', 'squamous cell carcinoma'], 'HNSC': ['head and neck squamous cell carcinoma', 'squamous cell carcinoma'],
       'BLCA': ['urothelial carcinoma', 'bladder carcinoma'], 'PRAD': ['prostate adenocarcinoma', 'prostatic adenocarcinoma'],
       'KIRC': ['clear cell renal cell carcinoma'], 'KIRP': ['papillary renal cell carcinoma'], 'KICH': ['chromophobe renal cell carcinoma'],
       'LIHC': ['hepatocellular carcinoma'], 'CHOL': ['cholangiocarcinoma'], 'PAAD': ['pancreatic ductal adenocarcinoma'],
       'THCA': ['papillary thyroid carcinoma'], 'SKCM': ['melanoma', 'malignant melanoma'], 'UVM': ['uveal melanoma'],
       'OV': ['high-grade serous ovarian carcinoma', 'serous carcinoma'], 'MESO': ['mesothelioma'], 'LGG': ['glioma', 'astrocytoma', 'oligodendroglioma'],
       'GBM': ['glioblastoma', 'glioma'], 'SARC': ['sarcoma', 'spindle cell sarcoma'], 'ACC': ['adrenocortical carcinoma'],
       'PCPG': ['pheochromocytoma', 'paraganglioma'], 'THYM': ['thymoma'], 'TGCT': ['seminoma', 'germ cell tumor'], 'TCGT': ['seminoma', 'germ cell tumor'],
       'DLBC': ['diffuse large B-cell lymphoma', 'lymphoma']}
ORG = {'BRCA': 'breast', 'LUAD': 'lung', 'LUSC': 'lung', 'COAD': 'colon', 'READ': 'rectum', 'STAD': 'stomach', 'ESCA': 'esophagus',
       'UCEC': 'endometrium', 'UCS': 'uterus', 'CESC': 'cervix', 'HNSC': 'oral mucosa', 'BLCA': 'bladder', 'PRAD': 'prostate', 'KIRC': 'kidney',
       'KIRP': 'kidney', 'KICH': 'kidney', 'LIHC': 'liver', 'CHOL': 'liver', 'PAAD': 'pancreas', 'THCA': 'thyroid', 'SKCM': 'skin', 'UVM': 'eye',
       'OV': 'ovary', 'MESO': 'pleura', 'LGG': 'brain', 'GBM': 'brain', 'SARC': 'soft tissue', 'ACC': 'adrenal gland', 'PCPG': 'adrenal gland',
       'THYM': 'thymus', 'TGCT': 'testis', 'TCGT': 'testis', 'DLBC': 'lymph node'}


def main():
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device('cuda')
    from conch.open_clip_custom import create_model_from_pretrained, tokenize, get_tokenizer
    m, _ = create_model_from_pretrained('conch_ViT-B-16', checkpoint_path='inputs/models/CONCH/pytorch_model.bin')
    m.eval().to(dev); tok = get_tokenizer()

    def emb(words):
        with torch.no_grad():
            e = m.encode_text(tokenize(texts=[t.format(w) for w in words for t in TEMPLATES], tokenizer=tok).to(dev))
        return F.normalize(F.normalize(e, dim=-1).mean(0), dim=0)
    base = {c: emb(syn) for c, syn in CLASSES.items()}
    W = m.visual.proj_contrast.detach().float(); scale = m.logit_scale.exp().item()
    proj = {}
    for f in glob.glob('inputs/feats/manifest_*.tsv'):
        p = os.path.basename(f)[9:-4]
        for l in open(f):
            proj[l.split('\t')[0]] = p
    Tp = {}
    for p in set(proj.values()):
        T = dict(base)
        T['tumor'] = emb(TUM.get(p, ['tumor', 'carcinoma']) + ['malignant tumor cells'])
        T['normal epithelium'] = emb([f'normal {ORG.get(p, "")} tissue', 'non-neoplastic parenchyma', 'benign tissue'])
        Tp[p] = torch.stack([T[c] for c in CLASSES])
    sids = sorted(os.path.basename(x)[:-4] for x in glob.glob(f'{FD}/*.npy') if not x.endswith('.coords.npy'))
    todo = [s for s in sids if not os.path.exists(f'{OUT}/{s}.npy') and s in proj]
    print('slides', len(todo), 'projects', len(Tp), flush=True)
    torch.set_num_threads(2)
    load = lambda s: (s, torch.from_numpy(np.load(f'{FD}/{s}.npy')).pin_memory())
    with ThreadPoolExecutor(4) as ex:
        q = deque(ex.submit(load, s) for s in todo[:16]); nxt = 16
        while q:
            s, x = q.popleft().result()
            if nxt < len(todo):
                q.append(ex.submit(load, todo[nxt])); nxt += 1
            with torch.no_grad():
                xg = x.to(dev, non_blocking=True).float(); T = Tp[proj[s]]
                p_ = torch.cat([(scale * F.normalize(xg[i:i + 65536] @ W.to(dev), dim=-1) @ T.t()).softmax(-1) for i in range(0, xg.shape[0], 65536)])
            np.save(f'{OUT}/{s}.npy', p_.half().cpu().numpy())
    print('done', flush=True)


if __name__ == '__main__':
    main()
