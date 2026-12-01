import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cohort import RUN, SEED, read_json, save_json

def fit_prob(X, y, train, test):
    model = make_pipeline(StandardScaler(), PCA(n_components=min(32, len(train)-1,X.shape[1]),
                  svd_solver='randomized', random_state=0),
                  LogisticRegression(C=0.1,max_iter=2000))
    model.fit(X[train],y[train])
    return model.predict_proba(X[test])

def group(spec):
    attr, excluded = spec
    qid = np.where(ATTR == attr)[0]
    source = np.asarray([i for i in qid if PAIRS[i] == excluded])
    if not len(source): return None
    remaining = qid[~np.isin(FOLD[qid],excluded)]
    classes, counts = np.unique(LABEL[remaining],return_counts=True)
    classes = classes[counts>=3]
    train = remaining[np.isin(LABEL[remaining],classes)]
    assert not set(PATIENT[train]) & (set(PATIENT[source]) | set(DONOR[source]))
    y = LABEL[train]
    assert len(classes) >= 2 and len(train) == len(set(PATIENT[train]))
    inner = list(StratifiedKFold(3,shuffle=True,random_state=SEED).split(train,y))
    probs, aucs = [], []
    for k in range(8):
        X = SLOTS[:,k]
        oof = np.zeros((len(train),len(classes)))
        for ii,jj in inner:
            oof[jj] = fit_prob(X,LABEL,train[ii],train[jj])
        auc = (roc_auc_score(y,oof[:,1]) if len(classes)==2 else
               roc_auc_score(y,oof,labels=classes,multi_class='ovr',average='macro'))
        aucs.append(float(auc))
        probs.append(fit_prob(X,LABEL,train,source))
    probs = np.stack(probs,axis=1)
    assert np.allclose(probs.sum(axis=2),1.)
    ix = dict(zip(classes,range(len(classes))))
    order = np.argsort(-np.array(aucs),kind='stable').tolist()
    count = {v:int(np.sum(y==v)) for v in classes}
    pred = {}
    for j, i in enumerate(source):
        label = LABEL[i]
        pred[int(QID[i])] = dict(probs=probs[j].round(8).tolist(),matched=(label in ix),
                       p_true=probs[j,:,ix[label]].tolist() if label in ix else None)
    return dict(attr=attr, excluding=list(excluded),classes=classes.tolist(),counts=count,
                train_n=len(train),auc=aucs, order=order, results=pred,
                train_qids=QID[train].tolist())

def main(model, jobs):
    global ATTR,LABEL,FOLD,PATIENT,DONOR,QID,SLOTS,PAIRS
    rows = read_json(RUN/'full_pairs.json')
    with np.load(RUN/f'prefix_{model}.npz') as cache:
        sidx = {s:i for i,s in enumerate(cache['slides'])}
        SLOTS = cache['slot'][[sidx[r['source']] for r in rows]].astype(np.float32)
    ATTR,LABEL,FOLD,PATIENT,DONOR,QID = [np.asarray([r[k] for r in rows]) for k in (
        'attr','label','sf','patient','donor_patient','qid')]
    PAIRS = [tuple(sorted(set([r['sf'],r['df']]))) for r in rows]
    specs = list(itertools.product(sorted(set(ATTR)),sorted(set(PAIRS))))
    with ProcessPoolExecutor(jobs) as pool:
        results = [x for x in pool.map(group,specs) if x]
    assert sum(len(g['results']) for g in results) == len(rows)
    save_json(RUN/f'probes_{model}.json',results)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--jobs',type=int,default=6)
    args=p.parse_args()
    main(args.model,args.jobs)
