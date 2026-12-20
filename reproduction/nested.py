"""Nested calibration. Use --fit with the four extract.py outputs to rebuild scores."""
import csv, sys
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor


def train(sensor, meta):
    raw=np.load(sensor+'.npz')
    rows=np.vstack([raw[k] for k in raw.files])
    p,t,y=rows[:,:3].astype(int).T
    for key,val in zip('pty',(p,t,y)):
        assert np.array_equal(meta[key],val)
    x=rows[:,3:]
    d=x-x[np.arange(len(x))-np.minimum(t,5)]
    features=np.c_[x,d,np.linalg.norm(x,axis=1),np.linalg.norm(d,axis=1)]
    for model,X in [('both',np.c_[t,features]),('touch',features),('clock',t[:,None])]:
        scores={}
        for size in [1,2]:
            for excluded in combinations(range(1,5),size):
                mask=np.isin(p,excluded)
                prob=np.zeros(mask.sum())
                def fit_seed(seed):
                    tree=ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,n_jobs=1,random_state=seed)
                    tree.fit(X[~mask],y[~mask])
                    return tree.predict_proba(X[mask])[:,1]/3
                with ThreadPoolExecutor(3) as pool:
                    prob=sum(pool.map(fit_seed,[17,29,43]))
                scores[''.join(map(str,excluded))]=prob.astype('f')
        np.savez_compressed(f'{sensor}_{model}_nested.npz',**scores)
        print(sensor,model,flush=True)


def evaluate(sensor,meta,model,writer):
    p,e,y=(meta[k] for k in 'pey')
    scores=np.load(f'{sensor}_{model}_nested.npz')
    trials=[]
    for episode in np.unique(e):
        idx=np.flatnonzero(e==episode)
        onset=np.flatnonzero(y[idx]==1)
        if len(onset) and onset[0]>0 and np.all(y[idx[:onset[0]]]==0):
            start=onset[0]
            assert np.all(y[idx[start:start+5]]==1) and y[idx[start+5]]!=1
            trials.append((p[idx[0]],idx[:start],idx[start:start+5],idx[start+5:]))
    for k in range(1,5):
        values=np.zeros(len(y))
        for j in range(1,5):
            excluded=sorted({j,k})
            mask=np.isin(p,excluded)
            values[p==j]=scores[''.join(map(str,excluded))][p[mask]==j]
        before,during=np.array([(values[b].max(),values[w].max()) for group,b,w,_ in trials if group!=k]).T
        def objective(q):
            return np.sum((before<=q)&(during>q)),-np.sum(before>q),q
        candidates=np.unique(np.r_[before,during])
        threshold=max((q for q in candidates if (before>q).sum()<=len(before)//10),key=objective)
        counts=np.zeros(4,int)
        for group,b,w,l in trials:
            if group==k:
                outcome=next((i for i,part in enumerate((b,w,l)) if (values[part]>threshold).any()),3)
                counts[outcome]+=1
        pre,win=np.array([(values[b].max(),values[w].max()) for group,b,w,_ in trials if group==k]).T
        oracle=max(np.sum((pre<=q)&(win>q)) for q in np.unique(np.r_[pre,win]) if np.sum(pre>q)<=len(pre)//10)
        writer.writerow([sensor,model,k,float(threshold),*counts,oracle])

with open('nested.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['sensor','model','probe','threshold','early','hits','late','miss','oracle'])
    for sensor in ['xela','tac02','gsmini','9dtact']:
        meta=np.load(sensor+'_scores.npz')
        if '--fit' in sys.argv:
            train(sensor,meta)
        for model in ['both','touch','clock']:
            evaluate(sensor,meta,model,writer)


