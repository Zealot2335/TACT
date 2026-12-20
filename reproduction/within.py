import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
threadpool_limits(1)
for sensor in ['xela','tac02','gsmini','9dtact']:
    data=np.load(sensor+'.npz'); raw=np.vstack([data[k] for k in data.files])
    p,t,y=raw[:,:3].astype(int).T; x=raw[:,3:]
    a=np.load(sensor+'_scores.npz'); e=a['e']
    d=x-x[np.arange(len(x))-np.minimum(t,5)]
    Xb=np.c_[t,x,d,np.linalg.norm(x,axis=1),np.linalg.norm(d,axis=1)]; Xt=Xb[:,1:]
    rng=np.random.default_rng(20261219); fold=np.zeros(len(y),int)
    for k in range(1,5):
        ids=np.unique(e[p==k]); rng.shuffle(ids)
        for j,ep in enumerate(ids): fold[e==ep]=j%5
    res={}
    for name,X in [('touch',Xt),('both',Xb)]:
        def fit(f):
            tr=fold!=f; te=~tr; z=np.zeros(te.sum())
            for seed in [17,29,43]:
                clf=ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,n_jobs=1,random_state=seed).fit(X[tr],y[tr])
                z+=clf.predict_proba(X[te])[:,1]/3
            return z
        with ThreadPoolExecutor(5) as pool: r=list(pool.map(fit,range(5)))
        sc=np.zeros(len(y))
        for f,z in enumerate(r): sc[fold==f]=z
        res[name]=sc
    np.savez(sensor+'_within.npz',**res,fold=fold)
import within_ci
