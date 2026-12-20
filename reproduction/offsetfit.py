import numpy as np,csv
from sklearn.ensemble import ExtraTreesClassifier
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
threadpool_limits(1)
for sensor in ['xela','tac02','gsmini','9dtact']:
    data=np.load(sensor+'.npz')
    raw=np.vstack([data[k] for k in data.files])
    p,t,y=raw[:,:3].astype(int).T
    x=raw[:,3:]
    d=x-x[np.arange(len(x))-np.minimum(t,5)]
    X=np.c_[t,x,d,np.linalg.norm(x,axis=1),np.linalg.norm(d,axis=1)]
    saved=np.load(sensor+'_both_nested.npz')
    output=np.zeros((5,len(t)),dtype='f')
    def fit(job):
        k,seed=job
        test=p==k
        clf=ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,n_jobs=1,random_state=seed)
        clf.fit(X[~test],y[~test])
        temp=X[test].copy()
        predictions=[]
        for delay in [0,5,10,20,40]:
            temp[:,0]=t[test]+delay
            predictions.append(clf.predict_proba(temp)[:,1]/3)
        return np.array(predictions)
    with ThreadPoolExecutor(6) as pool:
        runs=list(pool.map(fit,[(k,seed) for k in range(1,5) for seed in [17,29,43]]))
    for k in range(1,5):
        output[:,p==k]=sum(runs[(k-1)*3:k*3])
        assert np.array_equal(output[0,p==k],saved[str(k)])
    np.save(sensor+'_offset.npy',output)
    print(sensor,flush=True)
