import numpy as np,csv,sys,io
from pathlib import Path
from sklearn.metrics import roc_auc_score
rows=[['sensor','model','auc','C']]
ci=[['sensor','diff','lo','hi']]
rng=np.random.default_rng(20261219)
for s in ['xela','tac02','gsmini','9dtact']:
    a=np.load(s+'_scores.npz'); w=np.load(s+'_within.npz')
    p,t,y,e=[a[k] for k in 'ptye']; f=w['fold']
    assert set(f)==set(range(5))
    assert all(len(set(f[e==j]))==1 for j in np.unique(e))
    probes=[]
    for k in range(1,5):
        m=p==k
        ids,g=np.unique(e[m],return_inverse=True); n=len(ids)
        weights=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,2000)])
        pos=[]; neg=[]
        for i in np.flatnonzero(m&(y==1)):
            j=np.flatnonzero(m&(f==f[i])&(t==t[i])&(y!=1)&(e!=e[i]))
            pos.extend([i]*len(j)); neg.extend(j)
        idx=np.searchsorted(ids,e[pos])*n+np.searchsorted(ids,e[neg])
        def total(v):
            matrix=np.bincount(idx,weights=v,minlength=n*n).reshape(n,n)
            return ((weights@matrix)*weights).sum(1)
        den=total(None); assert den.min()>0
        values=[]
        for model in ['touch','both']:
            u=w[model]; assert np.isfinite(u).all()
            credit=(u[pos]>u[neg])+.5*(u[pos]==u[neg])
            result=total(credit)/den
            assert np.isclose(result[0],credit.mean())
            values.append(result)
        probes.append(values)
    pair=np.mean(probes,0)
    for model,v in zip(['touch','both'],pair):
        auc=np.mean([roc_auc_score(y[f==j]==1,w[model][f==j]) for j in range(5)])
        rows.append([s,model,auc,v[0]])
    d=pair[1]-pair[0]
    ci.append([s,d[0],*np.quantile(d[1:],[.025,.975])])
    print(s,np.round(pair[:,0],4),np.round(ci[-1][1:],4))
for filename,data in [('within.csv',rows),('within_ci.csv',ci)]:
    buf=io.StringIO(); csv.writer(buf,lineterminator='\n').writerows(data)
    path=Path(filename)
    if '--check' in sys.argv:
        saved=list(csv.reader(path.read_text().splitlines()))
        assert len(saved)==len(data) and saved[0]==data[0]
        for a,b in zip(saved[1:],data[1:]):
            n=1 if filename=="within_ci.csv" else 2
            assert a[:n]==b[:n] and np.allclose(np.array(a[n:],float),b[n:],atol=1e-10,rtol=0)
    else: path.write_text(buf.getvalue())
