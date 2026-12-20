"""Repeat the five-frame vs unrestricted comparison on ARQ-CRISP."""
from external_ci import FOLDS,pred,np,csv
meta=dict(np.load('ext_meta.npz'))
rng=np.random.default_rng(709)
with open('external_bands.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['split','contrast','estimate','lower','upper'])
    for scheme,keys in FOLDS.items():
        folds=[]
        for key in keys:
            mask=meta['obj' if scheme=='object' else 'pose']==key
            y=meta['y'][mask].astype(bool)
            t=meta['index'][mask]
            ids=np.unique(meta['episode'][mask],return_inverse=True)[1]
            n=ids.max()+1
            scores=[pred(scheme,key,name) for name in ['tactile','indexed']]
            matrices=np.zeros((2,3,n,n))
            for j in range(n):
                negatives=np.flatnonzero((ids==j)&~y)
                positives=np.flatnonzero((ids!=j)&y)
                lookup=np.full(t.max()+11,-1)
                lookup[t[negatives]+5]=negatives
                nearby=lookup[t[positives,None]+np.arange(11)]
                a,b=np.where(nearby>=0)
                for band,idx in enumerate([positives,positives[a]]):
                    matrices[band,0,:,j]=np.bincount(ids[idx],minlength=n)*(1 if band else len(negatives))
                    for col,s in enumerate(scores,1):
                        if band:
                            u,v=s[idx],s[nearby[a,b]]
                            wins=(u>v)+.5*(u==v)
                        else:
                            z=np.sort(s[negatives])
                            wins=.5*(np.searchsorted(z,s[idx])+np.searchsorted(z,s[idx],'right'))
                        matrices[band,col,:,j]=np.bincount(ids[idx],weights=wins,minlength=n)
            weights=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,2000)])
            totals=np.einsum('bi,wmij,bj->bwm',weights,matrices,weights,optimize=True)
            assert (totals[:,:,0]>0).all()
            folds.append((totals[:,:,2]-totals[:,:,1])/totals[:,:,0])
        full,local=np.mean(folds,axis=0).T
        for name,x in [('all',full),('five',local),('change',full-local)]:
            writer.writerow([scheme,name,x[0],*np.quantile(x[1:],[.025,.975])])
