import csv,numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
threadpool_limits(1)
choices=list(csv.DictReader(open('selection.csv')))
rng=np.random.default_rng(709)
all_sensors=[]
with open('offset.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['sensor','delay','auc_choice','matched_choice','touch','both','delta','lo','hi'])
    for sensor in ['xela','tac02','gsmini','9dtact']:
        meta=dict(np.load(sensor+'_scores.npz'))
        p,t,y,e=[meta[k] for k in 'ptye']
        both=np.load(sensor+'_offset.npy')
        touch=np.load(sensor+'_touch_nested.npz')
        folds=[]
        for k in range(1,5):
            test=p==k
            labels=y[test]==1
            ids=np.unique(e[test],return_inverse=True)[1]
            n=ids.max()+1
            weights=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,2000)])
            counts=weights@np.bincount(ids[labels],minlength=n)*(weights@np.bincount(ids[~labels],minlength=n))
            def auc(s):
                wins=np.zeros((n,n))
                for j in range(n):
                    z=np.sort(s[(ids==j)&~labels])
                    credit=(np.searchsorted(z,s[labels])+np.searchsorted(z,s[labels],'right'))*.5
                    wins[:,j]=np.bincount(ids[labels],weights=credit,minlength=n)
                draws=((weights@wins)*weights).sum(1)/counts
                assert abs(draws[0]-roc_auc_score(labels,s))<1e-8
                return draws
            selected=[next(row['model'] for row in choices if row['sensor']==sensor and int(row['test'])==k and row[col]=='1') for col in ['by_auc','by_C']]
            delays=[0,5,10,20,40]
            metrics={'touch':np.tile(auc(touch[str(k)]),(5,1)),'both':np.array([auc(row[test]) for row in both])}
            if 'clock' in selected:
                X=np.arange(t.max()+41)[:,None]
                scores=sum(ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,n_jobs=1,random_state=seed).fit(t[~test,None],y[~test]).predict_proba(X)[:,1]/3 for seed in [17,29,43]).astype('f')
                assert np.array_equal(scores[t[test]],np.load(sensor+'_clock_nested.npz')[str(k)])
                metrics['clock']=np.array([auc(scores[t[test]+d]) for d in delays])
            folds.append([metrics[m] for m in selected+['touch','both']])
        all_sensors.append(np.mean(folds,axis=0))
    for name,values in zip(['xela','tac02','gsmini','9dtact','mean'],all_sensors+[np.mean(all_sensors,axis=0)]):
        for i,d in enumerate(delays):
            delta=values[1,i]-values[0,i]
            writer.writerow([name,d,*values[:,i,0],delta[0],*np.quantile(delta[1:],[.025,.975])])
            if name=='mean' or d==40: print(name,d,np.round(values[:,i,0],4),np.round(np.quantile(delta[1:],[.025,.975]),4))
