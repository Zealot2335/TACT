import numpy as np,csv
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
with open('sensitivity.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('sensor model probe auc matched shuffle eligible exact early5 late5'.split())
 for s in ['xela','tac02','gsmini','9dtact']:
  a=np.load(s+'_scores.npz')
  y,t,p,e=[a[k] for k in 'ytpe']
  for m in ['clock','touch','both','tcn','frozen']:
   v=(np.load(s+'_'+m+'.npy') if m in ['frozen','tcn'] else a[m])[:,1]
   rows=[]
   for k in range(1,5):
    mask=p==k;z=y[mask]==1;u=v[mask];time=t[mask]
    auc=roc_auc_score(z,u)
    ranks=rankdata(u)
    mu=np.bincount(time,weights=ranks)/np.bincount(time)
    expected=(mu[time[z]].sum()-z.sum()*(z.sum()+1)/2)/(z.sum()*(~z).sum())
    pairs=np.concatenate([np.sign(u[z&(time==i),None]-u[~z&(time==i)]).ravel() for i in np.unique(time[z])])
    matched=.5+.5*pairs.mean()
    trials=[]
    for j in np.unique(e[mask]):
     ix=np.flatnonzero(e==j)
     pos=np.flatnonzero(y[ix]==1)
     if not len(pos) or pos[0]==0 or np.any(y[ix[:pos[0]]]!=0):continue
     assert len(pos)==5 and pos[-1]-pos[0]==4
     trials.append((v[ix],pos[0]))
    def hits(lead,lag):
     pre=np.array([u[:max(0,i-lead)].max(initial=-np.inf) for u,i in trials])
     win=np.array([u[max(0,i-lead):i+5+lag].max() for u,i in trials])
     return max(np.sum((pre<=q)&(q<win)) for q in np.unique(np.r_[-np.inf,pre,win]) if np.sum(q<pre)<=int(len(pre)*.1))
    row=[auc,matched,expected,len(trials),hits(0,0),hits(5,0),hits(0,5)]
    rows.append(row);w.writerow([s,m,k,*row])
   print(s,m,*np.round(np.mean(rows,0)[:3],4),*np.sum(rows,0)[3:].astype(int))
