import numpy as np,csv
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
with open('shuffle.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('sensor model probe observed expected difference'.split())
 for s in ['xela','tac02','gsmini','9dtact']:
  a=np.load(s+'_scores.npz')
  for m in ['clock','level','touch','both','tcn']:
   v=(np.load(s+'_tcn.npy') if m=='tcn' else a[m])[:,1]
   stats=[]
   for k in range(1,5):
    mask=a['p']==k
    y=a['y'][mask]==1;t=a['t'][mask];u=v[mask]
    r=rankdata(u);n=y.sum()
    mean=np.bincount(t,weights=r)/np.bincount(t)
    scale=n*(len(y)-n)
    obs=roc_auc_score(y,u)
    expected=(mean[t[y]].sum()-n*(n+1)/2)/scale
    diff=(r[y]-mean[t[y]]).sum()/scale
    assert abs(obs-expected-diff)<1e-9
    stats.append([obs,expected,diff])
    w.writerow([s,m,k,*stats[-1]])
   print(s,m,*np.round(np.mean(stats,0),4))
