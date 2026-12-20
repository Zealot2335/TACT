import numpy as np,csv
from sklearn.metrics import roc_auc_score
with open('controls.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('sensor model probe auc matched late pairs'.split())
 for s in ['xela','tac02','gsmini','9dtact']:
  a=np.load(s+'_scores.npz')
  p,t,y,e=[a[k] for k in 'ptye']
  for m in ['clock','level','touch','both','tcn']:
   v=(np.load(s+'_tcn.npy') if m=='tcn' else a[m])[:,1]
   vals=[]
   for k in range(1,5):
    sel=p==k
    auc=roc_auc_score(y[sel]==1,v[sel])
    mask=sel&(y==1)
    idx=np.where(sel&(y!=1))[0]
    idx=idx[np.argsort(t[idx])]
    b=t[idx]
    l=np.searchsorted(b,t[mask]);r=np.searchsorted(b,t[mask],'right')
    pos=np.repeat(np.where(mask)[0],r-l)
    neg=np.concatenate([idx[i:j] for i,j in zip(l,r)])
    win=(v[pos]>v[neg])+.5*(v[pos]==v[neg])
    vals.append([auc,win.mean(),win[t[pos]>=5].mean()])
    w.writerow([s,m,k,*vals[-1],len(pos)])
   print(s,m,*np.round(np.mean(vals,0),3),np.round(np.array(vals)[:,1],3))
