import numpy as np,csv
from sklearn.metrics import average_precision_score
rng=np.random.default_rng(709)
with open('paired.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('sensor contrast metric estimate lower upper'.split())
 for s in ['xela','tac02','gsmini','9dtact']:
  a=np.load(s+'_scores.npz')
  metrics=[]
  for k in range(1,5):
   mask=a['p']==k
   y=a['y'][mask]==1;t=a['t'][mask];e=np.unique(a['e'][mask],return_inverse=True)[1]
   n=e.max()+1
   weights=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,2000)])
   def stat(m):
    u=(np.load(s+'_tcn.npy') if m=='tcn' else a[m])[mask,1]
    num=np.zeros((2,n,n));den=np.zeros_like(num)
    for j in range(n):
     neg=(e==j)&~y
     z=np.sort(u[neg])
     b=np.searchsorted(z,u[y]);c=np.searchsorted(z,u[y],'right')
     num[0,:,j]=np.bincount(e[y],weights=(b+c)/2,minlength=n)
     den[0,:,j]=np.bincount(e[y],minlength=n)*len(z)
     arr=np.full(t.max()+1,np.nan);arr[t[neg]]=u[neg]
     v=arr[t[y]]
     num[1,:,j]=np.bincount(e[y],weights=(u[y]>v)+.5*(u[y]==v),minlength=n)
     den[1,:,j]=np.bincount(e[y],weights=np.isfinite(v).astype(float),minlength=n)
    def calc(m):return ((weights@m)*weights).sum(2)
    return calc(num)/calc(den)
   metrics.append([stat(m) for m in ['touch','both','tcn']])
  u,b,h=np.mean(metrics,axis=0)
  for name,vals in [('both-touch',b-u),('tcn-both',h-b),('both',b)]:
   for metric,q in zip(['auc','matched'],vals):
    z=[q[0],*np.quantile(q[1:],[.025,.975])]
    w.writerow([s,name,metric,*z])
    print(s,name,metric,np.round(z,4))
