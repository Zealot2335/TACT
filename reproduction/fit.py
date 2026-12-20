import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score
for s in ['xela','tac02','gsmini','9dtact']:
 a=np.load(s+'.npz')
 data=[a[k] for k in a.files]
 p,t,y=np.vstack(data)[:,:3].astype(int).T
 e=np.repeat(np.arange(len(data)),list(map(len,data)))
 x=np.vstack(data)[:,3:]
 d=x-x[np.arange(len(x))-np.minimum(t,5)]
 h=np.c_[x,d,np.linalg.norm(x,axis=1),np.linalg.norm(d,axis=1)]
 out=dict(p=p,t=t,y=y,e=e)
 for name,z in [('clock',t[:,None]),('level',x),('touch',h),('both',np.c_[t,h])]:
  prob=np.zeros((len(y),3))
  for k in range(1,5):
   m=p==k
   for seed in [17,29,43]:
    clf=ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,n_jobs=4,random_state=seed)
    clf.fit(z[~m],y[~m])
    q=clf.predict_proba(z[m])
    prob[m]+=q/3
  out[name]=prob.astype('f')
  print(s,name,(prob.argmax(1)==y).mean(),average_precision_score(y==1,prob[:,1]))
 np.savez_compressed(s+'_scores.npz',**out)
