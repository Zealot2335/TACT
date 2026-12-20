import numpy as np, csv
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
import matplotlib.pyplot as plt
plt.rcParams['pdf.fonttype']=42
sensors=['xela','tac02','gsmini','9dtact']
names=['Xela','TAC-02','GelSight Mini','9DTact']
models=['clock','level','touch','both','tcn']
rows=[]
fig,axes=plt.subplots(2,2,figsize=(8,3.9),constrained_layout=True)
fig2,ax=plt.subplots(figsize=(7.8,2.65),constrained_layout=True)
for i,s in enumerate(sensors):
 a=np.load(s+'_scores.npz')
 p,t,y,e=[a[k] for k in 'ptye']
 n=e.max()+1
 ids=np.unique(e[y==1])
 print(s,len(y),n,len(ids),np.sum(y==1),np.bincount(y),np.sum((t==0)&(y==1)))
 rng=np.random.default_rng(709)
 w=np.zeros((1000,n))
 for k in range(1,5):
  g=np.unique(e[p==k])
  w[:,g]=rng.multinomial(len(g),np.ones(len(g))/len(g),1000)
 # Compare positive and control frames on identical probe and index.
 key=p*(t.max()+1)+t
 order=np.argsort(key)
 b=key[order]
 pos=np.where(y==1)[0]
 blocks=[order[l:r] for l,r in zip(np.searchsorted(b,key[pos]),np.searchsorted(b,key[pos],'right'))]
 left=np.repeat(pos,list(map(len,blocks)))
 right=np.concatenate(blocks)
 ok=y[right]!=1
 l,r=left[ok],right[ok]
 def mat(v):
  return np.bincount(e[l]*n+e[r],weights=v,minlength=n*n).reshape(n,n)
 den=mat(np.ones(len(l)))
 def boot(m):return ((w@m)*w).sum(1)
 norm=boot(den)
 print('support',len(l),len(np.unique(l)),len(np.unique(e[l])),sum(y[r]==0))
 sub=axes.flat[i]
 for k in range(1,5):
  mask=p==k
  z=np.bincount(t[mask],weights=y[mask]==1)/np.bincount(t[mask])
  sub.plot(z,lw=1,label='P'+str(k))
 sub.set_title(names[i],loc='left',fontsize=10)
 sub.set_ylabel('Fraction');sub.set_xlabel('Frame index')
 sub.spines[['top','right']].set_visible(False)
 if i==0:sub.legend(ncol=2,fontsize=7)
 for j,m in enumerate(models):
  q=np.load(s+"_tcn.npy") if j==4 else a[m];v=q[:,1]
  win=(v[l]>v[r])+0.5*(v[l]==v[r])
  est=win.mean()
  dist=boot(mat(win))/norm
  lo,hi=np.quantile(dist,[.025,.975])
  if j==2: base=dist
  if j==3:print('paired delta',np.quantile(dist-base,[.025,.975]))
  pred=q.argmax(1)
  hits=np.mean([y[np.where(e==h)[0][v[e==h].argmax()]]==1 for h in ids])
  vals=[(pred==y).mean(),f1_score(y,pred,average='macro'),average_precision_score(y==1,v),roc_auc_score(y==1,v),est,lo,hi,win[y[r]==0].mean(),win[y[r]==2].mean(),hits]
  rows.append([s,m]+vals)
  print(m,*['%.3f'%z for z in vals])
  if j:
   ax.errorbar(est,i+(j-2.5)*.18,xerr=[[est-lo],[hi-est]],fmt='o',ms=5,capsize=2,color=['','gray','#00796b','#c85527','#294d9b'][j],label=['','Level','Touch','Touch + index','TCN'][j] if i==0 else None)
ax.axvline(.5,color='k',ls=':',lw=1)
ax.set_yticks(range(4),names);ax.invert_yaxis()
ax.set_xlabel('Matched pair concordance');ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
ax.spines[['top','right']].set_visible(False)
fig.savefig('timing.pdf');fig2.savefig('matched.pdf')
with open('metrics.csv','w',newline='') as f:
 writer=csv.writer(f);writer.writerow('sensor model accuracy macroF1 AP AUC matched lo hi static gross hit'.split());writer.writerows(rows)


