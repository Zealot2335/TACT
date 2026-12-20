oracle=open('bounds.txt','w')
import numpy as np,csv
with open('events.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('sensor model budget eligible hit early late miss median_delay'.split())
 for s in ['xela','tac02','gsmini','9dtact']:
  a=np.load(s+'_scores.npz')
  y=a['y'];e=a['e'];probe=a['p']
  episodes=[]
  for h in np.unique(e):
   ii=np.where(e==h)[0]
   z=y[ii]
   if not np.any(z==1):continue
   l=np.where(z==1)[0][0]
   if l<1 or np.any(z[:l]!=0):continue
   r=l+np.where(np.r_[z[l:]!=1,True])[0][0]
   episodes.append((ii,l,r))
  for m in ['clock','level','touch','both','tcn']:
   v=(np.load(s+'_tcn.npy') if m=='tcn' else a[m])[:,1]
   before=np.array([v[ii[:l]].max() for ii,l,r in episodes])
   for budget in [.05,.10,.20]:
    threshold=np.sort(before)[::-1][int(len(before)*budget)]
    hit=[];early=late=miss=0
    for ii,l,r in episodes:
     alarm=np.where(v[ii]>threshold)[0]
     if not len(alarm):miss+=1
     elif alarm[0]<l:early+=1
     elif alarm[0]<r:hit.append(alarm[0]-l)
     else:late+=1
    res=[s,m,budget,len(episodes),len(hit),early,late,miss,np.median(hit) if hit else '-']
    w.writerow(res)
    if budget==.1: print(*res)
    total=0
    for k in range(1,5):
     pairs=np.array([(v[ii[:l]].max(),v[ii[l:r]].max()) for ii,l,r in episodes if probe[ii[0]]==k])
     pre,win=pairs.T
     thresholds=np.unique(np.r_[-np.inf,pre,win])
     total+=max(np.sum((pre<=th)&(win>th)) for th in thresholds if np.sum(pre>th)<=int(len(pre)*budget))
    print(s,m,budget,total,file=oracle)

oracle.close()


