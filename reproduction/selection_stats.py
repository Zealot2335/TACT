import csv,numpy as np
r=list(csv.DictReader(open('selection.csv')))
A=[x for x in r if x['by_auc']=='1']; C=[x for x in r if x['by_C']=='1']
d=np.array([float(c['C'])-float(a['C']) for a,c in zip(A,C)])
rng=np.random.default_rng(20261219); sensors=sorted(set(x['sensor'] for x in A)); tests=sorted(set(x['test'] for x in A))
means=np.array([d[[i for i,x in enumerate(A) if x['sensor']==s]].mean() for s in sensors])
tm=np.array([d[[i for i,x in enumerate(A) if x['test']==t]].mean() for t in tests])
gb=[d[rng.integers(0,16,16)].mean() for _ in range(20000)]
cb=[means[rng.integers(0,4,4)].mean() for _ in range(20000)]
tb=[tm[rng.integers(0,4,4)].mean() for _ in range(20000)]
sf=(np.array([rng.choice([-1,1],16)*d for _ in range(20000)]).mean(1))
with open('selection_stats.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['quantity','value'])
    for k,v in [('mean_diff',d.mean()),('group_lo',np.quantile(gb,.025)),('group_hi',np.quantile(gb,.975)),('cluster_lo',np.quantile(cb,.025)),('cluster_hi',np.quantile(cb,.975)),('test_cluster_lo',np.quantile(tb,.025)),('test_cluster_hi',np.quantile(tb,.975)),('positive',int((d>0).sum())),('signflip_p',float((abs(sf)>=abs(d.mean())).mean()))]: w.writerow([k,round(float(v),6)])
print(open('selection_stats.csv').read())
print('total positive gain',sum(x for x in d if x>0),'pose3',d[2],'excluding',(d.sum()-d[2])/5)
