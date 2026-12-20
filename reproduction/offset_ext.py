import sys,numpy as np,time
sys.path.insert(0,'.')
from external import load_dataset, matched
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
F,m=load_dataset('../crisp/data'); Y=m['y']; T=m['index'].astype('f')
print('loaded',F.shape,flush=True)
delays=[0,5,10,20,40]
out={'pose':{},'object':{}}
for scheme in ['pose','object']:
    groups=m['pose' if scheme=='pose' else 'obj']
    for k in np.unique(groups):
        te=groups==k; tr=~te
        X=np.c_[F,T]
        t0=time.time()
        clf=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=31,random_state=17).fit(X[tr],Y[tr])
        preds=[]
        for d in delays:
            Z=X[te].copy(); Z[:,-1]=T[te]+d
            p=clf.predict_proba(Z)[:,1].astype('f'); preds.append(p)
        saved=np.load(f'ext_indexed_{scheme}_{k}.npy')
        print(scheme,k,'match0',np.array_equal(preds[0],saved),'sec',round(time.time()-t0,1),flush=True)
        out[scheme][k]=preds
np.save('offset_ext.npy',out,allow_pickle=True)
import csv
with open('offset_ext_summary.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['split','delay','auc','C'])
    for scheme in ['pose','object']:
        g=m['pose' if scheme=='pose' else 'obj']
        for i,d in enumerate(delays):
            a=np.mean([roc_auc_score(Y[g==k],out[scheme][k][i]) for k in np.unique(g)])
            c=np.mean([matched(Y[g==k],out[scheme][k][i],T[g==k],np.ones((g==k).sum(),bool)) for k in np.unique(g)])
            w.writerow([scheme,d,round(float(a),6),round(float(c),6)])
            print(scheme,d,round(a,4),round(c,4),flush=True)

