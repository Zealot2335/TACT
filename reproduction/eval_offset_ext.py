import csv,numpy as np,sys
sys.path.insert(0,'.')
from external import matched
from sklearn.metrics import roc_auc_score
m=np.load('ext_meta.npz'); out=np.load('offset_ext.npy',allow_pickle=True).item(); Y=m['y']; T=m['index']
with open('offset_ext_summary.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['split','delay','auc','C'])
    for scheme in ['pose','object']:
        g=m['pose' if scheme=='pose' else 'obj']
        for i,d in enumerate([0,5,10,20,40]):
            a=np.mean([roc_auc_score(Y[g==k],out[scheme][k][i]) for k in np.unique(g)])
            c=np.mean([matched(Y[g==k],out[scheme][k][i],T[g==k],np.ones((g==k).sum(),bool)) for k in np.unique(g)])
            w.writerow([scheme,d,round(float(a),6),round(float(c),6)])
print(open('offset_ext_summary.csv').read())
