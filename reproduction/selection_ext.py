import sys,numpy as np,csv,time
sys.path.insert(0,'.')
from external import load_dataset, matched
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
F,m=load_dataset('../crisp/data'); Y=m['y']; T=m['index'].astype('f')
cands=['clock','tactile','indexed']
def X(c): return T[:,None] if c=='clock' else (F if c=='tactile' else np.c_[F,T])
Xall={c:X(c) for c in cands}
def outer_pred(scheme,k,c):
    if c=='tactile': return np.load(f'ext_{scheme}_{k}.npy')
    return np.load(f'ext_{c}_{scheme}_{k}.npy')
rows=[]; t0=time.time()
for scheme in ['pose','object']:
    groups=m['pose' if scheme=='pose' else 'obj']; gs=list(np.unique(groups))
    for k in gs:
        ia={c:[] for c in cands}; ic={c:[] for c in cands}
        for j in gs:
            if j==k: continue
            trg=[g for g in gs if g!=k and g!=j][0]; tr=groups==trg; te=groups==j
            for c in cands:
                clf=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=31,random_state=17).fit(Xall[c][tr],Y[tr])
                p=clf.predict_proba(Xall[c][te])[:,1].astype('f')
                ia[c].append(roc_auc_score(Y[te],p)); ic[c].append(matched(Y[te],p,T[te],np.ones(int(te.sum()),bool)))
            print(scheme,k,j,'done',round(time.time()-t0),flush=True)
        ia={c:float(np.mean(v)) for c,v in ia.items()}; ic={c:float(np.mean(v)) for c,v in ic.items()}
        ba=max(cands,key=lambda c:ia[c]); bc=max(cands,key=lambda c:ic[c])
        out={}
        for c in cands:
            p=outer_pred(scheme,k,c); out[c]=(float(roc_auc_score(Y[groups==k],p)),float(matched(Y[groups==k],p,T[groups==k],np.ones(int((groups==k).sum()),bool))))
        rows.append(dict(split=scheme,outer=str(k),**{'ia_'+c:ia[c] for c in cands},**{'ic_'+c:ic[c] for c in cands},
                    by_auc=ba,by_C=bc,auc_sel_auc=out[ba][0],auc_sel_C=out[ba][1],C_sel_auc=out[bc][0],C_sel_C=out[bc][1],
                    **{('auc_'+c):out[c][0] for c in cands},**{('C_'+c):out[c][1] for c in cands}))
with open('selection_ext.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for scheme in ['pose','object']:
    q=[r for r in rows if r['split']==scheme]
    print(scheme,'byauc C',np.mean([r['auc_sel_C'] for r in q]).round(4),'byC C',np.mean([r['C_sel_C'] for r in q]).round(4),
          'byauc AUC',np.mean([r['auc_sel_auc'] for r in q]).round(4),'byC AUC',np.mean([r['C_sel_auc'] for r in q]).round(4),
          [r['by_auc'] for r in q],[r['by_C'] for r in q],flush=True)


