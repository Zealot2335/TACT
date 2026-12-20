import numpy as np,csv
from sklearn.metrics import roc_auc_score
models=['clock','touch','both']
with open('selection.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['sensor','test','model','inner_auc','inner_C','auc','C','local','by_auc','by_C'])
    for sensor in ['xela','tac02','gsmini','9dtact']:
        data=dict(np.load(sensor+'_scores.npz'))
        p,t,y,e=[data[k] for k in 'ptye']
        cache=[np.load(sensor+'_'+m+'_nested.npz') for m in models]
        results=[]
        for k in range(1,5):
            metrics=[]
            for j in range(1,5):
                excluded=sorted({k,j})
                mask=np.isin(p,excluded)
                key=''.join(map(str,excluded))
                scores=np.stack([m[key][p[mask]==j] for m in cache],axis=1)
                time,episode,positive=t[p==j],e[p==j],y[p==j]==1
                values=[[roc_auc_score(positive,v) for v in scores.T]]
                for width in [0,5]:
                    wins=[]
                    for i in np.flatnonzero(positive):
                        others=scores[(abs(time-time[i])<=width)&(episode!=episode[i])&~positive]
                        wins.append((scores[i]>others)+.5*(scores[i]==others))
                    values.append(np.vstack(wins).mean(0))
                metrics.append(values)
            inner=np.delete(metrics,k-1,axis=0).mean(0)
            choices=inner[:2].argmax(1)
            for i,m in enumerate(models):
                w.writerow([sensor,k,m,*inner[:2,i],*np.array(metrics[k-1])[:,i],*(choices==i).astype(int)])
            results.append(np.array(metrics[k-1])[:,choices])
        print(sensor,np.round(np.mean(results,0),4))
