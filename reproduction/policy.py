import numpy as np,csv
rows=list(csv.DictReader(open('nested.csv')))
with open('policy.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['sensor','probe','delay','early','timely','late','silent','changed'])
    totals=np.zeros((5,5),int)
    for sensor in ['xela','tac02','gsmini','9dtact']:
        m=dict(np.load(sensor+'_scores.npz'))
        pred=np.load(sensor+'_offset.npy')
        for k in range(1,5):
            row=next(r for r in rows if r['sensor']==sensor and int(r['probe'])==k and r['model']=='both')
            decisions=[]
            for episode in np.unique(m['e'][m['p']==k]):
                idx=np.flatnonzero(m['e']==episode)
                y=m['y'][idx]
                pos=np.flatnonzero(y==1)
                if not len(pos) or not pos[0] or y[:pos[0]].any(): continue
                trigger=pred[:,idx]>float(row['threshold'])
                decisions.append(np.where(trigger.any(1),np.searchsorted([pos[0],pos[0]+5],trigger.argmax(1),side='right'),3))
            original=np.array(decisions)[:,0]
            for i,(d,arr) in enumerate(zip([0,5,10,20,40],np.array(decisions).T)):
                values=np.r_[np.bincount(arr,minlength=4),sum(arr!=original)]
                totals[i]+=values
                w.writerow([sensor,k,d,*values])
    print(totals)
