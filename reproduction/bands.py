"""Compare every eligible positive with negatives from other episodes in a time band."""
import csv
import numpy as np
import matplotlib.pyplot as plt

sensors=['xela','tac02','gsmini','9dtact']
models=['clock','touch','both','tcn']
widths=[0,1,2,5,10,20,50,100,np.inf]
fig,axes=plt.subplots(1,4,figsize=(8.4,2.55),sharey=True)
plt.rcParams['pdf.fonttype']=42
rng=np.random.default_rng(709)
intervals=[]
changes=[]
with open('bands.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['sensor','probe','width','pairs']+models)
    for sensor,ax,title in zip(sensors,axes,['Xela','TAC-02','GelSight Mini','9DTact']):
        a=dict(np.load(sensor+'_scores.npz'))
        a['tcn']=np.load(sensor+'_tcn.npy')
        scores=np.stack([a[k][:,1] for k in models],axis=1)
        folds=[]
        points=[]
        for k in range(1,5):
            test=a['p']==k
            pos=np.flatnonzero(test & (a['y']==1))
            neg=np.flatnonzero(test & (a['y']!=1))
            episodes,ids=np.unique(a['e'],return_inverse=True)
            ids-=ids[test].min()
            n=len(np.unique(ids[test]))
            assert ids[test].max()==n-1
            matrices=np.zeros((len(widths),5,n,n))
            for i in pos:
                j=neg[a['e'][neg]!=a['e'][i]]
                bins=np.searchsorted(widths,abs(a['t'][j]-a['t'][i]))*n+ids[j]
                def accumulate(weights=None):
                    return np.bincount(bins,weights=weights,minlength=len(widths)*n).reshape(-1,n)
                matrices[:,0,ids[i]]+=accumulate()
                credit=(scores[i]>scores[j])+0.5*(scores[i]==scores[j])
                for col in range(4):
                    matrices[:,col+1,ids[i]]+=accumulate(credit[:,col])
            matrices=matrices.cumsum(axis=0)
            counts=matrices.sum(axis=(2,3))
            values=counts[:,1:]/counts[:,:1]
            W=rng.multinomial(n,np.ones(n)/n,2000).astype(float)
            draws=np.einsum('bi,wmij,bj->bwm',W,matrices,W,optimize=True)
            assert (draws[:,:,0]>0).all()
            folds.append(draws[:,:,1:]/draws[:,:,:1])
            assert values[0,0]==.5
            points.append(values)
            for w,row,n in zip(widths,values,counts[:,0]):
                writer.writerow([sensor,k,w,int(n),*row])
        avg=np.mean(points,axis=0)
        boot=np.mean(folds,axis=0)
        # Paired comparison of two ranking contrasts on the same resampled trials.
        gain=boot[:,:,2]-boot[:,:,1]
        shift=gain[:,-1]-gain[:,widths.index(5)]
        point=avg[:,2]-avg[:,1]
        changes.append([sensor,point[-1]-point[widths.index(5)],*np.quantile(shift,[.00625,.99375])])
        for i,w in enumerate(widths):
            delta=boot[:,i,2]-boot[:,i,1]
            intervals.append([sensor,w,avg[i,2]-avg[i,1],*np.quantile(delta,[.025,.975])])
        print(sensor,np.round(avg[[0,3,5,-1]],4),flush=True)
        for line,color,marker,label in zip(avg.T,['#576475','#008371','#cf501c','#3859a7'],['o','s','^','D'],['Clock','Touch','Both','TCN']):
            ax.plot(line,color=color,marker=marker,ms=3,lw=1.3,label=label)
        ax.set_xticks([0,1,3,5,7,8],['0','1','5','20','100','all'])
        ax.tick_params(labelsize=8)
        ax.grid(axis='y',alpha=.22)
        ax.set_title(title,fontsize=10,loc='left')
        for edge in ['top','right']: ax.spines[edge].set_visible(False)
axes[0].set_ylabel('Concordance',fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper center',frameon=False,fontsize=9)
fig.subplots_adjust(left=.075,right=.985,bottom=.23,top=.72,wspace=.15)
fig.text(.5,.025,'Maximum index difference (native frames, categorical spacing)',ha='center',fontsize=9)
fig.savefig('bands.pdf')

with open('band_ci.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['sensor','width','both_minus_touch','lower','upper'])
    writer.writerows(intervals)

with open('changes.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['sensor','unrestricted_minus_five_gain','lower','upper'])
    writer.writerows(changes)
