import os,sys,subprocess
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import csv, numpy as np
def read(f):
 with open(f+'.csv') as fd:return list(csv.DictReader(fd))
def key(r):return (r['sensor'],r['model'],r['probe'])
ctrl={key(r):r for r in read('controls')}
shuffle={key(r):r for r in read('shuffle')}
with open('bounds.txt') as f:bounds={(s,m):int(h) for s,m,b,h in map(str.split,f) if b=='0.1'}
sens=read('sensitivity')
assert len(sens)==80
for r in sens:
 s,m,p=key(r)
 if m=='frozen':continue
 assert abs(float(ctrl[key(r)]['matched'])-float(r['matched']))<1e-6
 assert abs(float(shuffle[key(r)]['expected'])-float(r['shuffle']))<1e-6
 assert sum(int(a['exact']) for a in sens if key(a)[:2]==(s,m))==bounds[s,m]
for s in ['xela','tac02','gsmini','9dtact']:
 a=np.load(s+'_scores.npz')
 for m in ['clock','level','touch','both','tcn','frozen']:
  q=np.load(s+'_'+m+'.npy') if m in ['tcn','frozen'] else a[m]
  assert q.shape==(len(a['y']),3) and np.allclose(q.sum(1),1)
print('Verified scores, matched concordance, shuffle expectations and alarm bounds.')

for row in read('bands'):
    if row['width']=='0':
        for model in ['clock','touch','both','tcn']:
            ref=ctrl[row['sensor'],model,row['probe']]
            assert int(ref['pairs'])==int(row['pairs']) and abs(float(ref['matched'])-float(row[model]))<1e-8
for row in read('changes'):
    assert (float(row['lower'])>0)==(row['sensor']!='gsmini')
for model,want in [('clock',[34,5,11,298,0,2]),('touch',[23,4,8,313,15,4]),('both',[17,3,13,315,14,2])]:
    counts=np.array([[int(r[k]) for k in ['early','hits','late','miss','oracle']] for r in read('nested') if r['model']==model])
    assert len(counts)==16 and [*counts.sum(0),sum(counts[:,0]*10>counts[:,:4].sum(1))]==want
m=np.load('ext_meta.npz')
assert m['index'].min()>=19 and len(m['y'])==214549 and len(np.unique(m['episode']))==90
assert len(read('external_metrics'))==8 and len(read('external_ci'))==20
for row in read('external_metrics'):
    if row['model']=='indexed':
        assert round(float(row['auc']),3)=={'pose':.822,'object':.767}[row['split']]
for row in read('external_ci'):
    if row['model']=='indexed-clock':
        assert round(float(row['lo']),3)==.007 and round(float(row['hi']),3)=={'pose':.091,'object':.099}[row['split']]
print('Verified time bands, nested calibration and external results.')
assert sum(bounds[s,'both'] for s in ['xela','tac02','gsmini','9dtact'])==16
for row in read('external_bands'):
    if row['contrast']=='change':
        assert float(row['lower'])<0<float(row['upper'])
for sensor in ['xela','tac02','gsmini','9dtact']:
    p=np.load(sensor+'_scores.npz')['p']
    pred=np.load(sensor+'_offset.npy')
    original=np.load(sensor+'_both_nested.npz')
    for k in range(1,5):
        assert np.array_equal(pred[0,p==k],original[str(k)])
for delay,expected in zip([0,5,10,20,40],[[17,3,13,315,0],[15,1,16,316,15],[21,4,9,314,23],[26,1,4,317,28],[22,2,1,323,35]]):
    rows=[r for r in read('policy') if int(r['delay'])==delay]
    assert len(rows)==16 and [sum(int(r[k]) for r in rows) for k in ['early','timely','late','silent','changed']]==expected
for choice,value in [('by_auc',.59891116),('by_C',.6099453)]:
    selected=[r for r in read('selection') if int(r[choice])]
    assert len(selected)==16 and abs(np.mean([float(r['C']) for r in selected])-value)<1e-7
print('Verified offset predictions, first-alarm counts and nested model selection.')
# v5 additions: selection statistics, within-probe folds and external replications.
ss={r['quantity']:float(r['value']) for r in read('selection_stats')}
assert abs(ss['mean_diff']-.011034)<1e-5 and int(ss['positive'])==7
assert ss['group_lo']<0<ss['group_hi'] and ss['cluster_lo']<0<ss['cluster_hi']
subprocess.run([sys.executable,'within_ci.py','--check'],check=True)
exs=list(csv.DictReader(open('selection_ext.csv')))
assert len(exs)==6
assert abs(np.mean([float(r['auc_sel_C']) for r in exs])-.639485)<1e-5
assert abs(np.mean([float(r['C_sel_C']) for r in exs])-.694344)<1e-5
assert abs(np.mean([float(r['auc_sel_auc']) for r in exs])-.771987)<1e-5
assert abs(np.mean([float(r['C_sel_auc']) for r in exs])-.787517)<1e-5
exo=list(csv.DictReader(open('offset_ext_summary.csv')))
assert len(exo)==10
d={(r['split'],int(r['delay'])):r for r in exo}
assert round(float(d['pose',0]['auc']),3)==.822 and round(float(d['pose',40]['auc']),3)==.821
assert round(float(d['object',0]['auc']),3)==.767 and round(float(d['object',40]['auc']),3)==.764
assert max(abs(float(r['C'])-float(d[r['split'],0]['C'])) for r in exo)<.0022
print('Verified v6 selection statistics, within-probe folds and external replications.')
