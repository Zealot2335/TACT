import os,sys
from pathlib import Path
import numpy as np, torch
from sklearn.ensemble import ExtraTreesClassifier
root=Path(os.getenv('HTT_ROOT','../HTT-dataset')).resolve()
os.environ['HTT_DATA_ROOT']=str(root)
sys.path.insert(0,os.getenv('HTT_REPO',str(Path.home()/'Project/HTT')))
sys.dont_write_bytecode=True
from htt import load_model,encode
torch.set_num_threads(3)
device=os.getenv('DEVICE','cuda:2')
for s in ['gsmini','9dtact','tac02','xela']:
 vis=s in ['gsmini','9dtact']
 model,trunk,prep=load_model(ckpt_path=str(root/'htt_4sensors_best.pth'),modality=s,device=device,bg_path=str(root/'bg_data'/(s+('.png' if vis else '.npy'))))
 model.eval();trunk.eval()
 a=np.load(s+'_scores.npz');p,t,y,e=[a[k] for k in 'ptye']
 features=[]
 for j,f in enumerate(sorted((root/'slip'/s).glob('sliding_labeled/*/*.npz'))):
  raw=np.load(str(f).replace('sliding_labeled','processed').replace('.labeled',''))['tactile_img' if vis else 'tactile']
  assert np.array_equal(np.load(f)['sliding_labels_bracket'].ravel(),y[e==j])
  L=2 if vis else 20
  for b in range(0,len(raw),64):
   windows=[prep(raw[np.maximum(0,np.arange(i-L+1,i+1))]) for i in range(b,min(b+64,len(raw)))]
   features.append(encode(model,trunk,torch.cat(windows)).cpu().numpy())
  if j%25==0: print(s,j)
 x=np.vstack(features)
 print(s,x.shape)
 out=np.zeros((len(y),3))
 for k in range(1,5):
  m=p==k
  for seed in [17,29,43]:
   clf=ExtraTreesClassifier(n_estimators=32,min_samples_leaf=5,n_jobs=4,random_state=seed)
   clf.fit(x[~m],y[~m])
   out[m]+=clf.predict_proba(x[m])/3
 np.save(s+'_frozen.npy',out.astype('f'))
 print(s,'done')
