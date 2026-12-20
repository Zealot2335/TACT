from pathlib import Path
import numpy as np, os
from concurrent.futures import ThreadPoolExecutor
root=Path(os.getenv('HTT_ROOT','../HTT-dataset'))/'slip'
def one(f):
 y=np.load(f)['sliding_labels_bracket'].ravel()
 a=np.load(str(f).replace('sliding_labeled','processed').replace('.labeled',''))
 if 'tactile' in a:
  x=a['tactile'].astype('f')-a['ref_tactile']
 else:
  im=a['tactile_img'][:,::4,::4].astype('f')-a['ref_frame'][::4,::4].astype('f')
  x=im.reshape(len(y),4,14,4,14,3).mean((2,4)).reshape(len(y),-1)
  x=np.c_[x,abs(im).mean((1,2)),im.std((1,2))]
 assert len(y)==len(x) and np.isfinite(x).all()
 return np.c_[np.full(len(y),int(f.parent.name[1])),np.arange(len(y)),y,x].astype('f')
for s in ['xela','tac02','gsmini','9dtact']:
 fs=sorted((root/s).glob('sliding_labeled/*/*.npz'))
 with ThreadPoolExecutor(4) as pool: data=list(pool.map(one,fs))
 np.savez(s+'.npz',*data)
 print(s,len(data),np.unique(np.vstack(data)[:,2],return_counts=True),flush=True)
