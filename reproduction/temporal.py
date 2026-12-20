import numpy as np, torch, os
from torch import nn
torch.set_num_threads(3)
dev=os.getenv('DEVICE','cuda:2')
class Block(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.net=nn.Sequential(nn.ConstantPad1d((2*d,0),0),nn.Conv1d(48,48,3,dilation=d),nn.ReLU(),nn.Dropout(.1))
 def forward(self,x):return x+self.net(x)
for s in ['xela','tac02','gsmini','9dtact']:
 a=np.load(s+'.npz')
 data=[torch.tensor(a[k],device=dev) for k in a.files]
 z=nn.utils.rnn.pad_sequence(data,batch_first=True,padding_value=-100)
 p=z[:,0,0]; y=z[:,:,2].long(); x=z[:,:,3:]
 out=torch.zeros((*y.shape,3),device=dev)
 for k in range(1,5):
  tr=torch.where(p!=k)[0]
  u=x[(p!=k)[:,None]&(y>=0)]
  h=((x-u.mean(0))/u.std(0).clamp_min(1e-6)).clamp(-8,8).transpose(1,2)
  for seed in [17,29,43]:
   torch.manual_seed(seed)
   net=nn.Sequential(nn.Conv1d(x.shape[2],48,1),nn.ReLU(),*[Block(d) for d in [1,2,4,8]],nn.Conv1d(48,3,1)).to(dev)
   opt=torch.optim.AdamW(net.parameters(),lr=.002)
   for epoch in range(25):
    for b in tr[torch.randperm(len(tr))].split(16):
     opt.zero_grad()
     loss=nn.functional.cross_entropy(net(h[b]),y[b])
     loss.backward();opt.step()
   with torch.no_grad():out[p==k]+=net.eval()(h[p==k]).transpose(1,2).softmax(2)/3
 np.save(s+'_tcn.npy',out[y>=0].cpu().numpy())
 print(s,'done')
