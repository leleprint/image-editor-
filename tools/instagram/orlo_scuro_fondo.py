import sys,os,numpy as np
from PIL import Image
from scipy.ndimage import median_filter,gaussian_filter1d,grey_opening
a=np.array(Image.open(sys.argv[1]).convert('RGBA')).astype(int)
al=a[...,3]; m=al>127; H,W=m.shape
R,G,B=a[...,0],a[...,1],a[...,2]
mx=a[...,:3].max(2); mn=a[...,:3].min(2)
bad=((mx>34)&(mx-mn<35)) | ((R>B+6)&(R>=G)&(mx<110))
ys=np.nonzero(m.any(1))[0]; y0,y1=ys[0],ys[-1]; band=int(y1-0.12*(y1-y0))
L=int(os.environ.get('STUB','0'))
bot=np.full(W,-1)
for x in range(W):
  c=np.nonzero(m[band:,x])[0]
  if len(c)==0: continue
  b=band+c[-1]; k=b
  while k>band and bad[k,x]: k-=1
  if b-k>40: k=b
  bot[x]=k
xs=np.nonzero(bot>=0)[0]
bs=bot[xs].astype(float); bs=np.minimum(bs,median_filter(bs,15))
if L: bs=np.minimum(bs,grey_opening(bs,size=L,mode='nearest'))
bs=gaussian_filter1d(bs,1.5)
cnt=0
for x,b in zip(xs,bs):
  cut=int(np.floor(b))+1; cnt+=(al[cut:,x]>0).sum(); al[cut:,x]=0
a[...,3]=al; Image.fromarray(a.astype(np.uint8)).save(sys.argv[2]); print(sys.argv[1],'removed',cnt)
