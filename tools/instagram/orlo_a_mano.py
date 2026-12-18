import sys,json,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
a=np.array(Image.open(sys.argv[1]).convert('RGBA')); H,W=a.shape[:2]
P=json.loads(sys.argv[3]); x0,x1=P[0][0],P[-1][0]
xs=np.arange(W); yb=gaussian_filter1d(np.interp(xs,[p[0] for p in P],[p[1] for p in P]),4)
for x in range(x0,x1+1):
  y=yb[x]; k=int(np.floor(y)); f=y-k
  a[k+1,x,3]=int(a[k+1,x,3]*f); a[k+2:,x,3]=0
Image.fromarray(a).save(sys.argv[2])
