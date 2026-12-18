# open the neck on a front view: remove the inside back (and label, back band) seen through the collar
import sys,numpy as np,cv2
from PIL import Image
from scipy.ndimage import binary_fill_holes
src,out=sys.argv[1],sys.argv[2]; dk=float(sys.argv[3]) if len(sys.argv)>3 else 10
a=np.array(Image.open(src).convert('RGBA')); al=a[...,3]; H,W=al.shape
ys,xs=np.nonzero(al>127); y0=ys.min(); cx=(xs.min()+xs.max())//2; Wg=xs.max()-xs.min()
L=cv2.GaussianBlur(a[...,:3].astype(np.float32).mean(-1),(0,0),2.5)
# inside back: darker than the rib around it. Seed = darkest smoothed spot in the neck window
x0,x1=cx-Wg//6,cx+Wg//6; yb=y0+Wg//7
win=L[y0:yb,x0:x1].copy(); win[al[y0:yb,x0:x1]<128]=999
rib=np.percentile(L[y0:y0+Wg//5,cx-Wg//4:cx+Wg//4][al[y0:y0+Wg//5,cx-Wg//4:cx+Wg//4]>127],70)
reg=(L<rib-dk)&(al>127); reg[:y0]=0; reg[yb+Wg//20:]=0; reg[:,:x0-Wg//20]=0; reg[:,x1+Wg//20:]=0
reg=cv2.morphologyEx(reg.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
n,lab,st,cen=cv2.connectedComponentsWithStats(reg)
k=1+np.argmax(st[1:,4]); r=lab==k
cols=np.nonzero(r.any(0))[0]; bot=np.array([np.nonzero(r[:,x])[0].max() for x in cols],float)
from scipy.ndimage import maximum_filter1d
bot=maximum_filter1d(bot,41)
c=np.polyfit(cols,bot,4)
xx=cols
yy=np.minimum(np.polyval(c,xx),bot+2)+2
m=al.copy()
for x,y in zip(xx,yy):
  m[:int(y),x]=0
# keep largest component
n2,l2,s2,_=cv2.connectedComponentsWithStats((m>0).astype(np.uint8)); kk=1+np.argmax(s2[1:,4]); m[l2!=kk]=0
a[...,3]=m; Image.fromarray(a).save(out); print(src,'rib',round(rib),'region',st[k],'cols',cols.min(),cols.max())
