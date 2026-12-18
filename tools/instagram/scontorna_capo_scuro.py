# key for DARK garments: garment = dark & not green; prints (also those at the edge) via closing; stand below the hem dropped
import sys,cv2,numpy as np
from PIL import Image
src,out=sys.argv[1],sys.argv[2]
a=np.array(Image.open(src).convert('RGB')).astype(int); R,G,Bc=a[...,0],a[...,1],a[...,2]
green=(G>R+12)&(G>Bc+6)
dark=((a.max(-1)<85)&~green&~(R>G+15)).astype(np.uint8)
dark=cv2.morphologyEx(dark,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
k,l,s,_=cv2.connectedComponentsWithStats(dark,4); i=1+np.argmax(s[1:,4]); d=(l==i).astype(np.uint8)
cand=(~green&(d==0)).astype(np.uint8)
k,l,s_,_=cv2.connectedComponentsWithStats(cand,8)
dd=cv2.dilate(d,np.ones((3,3),np.uint8))
for j in range(1,k):
  if s_[j,4]>25000: continue
  x,y,w_,h_=s_[j,:4]; sub=(l[y:y+h_,x:x+w_]==j).astype(np.uint8)
  ring=(cv2.dilate(np.pad(sub,3),np.ones((5,5),np.uint8))-np.pad(sub,3))>0
  inn=np.pad(dd[y:y+h_,x:x+w_],3)[ring].mean()
  if inn>0.4: d[l==j]=1
m=cv2.morphologyEx(d,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(61,61)))
m&=(~green).astype(np.uint8)
ff=m.copy(); h,w=m.shape; mk=np.zeros((h+2,w+2),np.uint8); cv2.floodFill(ff,mk,(0,0),1); m|=(1-ff)
rows=d.sum(1); ys=np.nonzero(rows)[0]; mid=np.median(rows[ys[0]+int(0.4*len(ys)):ys[0]+int(0.7*len(ys))])
below=np.nonzero(rows>0.6*mid)[0]; yb=below[-1]
m[yb+1:]=0
band=np.zeros_like(m); y0=yb-int(0.12*len(ys)); band[y0:]=1
op=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)))
m=np.where(band>0,op,m).astype(np.uint8)
k,l,s,_=cv2.connectedComponentsWithStats(m,4); i=1+np.argmax(s[1:,4]); m=(l==i).astype(np.uint8)
Image.fromarray(np.dstack([a.astype(np.uint8),m*255]),'RGBA').save(out)
