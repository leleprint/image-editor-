# gadget key, 2 thresholds: strict (green if G-max(R,B)>t1) closed by k px (fills reflections inside), intersected with loose (>t2)
import sys,os,cv2,numpy as np
from PIL import Image
src,out=sys.argv[1],sys.argv[2]; t1,t2,k,dk=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
a=np.array(Image.open(src).convert('RGB')).astype(int); R,G,Bc=a[...,0],a[...,1],a[...,2]
gx=G-np.maximum(R,Bc); mx=a.max(-1)
if os.environ.get('RATIO'):
  rr=float(os.environ['RATIO']); gx=np.where(G>rr*np.maximum(R,Bc)+6,999,-999)
wood=(R>G+15)&(R>Bc+25)
if os.environ.get('WOOD2'): wood=(R>G+8)&(R>Bc+20)
grey=(mx>120)&((mx-a.min(-1))<45)
base=~wood&(~grey if (len(sys.argv)<8 or sys.argv[7]!="nogrey") else True)
if dk: base&=mx<dk
import os
if os.environ.get('MINV'): base&=mx>int(os.environ['MINV'])
if os.environ.get('LIM'):
  y0,y1,x0,x1=map(int,os.environ['LIM'].split(',')); L=np.zeros(base.shape,bool); L[y0:y1,x0:x1]=1; base&=L
def big(m):
  m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
  n,l,s,_=cv2.connectedComponentsWithStats(m,4); return (l==1+np.argmax(s[1:,4])).astype(np.uint8)
st=big(base&(gx<=t1))
m=cv2.morphologyEx(st,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))&(base&(gx<=t2)).astype(np.uint8)
m=big(m)
inv=(1-m).astype(np.uint8); n_,l_,s_,_=cv2.connectedComponentsWithStats(inv,4)
hmax=float(os.environ.get('HOLE','1'))*m.size
for j in range(1,n_):
  x,y,w_,h_,ar=s_[j]
  if x>0 and y>0 and x+w_<m.shape[1] and y+h_<m.shape[0] and ar<hmax: m[l_==j]=1
Image.fromarray(np.dstack([a.astype(np.uint8),m*255]),'RGBA').save(out)
v=Image.open(out); bg=Image.new('RGBA',v.size,(255,0,255,255)); bg.alpha_composite(v); bg.convert('RGB').resize((500,500)).save(out.replace('.png','.jpg'))
