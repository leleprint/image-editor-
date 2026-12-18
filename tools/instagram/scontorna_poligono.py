# body = hand polygon intersected with not-green/not-wood; extras (cords/straps) = dark thin pixels in a wider polygon, connected to the body
import sys,os,cv2,numpy as np,json
from PIL import Image
src,out=sys.argv[1],sys.argv[2]; body=np.array(json.loads(sys.argv[3]),np.int32); wide=np.array(json.loads(sys.argv[4]),np.int32) if len(sys.argv)>4 and sys.argv[4]!='-' else None
a=np.array(Image.open(src).convert('RGB')).astype(int); R,G,Bc=a[...,0],a[...,1],a[...,2]; mx=a.max(-1)
green=G>1.3*np.maximum(R,Bc)+6; wood=(R>G+8)&(R>Bc+20)
h,w=mx.shape
P=np.zeros((h,w),np.uint8); cv2.fillPoly(P,[body],1)
ok=(~green&~wood).astype(np.uint8)
m=P&cv2.morphologyEx(ok,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
if wide is not None:
  Wp=np.zeros((h,w),np.uint8); cv2.fillPoly(Wp,[wide],1)
  ex=(Wp&(1-P)&(mx<int(os.environ.get('DK','75'))).astype(np.uint8)&ok)
  ex=cv2.morphologyEx(ex,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
  mm=m|ex; n,l,s,_=cv2.connectedComponentsWithStats(mm,8); keep=l==l[tuple(np.argwhere(m)[len(np.argwhere(m))//2])]
  m=keep.astype(np.uint8)
n,l,s,_=cv2.connectedComponentsWithStats(m,4); m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
inv=1-m; n,l,s,_=cv2.connectedComponentsWithStats(inv,4)
for j in range(1,n):
  x,y,ww,hh,ar=s[j]
  if x>0 and y>0 and x+ww<w and y+hh<h and ar<0.003*m.size: m[l==j]=1
Image.fromarray(np.dstack([a.astype(np.uint8),m*255]),'RGBA').save(out)
v=Image.open(out); v=v.crop(v.getbbox()); bg=Image.new('RGBA',v.size,(255,0,255,255)); bg.alpha_composite(v); bg=bg.convert('RGB'); bg.thumbnail((800,800)); bg.save(out.replace('.png','.jpg'))
