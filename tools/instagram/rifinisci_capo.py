"""Garment cut-out finishing (after scontorna_capo.py + straightening), for photos WITHOUT the client's contour.
- hanger knobs above the shoulders are found by shape (columns that jump out of the top profile) and removed
  pixel by pixel by colour (navy B-R ~20, knob ~0): ONLY real fabric is kept, nothing is reconstructed;
  the edge there is opened + smoothed (only removes), so it stays clean without inventing fabric;
- green-screen / stand residue touching the edge below the shoulders is removed (yellow prints kept);
- the whole outline is smoothed (continuous, no steps or bites); long side seams are smoothed harder.
Usage: rifinisci_capo.py in.png out.png
"""
import sys
import numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d
def knobs_of(a,m):
  """Hanger knobs / hooks = narrow columns sticking up out of the shoulder line (found by SHAPE):
  1-D grey closing of the top profile fills those narrow 'valleys'; everything above the closed profile goes."""
  from scipy.ndimage import grey_closing
  H,W=m.shape; rows=m.sum(1); top=np.nonzero(rows)[0][0]
  sh=top+np.argmax(rows[top:]>0.6*rows.max())
  t=np.where(m.any(0),m.argmax(0),H).astype(int)
  wk=int(0.35*W)|1
  tc=grey_closing(t,size=wk)
  K=np.zeros_like(m)
  for x in np.nonzero(tc-t>12)[0]:
    K[:tc[x]+6,x]=1
  K&=m
  # knob colour differs from the garment (e.g. navy B-R ~20 vs black knob ~0): also drop knob-coloured pixels just below
  rgb=a[...,:3].astype(int); br=cv2.medianBlur(np.clip(rgb[...,2]-rgb[...,0]+128,0,255).astype(np.uint8),5).astype(int)-128
  inner=cv2.erode(m,np.ones((25,25),np.uint8))>0
  gbr=np.median(br[inner]); dark=rgb.max(-1)<75
  if K.any() and gbr>10:
    zone=cv2.dilate(K,np.ones((40,40),np.uint8))>0
    K|=(zone&m.astype(bool)&(br<11)&dark).astype(np.uint8)
  if K.any(): print(' knobs/hooks removed, cols',np.nonzero(K.any(0))[0][[0,-1]])
  K=cv2.morphologyEx(K.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
  return cv2.dilate(K,np.ones((5,5),np.uint8)),sh
def hermite(p0,p1,t0,t1,n):
  s=np.linspace(0,1,n)[:,None]
  return (2*s**3-3*s**2+1)*p0+(s**3-2*s**2+s)*t0+(-2*s**3+3*s**2)*p1+(s**3-s**2)*t1
def run(src,dst):
  a=np.array(Image.open(src).convert('RGBA')); orig=(a[...,3]>128).astype(np.uint8)
  m=orig.copy(); H,W=m.shape
  K,sh=knobs_of(a,m)
  if NOKNOBS: K[:]=0
  hsv=cv2.cvtColor(np.ascontiguousarray(a[...,:3]),cv2.COLOR_RGB2HSV); Hh,S,V=hsv[...,0],hsv[...,1],hsv[...,2]
  rgbi=a[...,:3].astype(int); R_,G_,B_=rgbi[...,0],rgbi[...,1],rgbi[...,2]
  inner=cv2.erode(m,np.ones((25,25),np.uint8))>0
  Lg=np.median(V[inner])
  ys_=np.nonzero(m.any(1))[0]; y0_,y1_=ys_[0],ys_[-1]
  # residue of the set: green screen spill, wooden stand; on light garments also the dark stand/shadow under the hem
  wood=((R_>1.45*G_)&(G_>1.05*B_)&(R_>45)&(np.abs(Hh.astype(int)-np.median(Hh[inner]))>8))
  off=((G_>R_+10)&(G_>B_+4))|(wood if WOOD else False)
  if Lg>150: 
    band=np.zeros_like(m); band[int(y1_-0.15*(y1_-y0_)):]=1
    off|=(V<Lg-70)&(band>0)
  off&=(m>0); off[:sh]=0
  if Lg>150:  # light garment: dark stand parts / hooks along ANY edge (prints never reach the outline)
    off|=((V<Lg-90)&(m>0))
  off=cv2.morphologyEx(off.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
  edge=m-cv2.erode(m,np.ones((9,9),np.uint8))
  k,l,s,_=cv2.connectedComponentsWithStats(off,8)
  for i in range(1,k):
    if 40<s[i,4]<0.06*m.sum() and edge[l==i].any(): m[l==i]=0
  m[K>0]=0
  k,l,s,_=cv2.connectedComponentsWithStats(m,4); m=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
  # fill small bites along the edge
  m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21)))
  m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
  c=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)[:,0,:].astype(float)
  N=len(c); onk=K[c[:,1].astype(int),c[:,0].astype(int)]>0
  # bridge each knob run with a smooth curve
  if False:
    sh_=np.argmin(onk); c=np.roll(c,-sh_,0); onk=np.roll(onk,-sh_)
    out=[]; i=0
    while i<N:
      if not onk[i]: out.append(c[i]); i+=1; continue
      j=i
      while j<N and onk[j]: j+=1
      p0,p1=c[i-1],c[j%N]; d=np.linalg.norm(p1-p0)
      t0=c[i-1]-c[i-16]; t1=c[(j+15)%N]-c[j%N]
      t0=t0/np.linalg.norm(t0)*d*.8; t1=t1/np.linalg.norm(t1)*d*.8
      out.extend(hermite(p0,p1,t0,t1,max(int(d),5))[1:-1]); i=j
    c=np.array(out)
  # resample evenly and smooth the whole outline
  seg=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.vstack([c,c[:1]]),axis=0),axis=1))]
  u=np.arange(0,seg[-1],1.0); cc=np.vstack([c,c[:1]])
  c=np.c_[np.interp(u,seg,cc[:,0]),np.interp(u,seg,cc[:,1])]
  c4=gaussian_filter1d(c,4,axis=0,mode='wrap'); c16=gaussian_filter1d(c,16,axis=0,mode='wrap')
  tg=np.gradient(gaussian_filter1d(c,8,axis=0,mode='wrap'),axis=0); tg/=np.linalg.norm(tg,axis=1,keepdims=True)+1e-9
  y0,y1=c[:,1].min(),c[:,1].max()
  wgt=((np.abs(tg[:,1])>0.9)&(c[:,1]>y0+0.4*(y1-y0))&(c[:,1]<y1-40)).astype(float)
  wgt=gaussian_filter1d(wgt,10,mode='wrap')
  c=c4*(1-wgt[:,None])+c16*wgt[:,None]
  S4=4; big=np.zeros((H*S4,W*S4),np.uint8)
  cv2.fillPoly(big,[np.round(c*S4+S4/2).astype(np.int32)],255,cv2.LINE_AA)
  al=cv2.resize(big,(W,H),interpolation=cv2.INTER_AREA)
  kz=cv2.dilate(K,np.ones((41,41),np.uint8))>0
  fz=((orig>0)&(K==0)).astype(np.uint8)
  fz=cv2.morphologyEx(fz,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
  fz=(cv2.GaussianBlur(fz.astype(np.float32),(0,0),5)>0.5).astype(np.uint8)
  fa=cv2.GaussianBlur(fz.astype(np.float32)*255,(0,0),1.0).astype(np.uint8)
  wz=cv2.GaussianBlur(kz.astype(np.float32),(0,0),6)        # feathered blend into the rest of the outline
  al=(al*(1-wz)+np.minimum(al,fa)*wz).astype(np.uint8)
  bad=(((orig==0)|(K>0))&(al>0)&(cv2.dilate((al>0).astype(np.uint8),np.ones((41,41),np.uint8))>0)).astype(np.uint8)
  src=np.ascontiguousarray(a[...,:3]).copy()
  fab=(orig>0)&(K==0)
  src[~fab]=np.median(src[fab][:200000],axis=0).astype(np.uint8)   # no grey leak from background/knob
  hole=cv2.dilate(bad,np.ones((5,5),np.uint8))
  rgb=cv2.inpaint(src,hole*255,15,cv2.INPAINT_TELEA).astype(np.float32)
  # give the filled area real fabric grain: high-frequency texture copied from fabric just below
  f=src.astype(np.float32); hf=f-cv2.GaussianBlur(f,(0,0),3)
  ys,xs=np.nonzero(hole)
  if len(ys):
    dy=int(ys.max()-ys.min())+40
    tex=np.zeros_like(hf); ok=np.zeros(hole.shape,bool)
    yy=np.clip(ys+dy,0,H-1); good=fab[yy,xs]
    tex[ys[good],xs[good]]=hf[yy[good],xs[good]]; ok[ys[good],xs[good]]=True
    w=cv2.GaussianBlur(hole.astype(np.float32),(0,0),3)[...,None]
    rgb=rgb+tex*w
  rgb=np.clip(rgb,0,255).astype(np.uint8)
  im=Image.fromarray(np.dstack([rgb,al])); im=im.crop(im.getbbox()); im.save(dst)

WOOD=True; NOKNOBS=False
if __name__=='__main__':
  # --senza-legno: wood already removed upstream (dark-garment key); printed motifs on the edge may look like wood
  if '--senza-legno' in sys.argv: WOOD=False; sys.argv.remove('--senza-legno')
  # --senza-pomelli: hooks already handled by spalle_capo.py
  if '--senza-pomelli' in sys.argv: NOKNOBS=True; sys.argv.remove('--senza-pomelli')
  run(sys.argv[1],sys.argv[2])
