"""Shoulder line of a garment on the valet stand (run on the straightened cut-out BEFORE rifinisci_capo.py --senza-pomelli).
Hanger hooks/knobs sit on the shoulders. Light garments: hooks are dark -> removed by colour. Dark garments: hooks are
as black as the fabric -> found by shape (they stick up above the smooth shoulder arc).
In the hook columns the outline is BRIDGED: smooth arc shape, offset to join the real outline on both sides (no steps,
no bites, real shoulders and collar kept everywhere else). Only the thin sliver between the bridge and the fabric
(hidden behind the hook) is filled; on dark garments the hook pixels below the line are simply kept (same black).
Usage: spalle_capo.py in.png out.png
"""
import sys, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter1d

def arc(t, a, b, sig, tol=3, it=150):
  tr = t[a:b+1]; s = gaussian_filter1d(tr, sig, mode='nearest')
  for _ in range(it): s = gaussian_filter1d(np.maximum(tr, s-tol), sig, mode='nearest')
  return s

def runs(mask):
  x = np.nonzero(mask)[0]
  if not len(x): return []
  sp = np.split(x, np.nonzero(np.diff(x) > 1)[0]+1); return [(r[0], r[-1]) for r in sp]

EXT = 45
PEAK = 12
def run(src, dst):
  a = np.array(Image.open(src).convert('RGBA')); m = (a[...,3] > 127).astype(np.uint8); H, W = m.shape
  rgb = a[...,:3].copy(); V = rgb.max(-1).astype(int)
  inner = cv2.erode(m, np.ones((25,25), np.uint8)) > 0; Lg = np.median(V[inner])
  rows = np.nonzero(m.any(1))[0]; y0, y1 = rows[0], rows[-1]; Hg = y1-y0
  cols = np.nonzero(m.any(0))[0]; x0, x1 = cols[0], cols[-1]
  top = np.zeros_like(m); top[:int(y0+0.22*Hg)] = 1
  ri = rgb.astype(int); wood = (ri[...,1] < 0.65*ri[...,0]) & (ri[...,0] > 80) & (top > 0)   # hanger wood in the neck
  wd = (wood & (m > 0)).astype(np.uint8); edge0 = m - cv2.erode(m, np.ones((7,7), np.uint8))
  k, l, st, _ = cv2.connectedComponentsWithStats(wd, 8)
  for i in range(1, k):
    if edge0[l==i].any(): m[l==i] = 0          # only wood touching the outline (prints are inside)
  m = np.where(top > 0, cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7,7), np.uint8)), m).astype(np.uint8)  # thin rims/lines
  n, l, s_, _ = cv2.connectedComponentsWithStats(m, 4); m = (l == 1+np.argmax(s_[1:,4])).astype(np.uint8)
  hookcols = np.zeros(W, bool)
  if Lg > 150:   # light garment: dark hooks touching the outline
    dark = ((V < Lg-90) & (m > 0) & (top > 0)).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))
    edge = m - cv2.erode(m, np.ones((7,7), np.uint8))
    k, l, s, _ = cv2.connectedComponentsWithStats(dark, 8)
    for i in range(1, k):
      if s[i,4] > 30 and edge[l==i].any():
        m[l==i] = 0; hookcols[np.nonzero((l==i).any(0))[0]] = True
    n, l, s, _ = cv2.connectedComponentsWithStats(m, 4); m = (l == 1+np.argmax(s[1:,4])).astype(np.uint8)
  t = np.where(m.any(0), m.argmax(0), H).astype(float)
  span = np.nonzero(t < y0+0.13*Hg)[0]; sa, sb = span[0], span[-1]
  s = np.full(W, np.nan); s[sa:sb+1] = arc(t, sa, sb, 0.06*(x1-x0))
  if Lg <= 150:  # dark garment: hooks = columns standing well above the arc
    hookcols[sa:sb+1] = t[sa:sb+1] < s[sa:sb+1]-10
  hookcols = cv2.dilate(hookcols.astype(np.uint8)[None], np.ones((1,25), np.uint8))[0] > 0
  hookcols[:sa] = False; hookcols[sb+1:] = False
  Bline = t.copy(); fill = np.zeros_like(m)
  for h0, h1 in runs(hookcols):
    h0e, h1e = max(sa, h0-EXT), min(sb, h1+EXT)
    xs = np.arange(h0e, h1e+1)
    dl = t[h0e]-s[h0e] if h0e > sa else None; dr = t[h1e]-s[h1e] if h1e < sb else None
    if dl is None: dl = dr
    if dr is None: dr = dl
    off = dl + (dr-dl)*(xs-h0e)/max(1, h1e-h0e)
    Bline[xs] = s[xs]+off
  Bline[sa:sb+1] = np.where(hookcols[sa:sb+1], gaussian_filter1d(Bline[sa:sb+1], 4, mode='nearest'), Bline[sa:sb+1])
  print(' hook runs', runs(hookcols))
  orig = a[...,3] > 127
  for x in np.nonzero(hookcols)[0]:
    b = int(round(Bline[x])); f = int(t[x])
    m[:b, x] = 0
    if Lg > 150 and f > b:            # sliver hidden behind the hook: only where the hook was, at most 25 px
      ys = np.arange(max(b, f-25), f); ys = ys[orig[ys, x]]
      fill[ys, x] = 1; m[ys, x] = 1
  # final: no spikes / pinched peaks above the smooth shoulder arc
  from scipy.ndimage import median_filter
  tf = np.where(m.any(0), m.argmax(0), H).astype(float)
  tf[sa:sb+1] = np.maximum(tf[sa:sb+1], median_filter(tf[sa:sb+1], 15, mode='nearest'))
  s2 = arc(tf, sa, sb, 0.06*(x1-x0))
  tl = gaussian_filter1d(np.maximum(tf[sa:sb+1], s2-PEAK), 3, mode='nearest')
  for i, x in enumerate(range(sa, sb+1)):
    m[:int(round(tl[i])), x] = 0
  fill &= m
  if fill.any():
    fab = (m > 0) & (fill == 0)
    src = rgb.copy(); src[~fab] = np.median(rgb[fab][:200000], axis=0).astype(np.uint8)
    rgb = cv2.inpaint(src, cv2.dilate(fill, np.ones((3,3), np.uint8))*255, 7, cv2.INPAINT_TELEA)
    print(' filled sliver px', int(fill.sum()))
  out = np.dstack([rgb, m*255]).astype(np.uint8)
  Image.fromarray(out).save(dst)

if __name__ == '__main__': run(sys.argv[1], sys.argv[2])
