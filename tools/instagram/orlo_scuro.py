"""Hem of a DARK garment on the valet stand: under the hem the wooden bar (orange-brown) and the grey table show.
Per column, going down from just above the hem, the garment ends at the first run of wood/table pixels;
the hem line is then median-smoothed (keeps the hem waves, drops spikes). Usage: orlo_scuro.py in.png out.png
(run before rifinisci_capo.py; check that no print sits in the bottom 8% of the garment)."""
import sys, numpy as np, cv2
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter1d
a = np.array(Image.open(sys.argv[1]).convert('RGBA')); m = a[...,3] > 127; H, W = m.shape
r = cv2.medianBlur(a[...,:3], 3).astype(int); R, G, B = r[...,0], r[...,1], r[...,2]; mx = r.max(-1); mn = r.min(-1)
wood = (R > G+12) & (G < 0.8*R)
table = (mx > 55) & (mx-mn < 40) & (B >= R-5)
stop = wood | table | ~m
fabric = (mx < 70) & ~wood & m
rows = np.nonzero(m.any(1))[0]; y0, y1 = rows[0], rows[-1]; ys = int(y1 - float(sys.argv[3] if len(sys.argv) > 3 else 0.12)*(y1-y0))
xs = np.nonzero(m[ys])[0]; bot = np.zeros(len(xs))
for i, x in enumerate(xs):
  col = stop[ys:, x]; k = len(col)
  dk = fabric[ys:, x]
  for j in range(len(col)-4):
    if col[j:j+4].all():
      e = j+4
      while e < len(col) and col[e]: e += 1
      if dk[e:e+120].sum() >= 45: continue   # print on the shirt: fabric continues below it
      k = j; break
  bot[i] = ys + k
b = gaussian_filter1d(median_filter(bot, 41, mode='nearest'), 2, mode='nearest')
for x, v in zip(xs, b): m[int(round(v)):, x] = False
m[ys:, :xs[0]] = False; m[ys:, xs[-1]+1:] = False
# stand legs = narrow stubs hanging below the hem: horizontal opening in the bottom band
yl = int(y1 - 0.07*(y1-y0)); mo = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1,101), np.uint8)) > 0
m[yl:] = mo[yl:]
n, l, s, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 4); m = l == 1+np.argmax(s[1:,4])
a[...,3] = m*255; Image.fromarray(a).save(sys.argv[2])
