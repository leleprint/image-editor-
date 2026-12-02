"""Garment on green screen + valet stand -> RGBA cut-out (garment only)."""
import sys
import cv2
import numpy as np
from PIL import Image

src, out = sys.argv[1], sys.argv[2]
trim_px = int(sys.argv[3]) if len(sys.argv) > 3 else 4
a = np.asarray(Image.open(src).convert('RGB')).astype(np.int16)
R, G, B = a[..., 0], a[..., 1], a[..., 2]
H, W = R.shape
k = max(3, int(round(W / 2000 * 61)) | 1)  # scale structuring sizes with resolution

mx = np.maximum(R, B).astype(np.float32)
green = ((G - mx > 25) & (G > 60)) | ((G > 1.35 * mx + 6) & (G > 28))  # lit and shadowed screen
Rf, Gf, Bf = R.astype(np.float32), G.astype(np.float32), B.astype(np.float32)
wood = (Rf > 1.25 * Gf) & (Gf > 1.05 * Bf) & (Rf > 45)  # orange-brown hanger / stand, lit or shadowed
fg = (~green & ~wood).astype(np.uint8)
# valet hanger: wooden neck piece at the top; the black bar + hooks sit at its height, beside it
n, lab, st, _ = cv2.connectedComponentsWithStats(wood.astype(np.uint8))
tops = [i for i in range(1, n) if st[i, cv2.CC_STAT_TOP] < H * 0.35 and st[i, cv2.CC_STAT_AREA] > (W / 100) ** 2]
if tops:
    i = max(tops, key=lambda j: st[j, cv2.CC_STAT_AREA])
    wx0, wy0, ww, wh = st[i, :4]
    y_cut = wy0 + wh  # where the wood meets the collar
    # per column: a dark run that starts above the collar line and is followed by screen (a gap)
    # before the garment is hanger, not garment - drop it; runs that continue into the garment stay
    for x in range(W):
        if wx0 <= x < wx0 + ww:
            wy = np.nonzero(wood[:y_cut + 5, x])[0]
            if len(wy):
                fg[:wy.max() + 1, x] = 0  # follow the wood's curved bottom (garment back neck starts there)
            continue
        col = fg[:, x]
        ys_ = np.nonzero(col[:y_cut + wh])[0]
        if not len(ys_):
            continue
        y = ys_[0]
        if y >= y_cut:
            continue
        e = y
        while e < H and col[e]:
            e += 1
        if e < H - 1 and not col[e:e + 6].any() and e < y_cut + wh // 2:
            fg[y:e, x] = 0
    print('hanger wood', (wx0, wy0, ww, wh), 'cut above y', y_cut, 'outside x', wx0, wx0 + ww)
# valet stand: wood is removed above; legs, wheels and table are then separate from the garment
fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

# thin parts (hanger bar, stand legs) vanish under a big opening; regrow only a short way back
core = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
n, lab, st, _ = cv2.connectedComponentsWithStats(core)
core = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
m = core
for _ in range(k // 3):
    m = cv2.dilate(m, np.ones((3, 3), np.uint8)) & fg
# fill enclosed holes (prints, shadows that keyed out), keep the outline
ff = m.copy(); cv2.floodFill(ff, None, (0, 0), 2)
m = (ff != 2).astype(np.uint8)
m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
# hanger hooks resting on the shoulders: narrow bumps above the smooth top contour
top = np.array([np.argmax(m[:, x]) if m[:, x].any() else -1 for x in range(W)])
cols = np.nonzero(top >= 0)[0]
if len(cols):
    win = max(15, int(W / 2000 * 201)) | 1
    t = top[cols].astype(np.float32)
    pad = np.pad(t, win // 2, mode='edge')
    med = np.array([np.median(pad[i:i + win]) for i in range(len(t))])
    bump = t < med - W / 2000 * 15
    if 'wx0' in globals():
        bump &= (cols < wx0 - W / 2000 * 40) | (cols >= wx0 + ww + W / 2000 * 40)  # never touch the collar
    for x, mv in zip(cols[bump], med[bump]):
        m[:int(mv), x] = 0
    print('hook columns removed', int(bump.sum()))
# leftover hanger clips: narrow vertical stubs in the hanger band vanish under a horizontal opening
if 'y_cut' in globals():
    band = slice(0, int(y_cut + wh * 0.6))
    hk = max(5, int(W / 2000 * 71))
    m[band] = cv2.morphologyEx(m[band], cv2.MORPH_OPEN, np.ones((1, hk), np.uint8))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(m)
    m = (lab2 == 1 + np.argmax(st2[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
if trim_px:
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * trim_px + 1,) * 2))
alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.2)
alpha = np.clip((alpha - 0.5) * 2 + 0.5, 0, 1)
# despill: edge pixels lose any green cast from the screen
rgb = a.astype(np.float32)
edge = cv2.dilate(m, np.ones((15, 15), np.uint8)) & ~cv2.erode(m, np.ones((15, 15), np.uint8))
lim = np.maximum(rgb[..., 0], rgb[..., 2])
rgb[..., 1] = np.where(edge > 0, np.minimum(rgb[..., 1], lim + 4), rgb[..., 1])
ys, xs = np.nonzero(alpha > 0.02)
y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
rgba = np.dstack([np.clip(rgb, 0, 255), alpha * 255])[y0:y1, x0:x1].astype(np.uint8)
Image.fromarray(rgba, 'RGBA').save(out)
print(out, rgba.shape, 'garment mean luminance', float(a[m > 0].mean()))
