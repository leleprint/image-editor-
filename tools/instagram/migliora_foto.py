#!/usr/bin/env python3
"""Gentle photo correction for Instagram cut-outs (only the product pixels change; alpha untouched).

  migliora_foto.py in.png out.png [--forza 1.0]

- tames reflections / over-exposed areas: large-scale bright patches above the product's own
  upper luminance are pulled down (local, so fabric texture stays)
- slight highlight roll-off where pixels are clipped
- mild local contrast (CLAHE blended 30%) and +6% colour
Everything is "a few degrees": the product must still look like the photo.
Works on RGB too (detail slides without alpha: the whole image is the product).
"""
import sys, argparse
import numpy as np, cv2
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('inp'); ap.add_argument('out'); ap.add_argument('--forza', type=float, default=1.0)
A = ap.parse_args(); f = A.forza

im = Image.open(A.inp)
has_a = im.mode in ('RGBA', 'LA')
a = np.array(im.convert('RGBA'))
rgb = a[..., :3]; al = a[..., 3] if has_a else np.full(rgb.shape[:2], 255, np.uint8)
m = al > 127
lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
L = lab[..., 0] * (100 / 255.0)
Lm = L[m]
p50, p75, p95, p99 = np.percentile(Lm, [50, 75, 95, 99])
# 1) reflections / over-exposed patches = smooth LIGHTING on the plain fabric, not the prints.
#    Illumination is measured only on fabric pixels (colour close to the product's dominant colour,
#    no sharp print), then the same smooth correction is applied to everything (prints included).
A_, B_ = lab[..., 1], lab[..., 2]
a50, b50 = np.median(A_[m]), np.median(B_[m])
fab = m & (np.abs(A_ - a50) < 8) & (np.abs(B_ - b50) < 8)
fab &= (L < p50 + 30) if p50 < 35 else (L > p50 - 25)
sig = max(4, min(L.shape) / 60)
F = fab.astype(np.float32)
I = cv2.GaussianBlur(L * F, (0, 0), sig) / np.maximum(cv2.GaussianBlur(F, (0, 0), sig), 1e-3)
I = np.where(cv2.GaussianBlur(F, (0, 0), sig) > 0.05, I, np.median(L[fab]) if fab.any() else p50)
dark = p50 < 35
T = np.percentile(I[fab], 60) + (4 if dark else 2)
k = (0.7 if dark else 0.5) * f
L2 = L - k * np.maximum(0, I - T)
# 2) highlight roll-off for clipped pixels (soft knee)
clipped = (Lm > 97).mean()
knee = 88 if clipped > 0.01 else 94
over = np.maximum(0, L2 - knee)
L2 = np.where(L2 > knee, knee + (100 - knee) * (1 - np.exp(-over / (100 - knee) * 1.3)) / (1 - np.exp(-1.3 * (100 - knee) / (100 - knee))) * 0.97, L2)
# 3) dark products: lift deep shadows a touch so the fabric reads
if dark:
    L2 = np.where(L2 < 30, L2 + (30 - L2) * 0.08 * f * (L2 / 30), L2)
# 4) mild local contrast
L8 = np.clip(L2 * 2.55, 0, 255).astype(np.uint8)
cl = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(L8).astype(np.float32) / 2.55
L3 = L2 * (1 - 0.3 * f) + cl * 0.3 * f
# 5) deep blacks (dark products): black point to ~0 and a gentle shadow curve, texture kept
if dark:
    bp = np.percentile(L3[m], 1)
    L3 = np.clip((L3 - bp) * 100 / (100 - bp), 0, 100)
    L3 = np.where(L3 < 45, L3 * (0.82 + 0.18 * L3 / 45), L3)
lab[..., 0] = np.clip(L3 * 2.55, 0, 255)
# 6) colour: vibrance (saturated print colours +~18%, near-neutral fabric barely touched);
#    near-black fabric of a black product loses its colour cast so black reads as black
ca, cb = lab[..., 1] - 128, lab[..., 2] - 128
C = np.sqrt(ca ** 2 + cb ** 2)
g = 1 + 0.04 * f + 0.16 * f * C / (C + 15)
if dark and np.median(C[m]) < 8:
    g = np.where((L3 < 22) & (C < 10), g * (1 - 0.3 * f), g)
lab[..., 1] = 128 + ca * g
lab[..., 2] = 128 + cb * g
out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
res = np.where(m[..., None], out, rgb) if has_a else out
a[..., :3] = res
Image.fromarray(a if has_a else a[..., :3]).save(A.out)
print(f'{A.inp}: p50 {p50:.0f} p95 {p95:.0f} clipped {clipped*100:.1f}% dark={dark} T={T:.0f}')
