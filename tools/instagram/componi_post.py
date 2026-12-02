"""LeLePrint Instagram post: cut-out (RGBA) centred on the house background, 1080x1080.

Dark product -> white background (black letters), light product -> black background (white letters);
the red P is the same on both. The product is only scaled and moved, never retouched.
"""
import argparse

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("cutout")
ap.add_argument("out")
ap.add_argument("--sfondo-nero", required=True, help="black background template (1080x1080)")
ap.add_argument("--sfondo-bianco", required=True, help="white background template (1080x1080)")
ap.add_argument("--margine", type=int, default=40, help="free space around the product, px")
ap.add_argument("--sfondo", choices=("auto", "nero", "bianco"), default="auto")
ap.add_argument("--tipo", choices=("capo", "gadget"), default="capo",
                help="capo: centre on the garment body (torso axis), not on sleeves; gadget: bounding box")
a = ap.parse_args()

obj = Image.open(a.cutout).convert("RGBA")
arr = np.asarray(obj).astype(np.float32)
w8 = arr[..., 3] / 255
lum = float((arr[..., :3].mean(-1) * w8).sum() / max(1.0, w8.sum()))
choice = a.sfondo if a.sfondo != "auto" else ("bianco" if lum < 110 else "nero")
bg = Image.open(a.sfondo_bianco if choice == "bianco" else a.sfondo_nero).convert("RGBA").resize((1080, 1080))
cx = obj.width / 2
if a.tipo == "capo":
    # the body below the sleeves (60-95% of the height) gives the garment's real vertical axis;
    # sleeves spread unevenly when a shirt hangs, so the bounding box is off-centre
    on = arr[..., 3] > 128
    mids = [(xs.min() + xs.max()) / 2 for y in range(int(obj.height * 0.6), int(obj.height * 0.95))
            if len(xs := np.nonzero(on[y])[0])]
    if mids:
        cx = float(np.median(mids))
half_w = max(cx, obj.width - cx)  # widest side from the axis decides the scale
box = 1080 - 2 * a.margine
s = min(box / (2 * half_w), box / obj.height)
obj = obj.resize((round(obj.width * s), round(obj.height * s)), Image.LANCZOS)
bg.alpha_composite(obj, (round(540 - cx * s), (1080 - obj.height) // 2))
bg.convert("RGB").save(a.out, quality=95)
print(f"{a.out}: product luminance {lum:.0f} -> sfondo {choice}, scale {s:.3f}, axis shift {cx - arr.shape[1] / 2:+.0f}px")
