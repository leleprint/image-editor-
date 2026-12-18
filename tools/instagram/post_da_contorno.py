"""Photo with Filippo's own contour (transparent line, shown white in chat) -> finished Instagram post.

Steps (the edit Filippo approved, 18/12/2026):
 1. keep only what is inside the contour (component containing the centre, or --punto x,y);
    small gaps in the line are closed automatically
 2. remove leftover stand/table/green screen inside the contour: green or wood-coloured blobs that touch the
    contour edge (wood check is skipped for orange/red/brown products, whose own fabric looks like wood)
 3. straighten: garments by the torso axis (body below the sleeves), gadgets by the outline's rectangle;
    --ruota N first turns sideways shots so the print reads horizontally (90 = counter-clockwise)
 4. compose 1080x1080 on the house background with componi_post.py

Usage: python3 tools/instagram/post_da_contorno.py foto.webp post.jpg [--tipo capo|gadget] [--ruota 90]
       [--no-raddrizza] [--ritaglio cutout.png]
"""
import argparse, os, subprocess, sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def keep_mask(a, punto):
    line = (a[..., 3] < 128).astype(np.uint8)
    if not line.any():
        sys.exit("nessun contorno trasparente nella foto")
    h, w = line.shape
    x, y = punto or (w // 2, h // 2)
    for r in (0, 10, 20, 30, 40):          # close gaps in the hand-drawn line if the inside leaks out
        L = line if r == 0 else cv2.morphologyEx(
            line, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(1 - L, 4)
        k = lab[y, x]
        bx, by, bw, bh, area = st[k]
        if k and area < 0.9 * h * w and not (bx == 0 and by == 0 and bw == w and bh == h):
            return (lab == k).astype(np.uint8)
    sys.exit("il contorno non si chiude: indica un punto interno con --punto x,y")


def clean(a, keep):
    rgb = a[..., :3].astype(int)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    hsv = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2HSV)
    inside = keep > 0
    warm = np.median(hsv[..., 0][inside]) < 25 and np.median(hsv[..., 1][inside]) > 90   # orange/red/brown product
    bad = (g > r + 20) & (g > b + 10)
    if not warm:
        bad |= (r > b + 45) & (r > g + 25) & (r > 80) & (r < 235)
    bad = cv2.morphologyEx((bad & inside).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    edge = keep - cv2.erode(keep, np.ones((31, 31), np.uint8))
    n, l, s, _ = cv2.connectedComponentsWithStats(bad, 8)
    rem = np.zeros_like(keep)
    for i in range(1, n):
        if s[i, 4] > 150 and s[i, 4] < 0.15 * keep.sum() and edge[l == i].any():
            rem[l == i] = 1
    keep = keep & (1 - cv2.dilate(rem, np.ones((5, 5), np.uint8)))
    keep = cv2.morphologyEx(keep, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, l, s, _ = cv2.connectedComponentsWithStats(keep, 4)
    return (l == np.argmax(s[1:, 4]) + 1).astype(np.uint8)


def tilt(img, tipo):
    m = np.asarray(img)[..., 3] > 128
    if tipo == "capo":                     # torso axis: midpoints of the body rows below the sleeves
        ys = np.nonzero(m.any(1))[0]
        y0, H = ys[0], ys[-1] - ys[0]
        pts = [(y, (xs[0] + xs[-1]) / 2) for y in range(int(y0 + 0.5 * H), int(y0 + 0.9 * H), 5)
               if len(xs := np.nonzero(m[y])[0])]
        p = np.array(pts)
        return -float(np.degrees(np.arctan(np.polyfit(p[:, 0], p[:, 1], 1)[0])))
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    box = cv2.boxPoints(cv2.minAreaRect(max(cs, key=cv2.contourArea)))
    edges = [box[(i + 1) % 4] - box[i] for i in range(4)]
    dx, dy = max(edges, key=lambda e: np.hypot(*e))        # longest side of the outline's rectangle
    ang = (np.degrees(np.arctan2(dy, dx)) + 45) % 90 - 45  # its tilt from the nearest axis (image y down)
    return float(ang) if abs(ang) < 10 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("foto")
    ap.add_argument("out")
    ap.add_argument("--tipo", choices=("capo", "gadget"), default="capo")
    ap.add_argument("--ruota", type=float, default=0, help="turn first (degrees, counter-clockwise)")
    ap.add_argument("--no-raddrizza", action="store_true", help="e.g. three-quarter side shots")
    ap.add_argument("--punto", help="x,y inside the contour (default: photo centre)")
    ap.add_argument("--ritaglio", help="also save the transparent cut-out here")
    ap.add_argument("--sfondo", choices=("auto", "nero", "bianco"), default="auto")
    o = ap.parse_args()

    a = np.array(Image.open(o.foto).convert("RGBA"))
    punto = tuple(map(int, o.punto.split(","))) if o.punto else None
    keep = clean(a, keep_mask(a, punto))
    al = cv2.GaussianBlur(cv2.erode(keep, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
    a[..., 3] = (np.clip(al, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(a)
    if o.ruota:
        img = img.rotate(o.ruota, resample=Image.BICUBIC, expand=True)
    ang = 0.0 if o.no_raddrizza else tilt(img.crop(img.getbbox()), o.tipo)
    if abs(ang) > 0.2:
        img = img.rotate(ang, resample=Image.BICUBIC, expand=True)
    img = img.crop(img.getbbox())
    cut = o.ritaglio or os.path.splitext(o.out)[0] + "-ritaglio.png"
    img.save(cut)
    print(f"raddrizzato di {ang:+.1f} gradi; ritaglio: {cut}")
    subprocess.run([sys.executable, os.path.join(HERE, "componi_post.py"), cut, o.out,
                    "--sfondo-nero", os.path.join(HERE, "sfondo-nero.png"),
                    "--sfondo-bianco", os.path.join(HERE, "sfondo-bianco.png"),
                    "--tipo", o.tipo, "--sfondo", o.sfondo], check=True)
    if not o.ritaglio:
        os.remove(cut)


if __name__ == "__main__":
    main()
