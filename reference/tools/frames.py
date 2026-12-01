"""Zoomed frame strips around events, for confirming them by eye.

Usage (repo root):
  .venv/bin/python reference/tools/frames.py <track.json> <out_dir> <frame>:<ball>[,<ball>][:<step>] ...

For each spec writes <out_dir>/<frame>_<balls>.jpg: frames f-2s, f-s, f, f+s, f+2s
(step s, default 3)
of the warped top view, cropped around the named balls (position at f), 1.5x
zoom, frame number burnt in, plus a small overview with the crop box.
"""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from modules import Table

d = json.load(open(sys.argv[1]))
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
table = Table(cv.imread(d["empty_table"]))
cap = cv.VideoCapture(d["video"], cv.CAP_AVFOUNDATION)
pos = {}
for fr in d["frames"]:
    for tid, x, y, _ in fr["tracks"]:
        pos[(tid, fr["i"])] = (x, y)


def frame(i):
    cap.set(cv.CAP_PROP_POS_FRAMES, i)
    ok, img = cap.read()
    return table.warp_perspective(img) if ok else None


def last_pos(tid, f):
    for g in range(f, f - 300, -1):
        if (tid, g) in pos:
            return pos[(tid, g)]
    return None


HALF = 180  # output tile half size
REGION = 120  # crop half size in warped px (~3 ball diameters), shown at 1.5x
for spec in sys.argv[3:]:
    f, balls, *rest = spec.split(":")
    f, step = int(f), int(rest[0]) if rest else 3
    ids = [int(b) for b in balls.split(",")]
    pts = [p for p in (last_pos(b, f) for b in ids) if p]
    cx, cy = np.mean(pts, axis=0)
    tiles = []
    for g in (f - 2 * step, f - step, f, f + step, f + 2 * step):
        img = frame(g)
        if img is None:
            continue
        h, w = img.shape[:2]
        xa, ya = int(max(0, cx - REGION)), int(max(0, cy - REGION))
        xb, yb = int(min(w, cx + REGION)), int(min(h, cy + REGION))
        crop = cv.resize(img[ya:yb, xa:xb], (2 * HALF, 2 * HALF))
        cv.rectangle(crop, (0, 0), (150, 34), (0, 0, 0), -1)
        cv.putText(crop, f"{g}", (8, 26), cv.FONT_HERSHEY_SIMPLEX, 0.9,
                   (0, 255, 255) if g == f else (255, 255, 255), 2)
        tiles.append(crop)
        if g == f:
            ov = img.copy()
            cv.rectangle(ov, (xa, ya), (xb, yb), (0, 0, 255), 12)
            ov = cv.resize(ov, (2 * HALF * ov.shape[1] // ov.shape[0], 2 * HALF))
    strip = np.hstack(tiles + [ov])
    cv.imwrite(str(out / f"{f}_{balls.replace(',', '-')}_s{step}.jpg"), strip, [cv.IMWRITE_JPEG_QUALITY, 85])
    print(out / f"{f}_{balls.replace(',', '-')}_s{step}.jpg")
