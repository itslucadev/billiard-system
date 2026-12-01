"""Extract the six pocket rims from an empty-table frame and draw them.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python reference/tools/pockets.py <empty_table.png> <out.jpg> [video [frame]]

The empty image only defines the warp (as in track.py). With a video, the rims
are measured on the median of 25 frames of that video (balls and cue vanish),
because the camera can sit a few px off the empty image. [frame] picks the
background frame for the picture (default: the median).

Hole = dark region behind each pocket in the warped top view (grey level
below an Otsu threshold taken around the pocket). Rim = the part of the hole
contour that borders cloth (bed or cushion rubber): a ball has fallen once
it no longer overlaps this rim. Writes <out>.json with rims and hole contours
(warped px).
"""

import json
import sys

import cv2 as cv
import numpy as np

from config import TableConfig
from modules import Table
from utils import cloth_mask

ROI = 220  # px around each pocket point
SEED = 45  # hole seed: pocket point moved this far away from the table
GAP = 41  # contour points; bridges short gaps in the rim

empty = cv.imread(sys.argv[1])
table = Table(empty)
warped = table.empty_warped_frame
bg = warped
if len(sys.argv) > 3:
    cap = cv.VideoCapture(sys.argv[3])
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    shots = []
    for i in np.linspace(0, n - 1, 25).astype(int):
        cap.set(cv.CAP_PROP_POS_FRAMES, int(i))
        ok, img = cap.read()
        if ok:
            shots.append(table.warp_perspective(img))
    warped = bg = np.median(np.stack(shots), axis=0).astype(np.uint8)
    if len(sys.argv) > 4:
        cap.set(cv.CAP_PROP_POS_FRAMES, int(sys.argv[4]))
        bg = table.warp_perspective(cap.read()[1])
x0, y0, x1, y1 = table.play_area
xm = (x0 + x1) / 2
POCKETS = {  # pocket point, outward direction
    "oben_links": ((x0, y0), (-1, -1)),
    "oben_mitte": ((xm, y0), (0, -1.4)),
    "oben_rechts": ((x1, y0), (1, -1)),
    "unten_links": ((x0, y1), (-1, 1)),
    "unten_mitte": ((xm, y1), (0, 1.4)),
    "unten_rechts": ((x1, y1), (1, 1)),
}
fw, fh = table.frame_size
gray = cv.GaussianBlur(cv.cvtColor(warped, cv.COLOR_BGR2GRAY), (5, 5), 0)
cloth_raw = cv.morphologyEx(cloth_mask(warped), cv.MORPH_OPEN, np.ones((5, 5), np.uint8))
cloth = cv.dilate(cloth_raw, np.ones((15, 15), np.uint8))



def trim_hooks(rim, step=6, max_cut=50, max_turn=60):
    """Drop a short hook at the start of the rim (where it bends into the cushion
    gutter at a jaw tip): cut at the last sharp bend within max_cut points."""
    cut = 0
    for i in range(step, min(max_cut, len(rim) - step)):
        u, v = rim[i] - rim[i - step], rim[i + step] - rim[i]
        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        if cos < np.cos(np.radians(max_turn)):
            cut = i
    return rim[cut:]


rims, holes = {}, {}
for name, ((px, py), (dx, dy)) in POCKETS.items():
    xa, ya = int(max(0, px - ROI)), int(max(0, py - ROI))
    xb, yb = int(min(fw, px + ROI)), int(min(fh, py + ROI))
    g = gray[ya:yb, xa:xb]
    t, dark = cv.threshold(g, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    dark = cv.morphologyEx(dark, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5)))
    # Thin dark gutters along the cushions touch the hole: pick the hole on a
    # strongly opened mask (gutters vanish), then restore its exact edge.
    k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (31, 31))
    _, labels = cv.connectedComponents(cv.morphologyEx(dark, cv.MORPH_OPEN, k))
    sx, sy = int(px + dx * SEED - xa), int(py + dy * SEED - ya)
    core = (labels == labels[sy, sx]).astype(np.uint8)
    hole = (cv.dilate(core, k) & (dark > 0)).astype(np.uint8)
    # the cup in the middle pockets is lighter than the hole but not cloth
    # either: absorb non-cloth pixels touching the hole (corners have no cup and
    # would grow into the cushion gutters instead)
    if "mitte" in name:
        lip = cv.dilate(hole, cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25))) & (cloth_raw[ya:yb, xa:xb] == 0)
        hole = (hole | lip).astype(np.uint8)
    hole = cv.morphologyEx(hole, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    c = max(cv.findContours(hole, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0], key=cv.contourArea)
    c = c.reshape(-1, 2) + (xa, ya)
    holes[name] = c
    keep = cloth[c[:, 1], c[:, 0]] > 0
    # drop the cushion backs: the warped frame puts them FRAME_MARGIN from the border
    b = TableConfig.FRAME_MARGIN + 10
    keep &= (c[:, 0] > b) & (c[:, 0] < fw - b) & (c[:, 1] > b) & (c[:, 1] < fh - b)
    # longest run of cloth-bordering points (contour is cyclic) = the rim;
    # gaps up to GAP points (shadowed notch at a jaw tip) do not break a run
    keep = cv.dilate(keep.astype(np.uint8).reshape(1, -1), np.ones((1, GAP), np.uint8),
                     borderType=cv.BORDER_WRAP).ravel() > 0
    keep = cv.erode(keep.astype(np.uint8).reshape(1, -1), np.ones((1, GAP), np.uint8),
                    borderType=cv.BORDER_WRAP).ravel() > 0
    k = np.concatenate([keep, keep])
    best, start, run = (0, 0), None, 0
    for i, v in enumerate(k):
        if v:
            start = i if run == 0 else start
            run += 1
            if run > best[0] and run <= len(c):
                best = (run, start)
        else:
            run = 0
    n, s = best
    rim = c[np.arange(s, s + n) % len(c)]
    rims[name] = trim_hooks(trim_hooks(rim)[::-1])[::-1]

over = bg.copy()
cv.rectangle(over, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 2)
for name in rims:
    cv.polylines(over, [holes[name].reshape(-1, 1, 2)], True, (0, 255, 0), 1)
    cv.polylines(over, [rims[name].reshape(-1, 1, 2)], False, (0, 0, 255), 3)

ov = cv.resize(over, None, fx=0.5, fy=0.5)
zooms = []
for name, ((px, py), _) in POCKETS.items():
    r = 170
    padded = cv.copyMakeBorder(over, r, r, r, r, cv.BORDER_CONSTANT)
    crop = padded[int(py) : int(py) + 2 * r, int(px) : int(px) + 2 * r]
    crop = cv.resize(crop, (ov.shape[0] // 2, ov.shape[0] // 2))
    cv.putText(crop, name, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv.putText(crop, name, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 1)
    zooms.append(cv.copyMakeBorder(crop, 4, 4, 4, 4, cv.BORDER_CONSTANT, value=(255, 255, 255)))
grid = np.vstack([np.hstack(zooms[:3]), np.hstack(zooms[3:])])
if grid.shape[0] != ov.shape[0]:
    grid = cv.resize(grid, (grid.shape[1] * ov.shape[0] // grid.shape[0], ov.shape[0]))
cv.imwrite(sys.argv[2], np.hstack([ov, grid]), [cv.IMWRITE_JPEG_QUALITY, 85])
out_json = sys.argv[2].rsplit(".", 1)[0] + ".json"
json.dump({"rims": {k: v.tolist() for k, v in rims.items()}, "holes": {k: v.tolist() for k, v in holes.items()}},
          open(out_json, "w"), separators=(",", ":"))
print(out_json)
