"""Draw ball paths of a frame range onto the warped table, ticks every 10 frames.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python reference/tools/paths.py <track.json> <out.jpg> <first> <last>
"""

import json
import sys

import cv2 as cv

from modules import Table

d = json.load(open(sys.argv[1]))
out, a, b = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
table = Table(cv.imread(d["empty_table"]))
cap = cv.VideoCapture(d["video"], cv.CAP_AVFOUNDATION)
cap.set(cv.CAP_PROP_POS_FRAMES, a)
img = table.warp_perspective(cap.read()[1])
COLORS = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255), (200, 0, 200), (0, 200, 200)]
paths = {}
for fr in d["frames"][a : b + 1]:
    for tid, x, y, _ in fr["tracks"]:
        paths.setdefault(tid, []).append((fr["i"], int(x), int(y)))
for k, (tid, p) in enumerate(sorted(paths.items())):
    c = COLORS[k % len(COLORS)]
    last = (p[0][1], p[0][2])
    for (_, x0, y0), (_, x1, y1) in zip(p, p[1:]):
        cv.line(img, (x0, y0), (x1, y1), c, 4)
    for f, x, y in p:
        if f % 10 == 0 and (f == p[0][0] or abs(x - last[0]) + abs(y - last[1]) > 15):
            cv.circle(img, (x, y), 7, c, -1)
            cv.putText(img, str(f), (x + 10, y - 10), cv.FONT_HERSHEY_SIMPLEX, 1.0, c, 2)
        if f % 10 == 0:
            last = (x, y)
    f, x, y = p[0]
    cv.putText(img, f"ID {tid}", (x - 40, y + 70), cv.FONT_HERSHEY_SIMPLEX, 1.6, c, 4)
cv.putText(img, f"frames {a}-{b}", (60, 110), cv.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 5)
cv.imwrite(out, cv.resize(img, None, fx=0.5, fy=0.5), [cv.IMWRITE_JPEG_QUALITY, 85])
