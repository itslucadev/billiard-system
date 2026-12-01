"""Propose event candidates from a track dump (see track.py).

Usage (repo root):
  .venv/bin/python reference/tools/candidates.py <track.json> [out.json]

Candidates are a starting point for manual confirmation, not ground truth:
- start:   a ball goes from rest to moving (cue strike if it is the cue ball
           and nothing else moves, otherwise a ball-ball contact candidate)
- turn:    a moving ball changes direction (cushion if near the cushion
           nose, ball contact if near another ball)
- vanish:  a track ends (pocket if near a pocket)
- rest:    every ball is at rest again after motion

Coordinates: warped top view. Cushion and pocket names as in
docs/adr/0002-taschen-und-banden.md (as seen in the video, head end left).
"""

import json
import math
import sys
from collections import defaultdict

import numpy as np

d = json.load(open(sys.argv[1]))
fps = d["fps"]
x0, y0, x1, y1 = d["play_area"]
POCKETS = {
    "oben_links": (x0, y0),
    "oben_mitte": ((x0 + x1) / 2, y0),
    "oben_rechts": (x1, y0),
    "unten_links": (x0, y1),
    "unten_mitte": ((x0 + x1) / 2, y1),
    "unten_rechts": (x1, y1),
}

pos = defaultdict(dict)  # id -> frame -> (x, y, r)
for fr in d["frames"]:
    for tid, x, y, r in fr["tracks"]:
        pos[tid][fr["i"]] = (x, y, r)
nframes = len(d["frames"])
R = float(np.median([r for p in pos.values() for (_, _, r) in p.values()]))

# Speed in px per frame, from positions 2 frames apart (detector jitter is ~1 px).
MOVE = 2.0 * 60 / fps  # px/frame threshold; scaled so it means the same speed at 30 fps


def vel(tid, f, k=2):
    p = pos[tid]
    if f in p and f - k in p:
        return ((p[f][0] - p[f - k][0]) / k, (p[f][1] - p[f - k][1]) / k)
    return None


def speed(tid, f):
    v = vel(tid, f)
    return math.hypot(*v) if v else 0.0


STOP_RUN = int(fps / 6)  # frames below half the threshold before a ball counts as stopped
_state = {}


def moving(tid, f):
    """Hysteresis: starts after 3 frames above MOVE, stops after STOP_RUN frames below MOVE/2."""
    m = _state.get(tid, False)
    if not m and all(speed(tid, g) > MOVE for g in (f - 2, f - 1, f)):
        m = True
    elif m and all(speed(tid, g) < MOVE / 2 for g in range(f - STOP_RUN + 1, f + 1)):
        m = False
    _state[tid] = m
    return m


def edge(x, y):
    half = "links" if x < (x0 + x1) / 2 else "rechts"
    dists = {"kopf": x - x0, "fuss": x1 - x, f"oben_{half}": y - y0, f"unten_{half}": y1 - y}
    side = min(dists, key=dists.get)
    return side, dists[side]


def nearest_ball(tid, f):
    p = pos[tid].get(f)
    best = None
    for o, q in pos.items():
        if o == tid or f not in q:
            continue
        dist = math.hypot(p[0] - q[f][0], p[1] - q[f][1])
        if best is None or dist < best[1]:
            best = (o, dist)
    return best


events = []
was_moving = {tid: False for tid in pos}
any_motion_since_rest = False
rest_run = 0
last_dir = {}

for f in range(nframes):
    mov = {tid: moving(tid, f) for tid in pos if f in pos[tid]}
    for tid, m in mov.items():
        if m and not was_moving.get(tid):
            # back-date to first frame above threshold
            start = f - 2
            others = [o for o, om in mov.items() if om and o != tid]
            nb = nearest_ball(tid, start)
            events.append(
                dict(
                    frame=start,
                    kind="start",
                    ball=tid,
                    guess="cue_strike" if tid == 0 and not others else "ball_contact",
                    moving_others=others,
                    nearest=(nb[0], round(nb[1] / R, 2)) if nb else None,
                )
            )
        was_moving[tid] = m
        # direction change of a moving ball, measured over 4-frame windows
        if m and f - 6 in pos[tid]:
            a, b = vel(tid, f - 4, 4), vel(tid, f, 4)
            if a and b and math.hypot(*a) > MOVE and math.hypot(*b) > MOVE * 0.5:
                ang = abs(math.degrees(math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])))
                ang = min(ang, 360 - ang)
                if ang > 25 and f - last_dir.get(tid, -99) > 8:
                    last_dir[tid] = f
                    x, y, _ = pos[tid][f - 4]
                    side, dist = edge(x, y)
                    nb = nearest_ball(tid, f - 4)
                    if dist < 2.5 * R:
                        guess = f"cushion_{side}"
                    elif nb and nb[1] < 3 * R:
                        guess = f"ball_contact_{nb[0]}"
                    else:
                        guess = "unknown"
                    events.append(
                        dict(
                            frame=f - 4,
                            kind="turn",
                            ball=tid,
                            angle=round(ang),
                            guess=guess,
                            cushion_dist_R=round(dist / R, 2),
                            nearest=(nb[0], round(nb[1] / R, 2)) if nb else None,
                        )
                    )
    # track end
    for tid, p in pos.items():
        if f == max(p) and f < nframes - 1:
            x, y, _ = p[f]
            name, (px, py) = min(POCKETS.items(), key=lambda kv: math.hypot(x - kv[1][0], y - kv[1][1]))
            dist = math.hypot(x - px, y - py)
            events.append(
                dict(
                    frame=f,
                    kind="vanish",
                    ball=tid,
                    guess=f"pocket_{name}" if dist < 4 * R else "lost",
                    pocket_dist_R=round(dist / R, 2),
                )
            )
    if any(mov.values()):
        any_motion_since_rest = True
        rest_run = 0
    else:
        rest_run += 1
        if any_motion_since_rest and rest_run == int(fps / 2):
            # rest = first frame the last ball dropped below MOVE/2 for good
            events.append(dict(frame=f - rest_run + 1 - STOP_RUN + 1, kind="rest", guess="all_at_rest"))
            any_motion_since_rest = False

events.sort(key=lambda e: e["frame"])
out = dict(video=d["video"], fps=fps, ball_radius_px=round(R, 1), play_area=d["play_area"],
           tracks={tid: [min(p), max(p)] for tid, p in sorted(pos.items())}, events=events)
if len(sys.argv) > 2:
    json.dump(out, open(sys.argv[2], "w"), indent=1)
print("tracks", out["tracks"], "R", out["ball_radius_px"])
for e in events:
    print(e["frame"], e["kind"], e.get("ball", ""), e["guess"],
          {k: v for k, v in e.items() if k not in ("frame", "kind", "ball", "guess")})
