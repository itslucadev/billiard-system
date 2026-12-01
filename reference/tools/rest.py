"""Find rest (Ruhe) after each shot from measured ball positions.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python reference/tools/rest.py <track.json> [--clips <dir>] [--threshold <px>]

Works on the raw detections of a track.py dump (not the tracks: SORT swaps IDs),
one position per ball class and frame (highest confidence). Rule:

1. Ignore detections in a pocket: centre outside the play area or within
   POCKET_R px of a pocket centre (play area corners, middle of the long sides).
   Pocketed balls and ghosts in the holes thus never block or fake rest.
2. Smooth each ball with a running median over SMOOTH frames (needs at least
   half of them detected).
3. still(f): every ball with at least MIN_SAMPLES smoothed positions in
   [f, f + 1 s) stays within THRESHOLD px of its median position there.
4. Rest frame = first still frame after a non-still phase in which some ball
   was displaced by more than MIN_MOVE px (drops cue occlusion blips).

Prints one line per rest frame with the per-ball max displacement in the rest
second. With --clips, writes rest_<frame>.mp4 per rest frame: half speed,
f-2 s .. f+1.5 s, warped top view, frame number, speed plot (px/frame) and plot of
the rule metric (max displacement in the next 1 s) with threshold line.
"""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

SMOOTH = 9  # frames, running median
THRESHOLD = 3.0  # px; detector noise after smoothing is <= 2.24 px
MIN_SAMPLES = 10  # smoothed positions in the 1 s window for a ball to count
MIN_MOVE = 20.0  # px; a moving phase below this is not a shot
POCKET_R = 45.0  # px, ~1.25 ball radii
TABLE_MM = 2540.0  # play area width
COLORS = {0: (255, 255, 255), 1: (0, 215, 255), 8: (90, 90, 90), 9: (0, 180, 255)}


def ball_of(cls):
    return 0 if cls == 15 else cls + 1


def load(path):
    d = json.loads(Path(path).read_text())
    x0, y0, x1, y1 = d["play_area"]
    pockets = np.array(
        [
            (x0, y0),
            ((x0 + x1) / 2, y0),
            (x1, y0),
            (x0, y1),
            ((x0 + x1) / 2, y1),
            (x1, y1),
        ]
    )
    n = len(d["frames"])
    best = {}
    for fr in d["frames"]:
        for x, y, _, conf, cls in fr["dets"]:
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            if np.min(np.hypot(*(pockets - (x, y)).T)) < POCKET_R:
                continue
            key = (ball_of(cls), fr["i"])
            if key not in best or conf > best[key][2]:
                best[key] = (x, y, conf)
    raw = {}
    for (b, i), (x, y, _) in best.items():
        raw.setdefault(b, np.full((n, 2), np.nan))[i] = (x, y)
    return d, raw


def smooth(p):
    n, h = len(p), SMOOTH // 2
    out = np.full_like(p, np.nan)
    for i in range(n):
        w = p[max(0, i - h) : i + h + 1]
        w = w[~np.isnan(w[:, 0])]
        if len(w) > h:
            out[i] = np.median(w, axis=0)
    return out


def window_metric(s, win):
    """Max distance from the window median over [f, f+win), NaN if too few samples."""
    n = len(s)
    m = np.full(n, np.nan)
    for f in range(n - win + 1):
        w = s[f : f + win]
        w = w[~np.isnan(w[:, 0])]
        if len(w) >= MIN_SAMPLES:
            m[f] = np.max(np.hypot(*(w - np.median(w, axis=0)).T))
    return m


def analyse(path, threshold):
    d, raw = load(path)
    fps = cv.VideoCapture(d["video"]).get(cv.CAP_PROP_FPS)  # dump has it rounded
    win = round(fps)
    sm = {b: smooth(p) for b, p in raw.items()}
    metric = {b: window_metric(s, win) for b, s in sm.items()}
    n = len(d["frames"]) - win + 1
    counted = np.zeros(n, bool)
    still = np.ones(n, bool)
    for m in metric.values():
        ok = ~np.isnan(m[:n])
        counted |= ok
        still &= ~ok | (m[:n] <= threshold)
    still &= counted
    rests, f, start = [], 1, None
    while f < n:
        if not still[f] and still[f - 1]:
            start = f
        if still[f] and not still[f - 1] and start is not None:
            move = max(
                np.nanmax(np.hypot(*(s[start:f] - s[start - 1]).T), initial=0)
                for s in sm.values()
                if not np.isnan(s[start - 1, 0])
            )
            if move > MIN_MOVE:
                rests.append((f, start + win - 1, move))
        f += 1
    return d, fps, win, sm, metric, rests


def speed(s, k=5):
    """px/frame, central difference over 2k frames (1 px steps of the detector)."""
    v = np.full(len(s), np.nan)
    v[k:-k] = np.hypot(*(s[2 * k :] - s[: -2 * k]).T) / (2 * k)
    return v


def plot(series, f0, f1, cur, rest, w, h, ymax, hline, label):
    """Small line plot as an image; series {ball: values}, x = frames f0..f1."""
    img = np.full((h, w, 3), 30, np.uint8)
    pad_l, pad_b = 60, 22
    pw, ph = w - pad_l - 10, h - pad_b - 22

    def xy(i, v):
        return int(pad_l + (i - f0) / (f1 - f0) * pw), int(
            22 + ph - min(v, ymax) / ymax * ph
        )

    cv.rectangle(img, (pad_l, 22), (pad_l + pw, 22 + ph), (80, 80, 80), 1)
    for v in (0, ymax / 2, ymax):
        cv.putText(
            img,
            f"{v:g}",
            (5, xy(f0, v)[1] + 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )
    if hline is not None:
        cv.line(img, xy(f0, hline), xy(f1, hline), (0, 0, 255), 1)
        cv.putText(
            img,
            f"{hline:g} px",
            (xy(f1, hline)[0] - 60, xy(f1, hline)[1] - 4),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
        )
    cv.line(img, xy(rest, 0), xy(rest, ymax), (0, 200, 0), 1)
    cv.putText(
        img,
        f"rest {rest}",
        (xy(rest, 0)[0] + 4, 40),
        cv.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 200, 0),
        1,
    )
    tx = pad_l + 5
    for b, v in series.items():
        c = COLORS.get(b, (200, 120, 255))
        for j in range(f0, min(f1, len(v) - 1)):
            if not np.isnan(v[j]) and not np.isnan(v[j + 1]):
                cv.line(img, xy(j, v[j]), xy(j + 1, v[j + 1]), c, 2, cv.LINE_AA)
        cv.putText(img, f"{b}", (tx, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
        tx += 25
    cv.putText(
        img, label, (tx + 10, 16), cv.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
    )
    cv.line(img, xy(cur, 0), xy(cur, ymax), (255, 255, 255), 1)
    return img


def render(d, fps, sm, metric, rest, threshold, out):
    from modules import Table
    from strategies.processing import read_frames

    table = Table(cv.imread(d["empty_table"]))
    f0, f1 = (
        max(0, rest - round(2 * fps)),
        min(len(d["frames"]) - 1, rest + round(1.5 * fps)),
    )
    x0, y0, x1, y1 = (int(v) for v in d["play_area"])
    W = 1600
    sc = W / (x1 - x0 + 80)
    spd = {b: speed(s) for b, s in sm.items() if np.any(~np.isnan(s[f0 : f1 + 1, 0]))}
    met = {b: metric[b] for b in spd}
    ffmpeg = None
    frames = read_frames(Path(d["video"]), start=f0)
    for i in range(f0, f1 + 1):
        img = table.warp_perspective(next(frames))
        img = img[max(0, y0 - 40) : y1 + 40, max(0, x0 - 40) : x1 + 40]
        img = cv.resize(img, None, fx=sc, fy=sc, interpolation=cv.INTER_AREA)
        ox, oy = max(0, x0 - 40), max(0, y0 - 40)
        for b, s in sm.items():
            if not np.isnan(s[i, 0]):
                p = (int((s[i, 0] - ox) * sc), int((s[i, 1] - oy) * sc))
                cv.circle(img, p, 22, COLORS.get(b, (200, 120, 255)), 1, cv.LINE_AA)
                cv.putText(
                    img,
                    str(b),
                    (p[0] + 20, p[1] - 20),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    COLORS.get(b, (200, 120, 255)),
                    2,
                )
        tag = f"frame {i}  ({'REST' if i >= rest else 'vor rest'} {i - rest:+d})  0.5x"
        cv.rectangle(img, (0, 0), (520, 44), (0, 0, 0), -1)
        cv.putText(
            img,
            tag,
            (10, 31),
            cv.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0) if i >= rest else (255, 255, 255),
            2,
        )
        p1 = plot(
            spd,
            f0,
            f1,
            i,
            rest,
            W // 2,
            220,
            2.0,
            None,
            "speed px/frame (10-frame span)",
        )
        p2 = plot(
            met,
            f0,
            f1,
            i,
            rest,
            W - W // 2,
            220,
            4 * threshold,
            threshold,
            "max disp next 1 s (px)",
        )
        frame = np.vstack([img, np.hstack([p1, p2])])
        if ffmpeg is None:
            h = frame.shape[0] - frame.shape[0] % 2
            ffmpeg = subprocess.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{W}x{h}",
                    "-r",
                    str(Fraction(fps / 2).limit_denominator(1001)),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "20",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                stdin=subprocess.PIPE,
            )
        ffmpeg.stdin.write(np.ascontiguousarray(frame[:h]).tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("track")
    ap.add_argument("--clips")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    a = ap.parse_args()
    d, fps, win, sm, metric, rests = analyse(a.track, a.threshold)
    x0, _, x1, _ = d["play_area"]
    mm = TABLE_MM / (x1 - x0)
    print(
        f"{d['video']}: {fps:.2f} fps, window {win} frames, threshold {a.threshold} px "
        f"({a.threshold * mm:.1f} mm)"
    )
    for f, start, move in rests:
        balls = "  ".join(
            f"{b}: {metric[b][f]:.1f} px"
            for b in sorted(metric)
            if not np.isnan(metric[b][f])
        )
        print(f"rest {f}  (Bewegung ab {start}, max {move:.0f} px weit)  {balls}")
        if a.clips:
            Path(a.clips).mkdir(parents=True, exist_ok=True)
            render(d, fps, sm, metric, f, a.threshold, Path(a.clips) / f"rest_{f}.mp4")


if __name__ == "__main__":
    main()
