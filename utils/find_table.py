import cv2
import numpy as np

from utils import find_dominant_color


def gradient(line):
    x1, y1, x2, y2 = line
    return float("inf") if x2 - x1 == 0 else (y2 - y1) / (x2 - x1)


frame = cv2.imread("assets/table_with_balls.png")
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
dominant_hue = find_dominant_color(hsv)
lower = np.array([max(dominant_hue - 10, 0), 100, 100])
upper = np.array([min(dominant_hue + 10, 179), 255, 255])
mask = cv2.inRange(hsv, lower, upper)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
largest_contour = max(contours, key=cv2.contourArea) if contours else None

if largest_contour is None:
    raise RuntimeError("No table contour found.")

peri = cv2.arcLength(largest_contour, True)
approx = cv2.approxPolyDP(largest_contour, 0.005 * peri, True)
hull = cv2.convexHull(approx)
hull_points = hull.squeeze()
lines = [
    (
        int(hull_points[i][0]),
        int(hull_points[i][1]),
        int(hull_points[(i + 1) % len(hull_points)][0]),
        int(hull_points[(i + 1) % len(hull_points)][1]),
    )
    for i in range(len(hull_points))
]

vertical, horizontal = [], []
for line in lines:
    g = gradient(line)
    if abs(g) > 10:
        vertical.append(line)
    elif abs(g) < 0.2:
        horizontal.append(line)


def merge_lines(lines, thresh=20):
    merged, used = [], [False for _ in lines]
    for i, l1 in enumerate(lines):
        if used[i]:
            continue
        group, used[i] = [l1], True
        for j, l2 in enumerate(lines):
            if i == j or used[j]:
                continue
            if (
                min(
                    abs(l1[1] - l2[1]),
                    abs(l1[1] - l2[3]),
                    abs(l1[3] - l2[1]),
                    abs(l1[3] - l2[3]),
                )
                < thresh
            ):
                group.append(l2)
                used[j] = True
        xs = [l[0] for l in group] + [l[2] for l in group]
        ys = [l[1] for l in group] + [l[3] for l in group]
        merged.append(
            (
                int(np.mean(xs[: len(group)])),
                int(np.mean(ys[: len(group)])),
                int(np.mean(xs[len(group) :])),
                int(np.mean(ys[len(group) :])),
            )
        )
    return merged


horizontal_merged = merge_lines(horizontal)

# Draw infinite lines
h, w = frame.shape[:2]
for line in vertical:
    x = int(round((line[0] + line[2]) / 2))
    cv2.line(frame, (x, 0), (x, h - 1), (0, 0, 255), 3)
for line in horizontal_merged:
    y = int(round((line[1] + line[3]) / 2))
    cv2.line(frame, (0, y), (w - 1, y), (0, 0, 255), 3)

# Find intersections
intersections = [
    (int(round((v[0] + v[2]) / 2)), int(round((h[1] + h[3]) / 2)))
    for v in vertical
    for h in horizontal_merged
]

# Perspective correction
if len(intersections) == 4:
    pts = np.array(intersections, dtype="float32")
    s, diff = pts.sum(axis=1), np.diff(pts, axis=1)
    ordered = np.zeros((4, 2), dtype="float32")
    ordered[0], ordered[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    ordered[1], ordered[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
    maxWidth = int(
        max(
            np.linalg.norm(ordered[2] - ordered[3]),
            np.linalg.norm(ordered[1] - ordered[0]),
        )
    )
    maxHeight = int(
        max(
            np.linalg.norm(ordered[1] - ordered[2]),
            np.linalg.norm(ordered[0] - ordered[3]),
        )
    )
    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(ordered, dst)
    warped = cv2.warpPerspective(frame, M, (maxWidth, maxHeight))
    cv2.imshow("warped", warped)

cv2.imshow("frame", frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
