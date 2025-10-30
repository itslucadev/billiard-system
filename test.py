import json
import math

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def extract_history_positions(data, tracker_id):
    """Return list of (x,y,radius) for given tracker_id from history."""
    history_positions = []
    for frame in data["history"]:
        for obj in frame:
            if obj["tracker_id"] == tracker_id:
                history_positions.append(
                    (obj["center"][0], obj["center"][1], obj["radius"])
                )
    return history_positions


def kalman_filter_cv2d_opencv(
    positions, dt=1.0, process_noise=1e-2, measurement_noise=1e-1
):
    """
    Run a 4D (x, y, vx, vy) Kalman filter using OpenCV's cv.KalmanFilter.
    Returns: filtered positions and next predicted position.
    """
    n = len(positions)
    if n < 2:
        raise ValueError("Need at least 2 positions for Kalman Filter.")

    kf = cv.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        np.float32,
    )
    kf.measurementMatrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ],
        np.float32,
    )
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * measurement_noise
    kf.errorCovPost = np.eye(4, dtype=np.float32) * 1e3

    # initial state
    x0, y0 = positions[0]
    x1, y1 = positions[1]
    vx0, vy0 = x1 - x0, y1 - y0
    kf.statePost = np.array([[x0], [y0], [vx0], [vy0]], np.float32)

    filtered = []

    for pos in positions:
        measurement = np.array([[pos[0]], [pos[1]]], np.float32)
        kf.predict()
        estimate = kf.correct(measurement)
        filtered.append((float(estimate[0]), float(estimate[1])))

    # one-step future prediction
    pred = kf.predict()
    next_pred = (float(pred[0]), float(pred[1]))
    return np.array(filtered), next_pred


def segment_projection(p, a, b):
    ab = b - a
    denom = np.dot(ab, ab)
    if denom == 0:
        return np.linalg.norm(p - a), a, 0.0, 0.0
    t = np.clip(np.dot(p - a, ab) / denom, 0, 1)
    proj = a + t * ab
    dist = np.linalg.norm(p - proj)
    seg_len = math.sqrt(denom)
    return dist, proj, t, seg_len


# ------------------------------------------------------------
# Main logic
# ------------------------------------------------------------

path = "hit_detections/test_sim_000001.json"
data = load_json(path)

# --- Extract positions ---
ball3_hist = extract_history_positions(data, tracker_id=3)
ball1_hist = extract_history_positions(data, tracker_id=1)

# --- Current positions ---
ball3_current = next(obj for obj in data["current"] if obj["tracker_id"] == 3)
ball1_current = next(obj for obj in data["current"] if obj["tracker_id"] == 1)
candidate = np.array(ball1_current["center"], dtype=float)

# --- Combine history + current for ball 3 ---
positions3 = [(x, y) for x, y, _ in ball3_hist]
positions3.append(tuple(ball3_current["center"]))

# --- Compute tolerance d (HISTORY ONLY) ---
mean_r3 = np.mean([r for _, _, r in ball3_hist])
mean_r1 = np.mean([r for _, _, r in ball1_hist])
d = float(mean_r3 + mean_r1)
print(f"Tolerance d = {d:.2f}")

# --- Kalman filtering ---
filtered_xy, next_pred = kalman_filter_cv2d_opencv(positions3)

# --- Check collision ONLY in the segment (last history → predicted) ---
a = np.array(ball3_hist[-1][:2], dtype=float)  # last historical position
b = np.array(next_pred, dtype=float)
dist, proj_point, t, seg_len = segment_projection(candidate, a, b)
proj = {"distance": float(dist), "projected_point": proj_point}
hit = dist <= d
print(f"Candidate distance (last hist→pred) = {proj['distance']:.2f}, within d? {hit}")

# --- Table bounds ---
bounds = data.get("bounds", [0, 0, 0, 0])
x_min, y_min, x_max, y_max = bounds

# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
filtered_xy = np.array(filtered_xy)

# draw table bounds --------------------------------------------------------  # NEW
table_rect = Rectangle(
    (x_min, y_min),
    x_max - x_min,
    y_max - y_min,
    linewidth=2,
    edgecolor="darkgreen",
    facecolor="none",
    label="Table bounds",
)
ax.add_patch(table_rect)

# raw history
ax.plot(*zip(*positions3), "o--", label="Ball 3 history + current", alpha=0.5)
# filtered
ax.plot(filtered_xy[:, 0], filtered_xy[:, 1], lw=2, label="Kalman filtered trajectory")
# predicted
ax.plot(next_pred[0], next_pred[1], marker="*", ms=15, label="Next predicted")
# candidate
ax.scatter(
    candidate[0], candidate[1], s=100, edgecolor="black", label="Ball 1 candidate"
)

# highlight the checked segment (last history → predicted)
ax.plot([a[0], b[0]], [a[1], b[1]], linestyle="--", lw=2, label="Checked segment")

# tolerance band ONLY along that segment
ax.fill_between(
    [a[0], b[0]],
    [a[1] - d, b[1] - d],
    [a[1] + d, b[1] + d],
    alpha=0.1,
    label=f"Tolerance ±{d:.1f}",
)

# projection point
ax.plot(
    proj["projected_point"][0],
    proj["projected_point"][1],
    marker="o",
    markersize=10,
    label="Projection on segment",
)

ax.set_aspect("equal")
ax.set_xlim(x_min - 100, x_max + 100)
ax.set_ylim(y_min - 100, y_max + 100)
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_title(
    f"Ball 3 (last hist → predicted) vs Ball 1 candidate\n"
    f"Distance={proj['distance']:.2f}, d={d:.2f}, hit={hit}"
)
plt.show()
