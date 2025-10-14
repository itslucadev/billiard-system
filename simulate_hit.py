import json
import os

import cv2 as cv
import numpy as np


def create_kalman():
    """4D Kalman-Filter for position + velocity (x, y, vx, vy)."""
    kf = cv.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    # Maps state [x, y, vx, vy] to measurement [x, y]
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    # Q: process/model uncertainty; higher -> adapt faster, rely less on model
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    # R: measurement/sensor uncertainty; higher -> trust model more than measurements
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
    return kf


def draw_current_balls(frame, current):
    for det in current:
        cx, cy = det.get("center", [None, None])
        r = det.get("radius")
        if cx is None or cy is None or r is None:
            continue
        cv.circle(frame, (int(cx), int(cy)), int(r), (0, 255, 0), 2)


def draw_history(frame, history):
    for dets in history:
        for det in dets or []:
            cx, cy = det.get("center", [None, None])
            r = det.get("radius")
            if cx is None or cy is None or r is None:
                continue
            cv.circle(frame, (int(cx), int(cy)), int(r), (180, 180, 180), 1)


def predict_from_history(history):
    tracks = {}  # tracker_id -> (kf, pts, radius)
    predictions = {}  # tracker_id -> (px, py, radius)

    for dets in history:
        for det in dets or []:
            tid = det["tracker_id"]
            cx, cy = det["center"]
            radius = det["radius"]

            # Init new track
            if tid not in tracks:
                kf = create_kalman()
                kf.statePre = np.array([[cx], [cy], [0], [0]], np.float32)
                kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
                tracks[tid] = (kf, [(cx, cy)], radius)
                continue

            # Update existing track
            kf, pts, last_radius = tracks[tid]
            measurement = np.array([[np.float32(cx)], [np.float32(cy)]])
            prediction = kf.predict()
            estimate = kf.correct(measurement)
            pts.append((float(estimate[0]), float(estimate[1])))
            tracks[tid] = (kf, pts, radius)
            predictions[tid] = (float(prediction[0]), float(prediction[1]), radius)

    return tracks, predictions


def draw_ball_curves(frame, tracks):
    for tid, (_, pts, _) in tracks.items():
        for i in range(1, len(pts)):
            cv.line(
                frame,
                (int(pts[i - 1][0]), int(pts[i - 1][1])),
                (int(pts[i][0]), int(pts[i][1])),
                (255, 255, 255),
                2,
            )


def draw_predictions(frame, predictions):
    for tid, (px, py, r) in predictions.items():
        cv.circle(frame, (int(px), int(py)), int(r), (0, 0, 255), 2)
        cv.putText(
            frame,
            f"ID {tid}",
            (int(px), int(py) - int(r) - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            1,
            cv.LINE_AA,
        )


def line_circle_collision(p1, p2, c_center, c_radius):
    """
    Check if a moving circle from p1->p2 hits another circle centered at c_center.
    Returns True if line segment [p1,p2] intersects circle.
    """
    p1, p2, c = (
        np.array(p1, dtype=np.float32),
        np.array(p2, dtype=np.float32),
        np.array(c_center, dtype=np.float32),
    )
    d = p2 - p1
    f = p1 - c
    r = c_radius

    a = np.dot(d, d)
    b = 2 * np.dot(f, d)
    c_val = np.dot(f, f) - r * r
    discriminant = b * b - 4 * a * c_val
    if discriminant < 0:
        return False

    discriminant = np.sqrt(discriminant)
    t1 = (-b - discriminant) / (2 * a)
    t2 = (-b + discriminant) / (2 * a)
    return (0 <= t1 <= 1) or (0 <= t2 <= 1)


def verify_hit(history, predictions, hits):
    """
    Verify if a hit between balls in hits.balls actually occurred:
    1. Check continuous collision from last history frame to predicted frame.
    2. If not found, check overlap between predicted circles.
    """
    if not hits:
        print("No hits in JSON.")
        return False

    last_frame = history[-1]
    tid1, tid2 = hits[0]["balls"]

    # Get last and predicted positions
    last1 = next((d for d in last_frame if d["tracker_id"] == tid1), None)
    last2 = next((d for d in last_frame if d["tracker_id"] == tid2), None)
    pred1 = predictions.get(tid1)
    pred2 = predictions.get(tid2)

    if not all([last1, last2, pred1, pred2]):
        print("Missing data for verification.")
        return False

    hit_detected = False
    hit_detected |= line_circle_collision(
        last1["center"], pred1[:2], last2["center"], last2["radius"] + last1["radius"]
    )
    hit_detected |= line_circle_collision(
        last2["center"], pred2[:2], last1["center"], last1["radius"] + last2["radius"]
    )

    # Step 2: Fallback to predicted overlap
    if not hit_detected:
        dist = np.linalg.norm(np.array(pred1[:2]) - np.array(pred2[:2]))
        if dist <= (pred1[2] + pred2[2]):
            hit_detected = True

    return hit_detected


def draw_simulation(payload):
    bounds = payload.get("bounds")
    if not bounds or len(bounds) != 4:
        raise ValueError("JSON missing bounds [x_min, y_min, x_max, y_max]")

    x_min, y_min, x_max, y_max = bounds
    width, height = int(x_max - x_min), int(y_max - y_min)
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    history = payload.get("history", [])
    current = payload.get("current", [])
    hits = payload.get("hits", [])

    draw_history(frame, history)
    # draw_current_balls(frame, current)

    tracks, predictions = predict_from_history(history)

    draw_ball_curves(frame, tracks)
    draw_predictions(frame, predictions)

    verified = verify_hit(history, predictions, hits)

    # Display result
    color = (0, 255, 0) if verified else (0, 0, 255)
    text = "Hit verified" if verified else "Verification failed"
    cv.putText(frame, text, (50, 100), cv.FONT_HERSHEY_SIMPLEX, 2, color, 4)

    print(text)
    return frame


def main():
    json_path = "hit_detections/test_sim_000831.json"
    with open(json_path, "r") as f:
        payload = json.load(f)

    frame = draw_simulation(payload)
    title = f"Simulation: {os.path.basename(json_path)}"
    cv.imshow(title, frame)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
