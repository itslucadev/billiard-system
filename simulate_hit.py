import json
import os

import cv2 as cv
import numpy as np


def create_kalman():
    """
    4D Kalman-Filter for position + velocity (x, y, vx, vy)
    """
    kf = cv.KalmanFilter(4, 2)
    kf.transitionMatrix = np.array(
        [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
    )
    kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
    kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
    kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5
    return kf


def draw_simulation(payload):
    # --- Bounds prüfen und Frame vorbereiten ---
    bounds = payload.get("bounds")
    if not bounds or len(bounds) != 4:
        raise ValueError("JSON missing bounds [x_min, y_min, x_max, y_max]")
    x_min, y_min, x_max, y_max = bounds
    width = int(x_max - x_min)
    height = int(y_max - y_min)
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # --- 1. History als graue Kreise ---
    history = payload.get("history", [])
    for dets in history:
        for det in dets or []:
            cx, cy = det.get("center", [None, None])
            r = det.get("radius")
            if cx is None or cy is None or r is None:
                continue
            cv.circle(frame, (int(cx), int(cy)), int(r), (180, 180, 180), 1)

    # --- 2. Kalman pro Tracker anwenden ---
    tracks = {}  # tracker_id -> (kf, pts)
    predictions = {}  # tracker_id -> (px, py, radius)

    for dets in history:
        for det in dets or []:
            tid = det["tracker_id"]
            cx, cy = det["center"]
            radius = det["radius"]

            # Erster Punkt: Filter initialisieren
            if tid not in tracks:
                kf = create_kalman()
                kf.statePre = np.array([[cx], [cy], [0], [0]], np.float32)
                kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
                tracks[tid] = (kf, [(cx, cy)], radius)
                continue

            # Weitere Punkte: prädizieren + korrigieren
            kf, pts, last_radius = tracks[tid]
            measurement = np.array([[np.float32(cx)], [np.float32(cy)]])
            prediction = kf.predict()
            estimate = kf.correct(measurement)
            pts.append((float(estimate[0]), float(estimate[1])))
            tracks[tid] = (kf, pts, radius)  # update radius
            predictions[tid] = (float(prediction[0]), float(prediction[1]), radius)

    # --- 3. Kalman-Kurven (blau) zeichnen ---
    for tid, (_, pts, _) in tracks.items():
        for i in range(1, len(pts)):
            cv.line(
                frame,
                (int(pts[i - 1][0]), int(pts[i - 1][1])),
                (int(pts[i][0]), int(pts[i][1])),
                (255, 0, 0),
                2,
            )

    # --- 4. Aktuelle Kugeln (grün) ---
    current = payload.get("current", [])
    for det in current:
        cx, cy = det.get("center", [None, None])
        r = det.get("radius")
        if cx is None or cy is None or r is None:
            continue
        cv.circle(frame, (int(cx), int(cy)), int(r), (0, 255, 0), 2)

    # --- 5. Nächste Vorhersage (rot, gleiche Größe wie Kugeln) ---
    for tid, (px, py, r) in predictions.items():
        cv.circle(frame, (int(px), int(py)), int(r), (0, 0, 255), 2)
        cv.putText(
            frame,
            f"ID {tid}",
            (int(px) + 10, int(py) - 10),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv.LINE_AA,
        )

    return frame


def main():
    json_path = "hit_detections/sim_000831.json"
    with open(json_path, "r") as f:
        payload = json.load(f)

    frame = draw_simulation(payload)
    title = f"Simulation: {os.path.basename(json_path)}"
    cv.imshow(title, frame)
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
