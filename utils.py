"""
Utility functions for pool table and ball detection
"""

import json
import pickle
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import cv2 as cv
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans

# Global variables to cache calibration data
_camera_matrix = None
_dist_coeffs = None
_new_camera_matrix = None
_mapx = None
_mapy = None
_roi = None


COLORS = {
    "yellow": (0, 255, 255),
    "red": (0, 0, 255),
    "green": (0, 255, 0),
    "blue": (255, 0, 0),
    "purple": (128, 0, 128),
    "orange": (0, 165, 255),
    "brown": (102, 51, 0),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
}


def get_color_limits(color: str):
    c = np.uint8([[COLORS[color]]])
    hsv = cv.cvtColor(c, cv.COLOR_BGR2HSV)

    lower_threshold = np.array([max(hsv[0][0][0] - 10, 0), 100, 100])
    upper_threshold = np.array([min(hsv[0][0][0] + 10, 255), 255, 255])

    return lower_threshold, upper_threshold


def _load_calibration_data():
    """Load camera calibration data from pickle files."""
    global _camera_matrix, _dist_coeffs, _new_camera_matrix, _mapx, _mapy, _roi

    if _camera_matrix is not None:
        return

    try:
        with open("camera-calibration/cameraMatrix.pkl", "rb") as f:
            _camera_matrix = pickle.load(f)

        with open("camera-calibration/dist.pkl", "rb") as f:
            _dist_coeffs = pickle.load(f)

        # We need to compute the optimal camera matrix and maps for a reference frame size
        # Using the frame size from calibration.py
        frame_size = (1686, 868)
        w, h = frame_size

        _new_camera_matrix, _roi = cv.getOptimalNewCameraMatrix(
            _camera_matrix, _dist_coeffs, (w, h), 1, (w, h)
        )

        _mapx, _mapy = cv.initUndistortRectifyMap(
            _camera_matrix, _dist_coeffs, None, _new_camera_matrix, (w, h), 5
        )

    except FileNotFoundError as e:
        raise FileNotFoundError(f"Camera calibration files not found: {e}")


def get_undistorted_remapped_frame(frame: np.ndarray) -> np.ndarray:
    """
    Apply camera undistortion with remapping to a frame.

    Args:
        frame: Input frame to undistort

    Returns:
        Undistorted and cropped frame
    """
    global _mapx, _mapy, _roi

    _load_calibration_data()

    # Get frame dimensions
    h, w = frame.shape[:2]

    # If frame size is different from calibration, we need to recompute maps
    if _mapx.shape != (h, w) or _mapy.shape != (h, w):
        global _new_camera_matrix, _roi
        _new_camera_matrix, _roi = cv.getOptimalNewCameraMatrix(
            _camera_matrix, _dist_coeffs, (w, h), 1, (w, h)
        )

        _mapx, _mapy = cv.initUndistortRectifyMap(
            _camera_matrix, _dist_coeffs, None, _new_camera_matrix, (w, h), 5
        )

    # Apply remapping
    dst = cv.remap(frame, _mapx, _mapy, cv.INTER_LINEAR)

    # Crop the image using ROI
    x, y, crop_w, crop_h = _roi
    dst = dst[y : y + crop_h, x : x + crop_w]

    return dst


def convert_to_supervision_detections(
    detected_balls: List[Tuple[int, int, int, str]],
) -> sv.Detections:
    """Convert ball detections from (cx, cy, radius) tuples to supervision Detections format."""
    if not detected_balls:
        return sv.Detections.empty()

    xyxy = []
    confidences = []
    class_id = []
    radii = []

    for cx, cy, radius, class_name in detected_balls:
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = int(cx + radius)
        y2 = int(cy + radius)

        xyxy.append([x1, y1, x2, y2])
        confidences.append(1.0)
        class_id.append(class_name)
        radii.append(radius)

    return sv.Detections(
        xyxy=np.array(xyxy),
        class_id=np.array(class_id),
        confidence=np.array(confidences),
        data={"radius": np.array(radii)},
    )


def supervision_to_sort_input(
    detections: sv.Detections,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if detections is None or len(detections) == 0:
        return np.empty((0, 5), dtype=float), {
            "xyxy": np.empty((0, 4), dtype=float),
            "per_index": [],
        }

    xyxy = np.asarray(detections.xyxy, dtype=float)
    has_conf = hasattr(detections, "confidence") and detections.confidence is not None
    scores = (
        np.asarray(detections.confidence, dtype=float)
        if has_conf
        else np.ones((len(xyxy),), dtype=float)
    )

    dets = np.concatenate([xyxy, scores.reshape(-1, 1)], axis=1)

    class_ids = detections.class_id if hasattr(detections, "class_id") else None
    data_dict = detections.data if hasattr(detections, "data") else None

    per_index: List[Dict[str, Any]] = []
    for i in range(len(xyxy)):
        meta: Dict[str, Any] = {}
        if class_ids is not None:
            meta["class_id"] = class_ids[i]
        if isinstance(data_dict, Mapping):
            for k, v in data_dict.items():
                try:
                    meta_value = v[i]
                except Exception:
                    meta_value = v
                meta[k] = meta_value
        per_index.append(meta)

    return dets, {"xyxy": xyxy, "per_index": per_index}


def sort_tracks_to_supervision(
    tracks: np.ndarray,
    dets_meta: Dict[str, Any],
    iou_threshold: float = 0.3,
) -> sv.Detections:
    if tracks is None or len(tracks) == 0:
        return sv.Detections.empty()

    tracks = np.asarray(tracks, dtype=float)
    tr_xyxy = tracks[:, :4]
    tr_ids = tracks[:, 4].astype(int)

    det_xyxy = np.asarray(dets_meta.get("xyxy", np.empty((0, 4))), dtype=float)
    per_index: List[Dict[str, Any]] = dets_meta.get("per_index", [])

    if len(det_xyxy) > 0:
        iou = _iou_matrix(tr_xyxy, det_xyxy)
        matches = iou.argmax(axis=1)
        matched_iou = iou[np.arange(len(tr_xyxy)), matches]
    else:
        matches = np.full((len(tr_xyxy),), -1, dtype=int)
        matched_iou = np.zeros((len(tr_xyxy),), dtype=float)

    class_ids: List[Any] = []
    aggregated_data: Dict[str, List[Any]] = {}
    for idx in range(len(tr_xyxy)):
        det_idx = matches[idx]
        meta: Dict[str, Any] = {}
        if (
            det_idx >= 0
            and matched_iou[idx] >= iou_threshold
            and det_idx < len(per_index)
        ):
            meta = per_index[det_idx]
        class_ids.append(meta.get("class_id", None))
        for k, v in meta.items():
            if k == "class_id":
                continue
            aggregated_data.setdefault(k, []).append(v)

    dets = sv.Detections(
        xyxy=tr_xyxy.astype(np.float32),
        class_id=np.asarray(class_ids, dtype=object),
    )
    dets.tracker_id = tr_ids
    if len(aggregated_data) > 0:
        dets.data = {k: np.asarray(v, dtype=object) for k, v in aggregated_data.items()}
    return dets


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=float)
    a = a.astype(float)
    b = b.astype(float)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    xx1 = np.maximum(ax1, bx1)
    yy1 = np.maximum(ay1, by1)
    xx2 = np.minimum(ax2, bx2)
    yy2 = np.minimum(ay2, by2)
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def recover_unmatched_detections(
    unmatched_tracks: np.ndarray,
    detections_history: list,
    max_untracked_frames: int,
) -> sv.Detections:
    """
    Reconstructs supervision.Detections for unmatched tracks using metadata from recent detection history.

    Args:
        unmatched_tracks (np.ndarray): Array of shape (N, 6) with [x1, y1, x2, y2, tracker_id, time_since_update]
        detections_history (List[Optional[sv.Detections]]): History of past detection frames
        max_untracked_frames (int): Maximum number of frames to keep unmatched tracks alive

    Returns:
        Detections: A supervision.Detections object with recovered tracks
    """
    xyxy = []
    class_id = []
    confidence = []
    tracker_id = []
    radius = []

    for track in unmatched_tracks:
        tid = int(track[4])
        time_since_update = int(track[5])

        if time_since_update > max_untracked_frames:
            continue  # skip old tracks

        # Search for last known metadata in history
        found = False
        for past_dets in reversed(detections_history):
            if past_dets is None or past_dets.tracker_id is None:
                continue
            for i in range(len(past_dets)):
                if past_dets.tracker_id[i] == tid:
                    xyxy.append(track[:4])
                    class_id.append(past_dets.class_id[i])
                    confidence.append(1.0)  # fallback confidence
                    tracker_id.append(tid)
                    radius.append(past_dets.data["radius"][i])
                    found = True
                    break
            if found:
                break

    if len(xyxy) == 0:
        return sv.Detections.empty()

    return sv.Detections(
        xyxy=np.array(xyxy),
        class_id=np.array(class_id),
        # confidence=np.array(confidence),
        tracker_id=np.array(tracker_id),
        data={"radius": np.array(radius)},
    )


def format_ball_label(class_name):
    if class_name.startswith("ball_"):
        ball_type = class_name[5:]  # Remove "ball_" prefix
        if ball_type == "white":
            return "White Ball"
        else:
            # Convert "01", "02", etc. to "1", "2", etc.
            ball_number = str(int(ball_type))
            return f"{ball_number} Ball"
    return class_name


def find_dominant_hsv(image, n_clusters=3):
    """
    Find the dominant color in an image using KMeans clustering

    Args:
        image (numpy.ndarray): Image in any color format
        n_clusters (int): Number of color clusters to find

    Returns:
        int: dominant_hue
    """
    pixels = image.copy().reshape(-1, 3)

    # Sample pixels to speed up computation (use every 10th pixel)
    if len(pixels) > 100000:
        step = len(pixels) // 100000
        pixels = pixels[::step]

    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42).fit(pixels)

    # Find cluster with most pixels
    counts = np.bincount(kmeans.labels_)
    dominant_idx = np.argmax(counts)
    dominant_hsv = kmeans.cluster_centers_[dominant_idx]

    return dominant_hsv


def gradient(line):
    x1, y1, x2, y2 = line
    return float("inf") if x2 - x1 == 0 else (y2 - y1) / (x2 - x1)


# ------------------------
# Grundtypen
# ------------------------


@dataclass
class Position:
    x: float
    y: float


@dataclass
class CircleArea:
    type: str = "circle"
    x: float = 0
    y: float = 0
    radius: float = 0


@dataclass
class RectangleArea:
    type: str = "rectangle"
    x: float = 0
    y: float = 0
    width: float = 0
    height: float = 0


@dataclass
class PolygonArea:
    type: str = "polygon"
    points: List[Position] = field(default_factory=list)


Area = Union[CircleArea, RectangleArea, PolygonArea]

# ------------------------
# Setup: Balls
# ------------------------


@dataclass
class Ball:
    id: str
    type: str  # "cueball", "object", "extra"
    position: Optional[Position] = None


# ------------------------
# Rules
# ------------------------


@dataclass
class Rules:
    cueball_in_hand: Optional[bool] = None
    cueball_area: Optional[Area] = None


# ------------------------
# Constraints
# ------------------------


@dataclass
class Constraint:
    type: str  # "no_contact" | "contact"
    targets: Optional[List[str]] = None
    sides: Optional[List[str]] = None


# ------------------------
# Goals
# ------------------------


@dataclass
class Goal:
    type: str  # "pocket", "position", "path"
    target_ball: Optional[str] = None
    target_pocket: Optional[Position] = None
    area: Optional[Area] = None
    optional: Optional[bool] = None
    constraints: Optional[List[Constraint]] = None


# ------------------------
# Exercise
# ------------------------


@dataclass
class Exercise:
    exercise_id: str
    name: str
    description: str
    setup: Dict[str, Any]
    goals: List[Union[Goal, List[Goal]]]
    rules: Optional[Rules] = None

    def to_json(self, filepath: str):
        """Speichert die Übung als JSON"""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
