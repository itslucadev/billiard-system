"""
Utility functions for pool table and ball detection
"""

import json
import pickle
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2 as cv
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans
from deep_sort.detection import Detection as DSDetection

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


def supervision_to_deepsort(
    detections: sv.Detections, frame_size: Optional[Tuple[int, int]] = None
):
    if detections is None or len(detections) == 0:
        return []

    xyxy = detections.xyxy if hasattr(detections, "xyxy") else None
    if xyxy is None or len(xyxy) == 0:
        return []

    if frame_size is None:
        frame_h, frame_w = 1.0, 1.0
    else:
        frame_h, frame_w = float(frame_size[0]), float(frame_size[1])


    class_ids = detections.class_id if hasattr(detections, "class_id") else None
    radii = None
    if hasattr(detections, "data") and isinstance(detections.data, dict):
        if "radius" in detections.data:
            radii = detections.data["radius"]
    ds_list = []
    for i in range(len(xyxy)):
        x1, y1, x2, y2 = xyxy[i]
        w = max(0.0, float(x2 - x1))
        h = max(0.0, float(y2 - y1))
        tlwh = np.array([float(x1), float(y1), w, h], dtype=np.float64)
        feature = np.array(
            [
                tlwh[0] / frame_w,
                tlwh[1] / frame_h,
                tlwh[2] / frame_w,
                tlwh[3] / frame_h,
            ],
            dtype=np.float32,
        )
        class_id = None
        if class_ids is not None:
            class_id = class_ids[i]
        radius = None
        if radii is not None:
            radius = float(radii[i])

        ds_list.append(DSDetection(tlwh, float(1), feature, class_id=class_id, radius=radius))

    return ds_list


def deepsort_to_supervision(
    tracks,
    require_confirmed: bool = True,
    require_fresh: bool = True,
) -> sv.Detections:
    xyxy_tracks = []
    tracker_ids = []
    class_ids = []
    radii = []

    for track in tracks:
        if require_confirmed and not track.is_confirmed():
            continue
        if require_fresh and getattr(track, "time_since_update", 0) > 0:
            continue
        tlwh = track.to_tlwh()
        x1, y1, w, h = tlwh
        x2 = x1 + w
        y2 = y1 + h
        xyxy_tracks.append([x1, y1, x2, y2])
        tracker_ids.append(int(track.track_id))
        track_class = getattr(track, "class_id", None)
        class_ids.append(track_class if track_class is not None else "unknown")
        # Optional radius
        radii.append(getattr(track, "radius", None))

    if len(xyxy_tracks) == 0:
        return sv.Detections.empty()

    # Supervision supports class_id arbitrary dtype; keep as numpy array
    dets = sv.Detections(
        xyxy=np.asarray(xyxy_tracks, dtype=np.float32),
        class_id=np.asarray(class_ids, dtype=object),
    )
    dets.tracker_id = np.asarray(tracker_ids, dtype=int)
    # Attach radius back into data if any non-None present
    if any(r is not None for r in radii):
        dets.data = {**getattr(dets, 'data', {}), "radius": np.asarray(radii, dtype=object)}
    return dets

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
