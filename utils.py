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

# Global variables to cache calibration data
_camera_matrix = None
_dist_coeffs = None
_new_camera_matrix = None
_mapx = None
_mapy = None
_roi = None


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
    detected_balls: List[Tuple[int, int, int]],
) -> sv.Detections:
    """Convert ball detections from (cx, cy, radius) tuples to supervision Detections format."""
    if not detected_balls:
        return sv.Detections.empty()

    xyxy = []
    confidence = []
    class_id = []
    radii = []

    for cx, cy, radius in detected_balls:
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = int(cx + radius)
        y2 = int(cy + radius)

        xyxy.append([x1, y1, x2, y2])
        confidence.append(1.0)
        class_id.append(0)
        radii.append(radius)

    return sv.Detections(
        xyxy=np.array(xyxy),
        class_id=np.array(class_id),
        confidence=np.array(confidence),
        data={"radius": np.array(radii)},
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


def find_dominant_color(image, n_clusters=3):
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
    dominant_hue = kmeans.cluster_centers_[dominant_idx][0]

    return dominant_hue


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
