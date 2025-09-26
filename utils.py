"""
Utility functions for pool table and ball detection
"""

import logging
import pickle
from typing import List, Tuple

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


logger = logging.getLogger("UTILS")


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
    confidences = []
    radii = []

    for cx, cy, radius in detected_balls:
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = int(cx + radius)
        y2 = int(cy + radius)

        xyxy.append([x1, y1, x2, y2])
        confidences.append(1.0)
        radii.append(radius)

    detections = sv.Detections(
        xyxy=np.array(xyxy),
        confidence=np.array(confidences),
        data={"radius": np.array(radii)},
    )

    logger.debug(f"Converted to Supervision Detections: {detections}")

    return detections


def generate_labels(detections: sv.Detections) -> List[str]:
    labels = []
    for i in range(len(detections)):
        labels.append(
            f"#{detections.tracker_id[i] if detections.tracker_id is not None else 'NO ID'}"
        )
    return labels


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
