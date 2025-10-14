import logging
from typing import Optional, Tuple

import cv2 as cv
import numpy as np

from utils import find_dominant_hsv, get_undistorted_remapped_frame

logger = logging.getLogger("TABLE")


class Table:
    """
    Handle the geometry of the table
    Empty frame needed to initialize the table geometry
    """

    def __init__(self, empty_frame: np.ndarray):
        self.mask: Optional[np.ndarray] = None
        self.table_contour: Optional[np.ndarray] = None
        self.table_hull: Optional[np.ndarray] = None
        self.table_points: Optional[np.ndarray] = None

        self.empty_frame = get_undistorted_remapped_frame(empty_frame)
        self.empty_cropped_frame: Optional[np.ndarray] = None
        self.last_cropped_frame: Optional[np.ndarray] = None

        self.initialize_from_frame()

    def initialize_from_frame(self):
        hsv = cv.cvtColor(self.empty_frame, cv.COLOR_BGR2HSV)
        h, s, v = map(int, find_dominant_hsv(hsv))

        # Threshold based on dominant HSV values
        if s < 40:
            lower = np.array([0, 0, max(v - 40, 0)])
            upper = np.array([179, 60, min(v + 40, 255)])
        else:
            lower = np.array([max(h - 15, 0), max(s - 60, 0), max(v - 60, 0)])
            upper = np.array([min(h + 15, 179), min(s + 60, 255), min(v + 60, 255)])

        self.mask = cv.inRange(hsv, lower, upper)

        # Refine mask
        mask = cv.erode(self.mask, np.ones((5, 5), np.uint8), iterations=1)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (101, 101))
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if not contours:
            logger.warning("No contours found for table.")
            return

        self.table_contour = max(contours, key=cv.contourArea)
        peri = cv.arcLength(self.table_contour, True)
        approx = cv.approxPolyDP(self.table_contour, 0.0055 * peri, True)
        self.table_hull = cv.convexHull(approx)
        self._calculate_table_points()

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def is_ready(self) -> bool:
        return self.table_points is not None

    def crop_to_table(self, frame: np.ndarray) -> np.ndarray:
        """Crop frame to the region defined by table_points."""
        assert self.is_ready(), "Table not ready."
        x_coords = [pt[0] for pt in self.table_points]
        y_coords = [pt[1] for pt in self.table_points]
        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))
        return frame[y_min:y_max, x_min:x_max]

    def get_table_bounds(self) -> Optional[Tuple[int, int]]:
        """Get cropped table width and height."""
        if not self.is_ready():
            return None
        x_coords = [pt[0] for pt in self.table_points]
        y_coords = [pt[1] for pt in self.table_points]
        width = int(max(x_coords) - min(x_coords))
        height = int(max(y_coords) - min(y_coords))
        return (width, height)

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------
    def _calculate_table_points(self):
        if self.table_hull is None or not self.table_hull.any():
            return
        hull_points = self.table_hull.squeeze()
        edge_lengths = [
            (
                i,
                np.linalg.norm(
                    np.array(hull_points[(i + 1) % len(hull_points)])
                    - np.array(hull_points[i])
                ),
            )
            for i in range(len(hull_points))
        ]
        edge_lengths.sort(key=lambda x: float(x[1]))
        corner_indices = [i for i, _ in edge_lengths[:4]]

        # Midpoints
        midpoints = []
        for idx in corner_indices:
            p1 = np.array(hull_points[idx])
            p2 = np.array(hull_points[(idx + 1) % len(hull_points)])
            midpoints.append((p1 + p2) / 2)

        # Sort clockwise
        pts = np.array(midpoints)
        centroid = np.mean(pts, axis=0)
        pts = sorted(
            pts, key=lambda p: np.arctan2(p[1] - centroid[1], p[0] - centroid[0])
        )
        pts = np.array(pts, dtype="float32")

        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        ordered = np.zeros((4, 2), dtype="float32")
        ordered[0] = pts[np.argmin(s)]  # top-left
        ordered[2] = pts[np.argmax(s)]  # bottom-right
        ordered[1] = pts[np.argmin(diff)]  # top-right
        ordered[3] = pts[np.argmax(diff)]  # bottom-left

        self.table_points = ordered
