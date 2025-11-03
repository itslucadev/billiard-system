import logging
from typing import List, Optional, Tuple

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
        self.warp_matrix: Optional[np.ndarray] = None

        self.empty_frame = get_undistorted_remapped_frame(empty_frame)
        self.empty_warped_frame: Optional[np.ndarray] = None
        self.last_warped_frame: Optional[np.ndarray] = None

        self._initialize_from_frame()
        self._calculate_table_points()
        self._calculate_warp_matrix()

    def _initialize_from_frame(self):
        hsv = cv.cvtColor(self.empty_frame, cv.COLOR_BGR2HSV)
        h, s, v = map(int, find_dominant_hsv(hsv))

        # Threshold based on dominant HSV values
        lower = np.array([max(h - 40, 0), max(s - 20, 0), max(v - 50, 0)])
        upper = np.array([min(h + 40, 179), min(s + 20, 255), min(v + 50, 255)])

        self.mask = cv.inRange(hsv, lower, upper)

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25))
        self.mask = cv.morphologyEx(self.mask, cv.MORPH_CLOSE, kernel, iterations=5)
        self.mask = cv.morphologyEx(self.mask, cv.MORPH_OPEN, kernel, iterations=5)

        contours, _ = cv.findContours(
            self.mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            logger.warning("No contours found for table.")
            return

        self.table_contour = max(contours, key=cv.contourArea)

        peri = cv.arcLength(self.table_contour, True)
        approx = cv.approxPolyDP(self.table_contour, 0.01 * peri, True)
        self.table_hull = cv.convexHull(approx)

    def _calculate_warp_matrix(self):
        if self.table_points is None:
            logger.error("Table points not calculated.")
            return

        bounds = self.get_table_bounds()
        if bounds is None:
            logger.error("Table bounds could not be computed.")
            return
        width, height = bounds

        dst = np.array(
            [
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ],
            dtype=np.float32,
        )
        src = np.array(self.table_points, dtype=np.float32)
        self.warp_matrix = cv.getPerspectiveTransform(src, dst)

    def warp_perspective(self, frame: np.ndarray) -> np.ndarray:
        """Applies a perspective transform to an image given four points."""
        if not self.is_ready():
            logger.error("Table not ready for warping.")
            return frame

        width, height = self.get_table_bounds()
        warped = cv.warpPerspective(frame, self.warp_matrix, (width, height))

        return warped

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------
    def is_ready(self) -> bool:
        return self.table_points is not None and self.warp_matrix is not None

    def get_table_bounds(self) -> Optional[Tuple[int, int]]:
        """Get table width and height."""
        if self.table_points is None:
            logger.error("Table points not calculated.")
            return None

        x_coords = [pt[0] for pt in self.table_points]
        y_coords = [pt[1] for pt in self.table_points]
        width = int(max(x_coords) - min(x_coords))
        height = int(max(y_coords) - min(y_coords))
        return (width, height)

    def distance_to_edge(self, point: np.ndarray) -> float:
        """Calculate minimum distance from a point to the frame edge."""
        bounds = self.get_table_bounds()
        if bounds is None:
            logger.error("Table bounds not calculated.")
            return float("inf")

        width, height = bounds
        px, py = float(point[0]), float(point[1])

        dist_to_left = px
        dist_to_right = width - px
        dist_to_top = py
        dist_to_bottom = height - py

        return min(dist_to_left, dist_to_right, dist_to_top, dist_to_bottom)

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    def _calculate_table_points(self):
        if self.table_hull is None or not self.table_hull.any():
            return
        hull_points = self.table_hull.squeeze()
        lines = self._find_longest_edges(hull_points)

        self.table_points = self.find_intersections(lines)

    def _find_longest_edges(
        self, hull_points: np.ndarray
    ) -> List[Tuple[List[int], List[int]]]:
        if len(hull_points) < 2:
            return []

        rolled = np.roll(hull_points, -1, axis=0)
        edges_with_lengths = [
            (np.linalg.norm(p1 - p2), p1.tolist(), p2.tolist())
            for p1, p2 in zip(hull_points, rolled)
        ]

        sorted_edges = sorted(
            edges_with_lengths, key=lambda item: item[0], reverse=True
        )

        edges = [(p1, p2) for _, p1, p2 in sorted_edges]
        return edges[:4]

    def _get_intersection(self, line1, line2):
        """Helper function to calculate the intersection of two lines."""
        p1, p2 = line1
        p3, p4 = line2
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if den == 0:
            return None  # Lines are parallel

        t_num = (x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)
        t = t_num / den

        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)

        return [int(round(px)), int(round(py))]

    def find_intersections(self, lines):
        if len(lines) != 4:
            raise ValueError("This function requires exactly four lines.")

        # 1. Classify lines into two groups based on orientation 🧠
        group1 = []
        group2 = []

        # Use the first line as a reference
        ref_line = lines[0]
        p1_ref, p2_ref = ref_line
        vec_ref = (p2_ref[0] - p1_ref[0], p2_ref[1] - p1_ref[1])
        group1.append(ref_line)

        for line in lines[1:]:
            p1, p2 = line
            vec = (p2[0] - p1[0], p2[1] - p1[1])
            # Check for parallelism using the 2D cross-product
            # Parallel vectors have a cross-product of (or close to) zero
            cross_product = vec_ref[0] * vec[1] - vec_ref[1] * vec[0]
            if abs(cross_product) < 1e-6:  # A tolerance for near-parallel lines
                group1.append(line)
            else:
                group2.append(line)

        # Sanity check to ensure the lines formed two pairs
        if not (len(group1) == 2 and len(group2) == 2):
            # Fallback to a simpler, more robust classification for skewed shapes
            group1, group2 = [], []
            for line in lines:
                p1, p2 = line
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                if abs(dx) > abs(dy):  # More horizontal
                    group1.append(line)
                else:  # More vertical
                    group2.append(line)
            if not (len(group1) == 2 and len(group2) == 2):
                raise ValueError(
                    "Lines do not form two distinct pairs of a quadrilateral."
                )

        # 2. Calculate the 4 intersections between the groups 📐
        corners = []
        for line1 in group1:
            for line2 in group2:
                point = self._get_intersection(line1, line2)
                if point:
                    corners.append(point)

        # 3. Sort corners for a consistent order: TL, TR, BR, BL
        corners = sorted(corners, key=lambda p: p[1])
        top_corners = sorted(corners[:2], key=lambda p: p[0])
        bottom_corners = sorted(corners[2:], key=lambda p: p[0], reverse=True)

        return top_corners + bottom_corners
