import logging
from typing import Dict, List, Optional, Tuple

import cv2 as cv
import numpy as np

from config import TableConfig
from utils import cloth_mask

logger = logging.getLogger("TABLE")


class Table:
    """Finds the table in an empty-table frame and maps frames to a top view.

    Two quadrilaterals are detected in the camera image:
    - outer: the outer edge of the cushions. The warp maps it to an axis-aligned
      rectangle, plus a margin so pocket mouths stay in the frame.
    - inner: the cushion noses, i.e. the playing surface. In warped coordinates
      it is ``play_area``; all game logic (cushion distance, exercise positions)
      is relative to it.
    """

    def __init__(self, empty_frame: np.ndarray):
        self.empty_frame = empty_frame
        self.mask: Optional[np.ndarray] = None
        self.outer_points: Optional[List[List[int]]] = None
        self.inner_points: Optional[List[List[int]]] = None
        # Contour points that supported each fitted edge (for debugging/visualisation)
        self.edge_support: Dict[str, List[np.ndarray]] = {"outer": [], "inner": []}

        self.warp_matrix: Optional[np.ndarray] = None
        self.frame_size: Optional[Tuple[int, int]] = None
        # Playing surface in warped coordinates (x0, y0, x1, y1)
        self.play_area: Optional[Tuple[float, float, float, float]] = None

        self.empty_warped_frame: Optional[np.ndarray] = None
        self.last_warped_frame: Optional[np.ndarray] = None

        self._detect()
        self._calculate_warp()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def is_ready(self) -> bool:
        return self.warp_matrix is not None and self.play_area is not None

    def warp_perspective(self, frame: np.ndarray) -> np.ndarray:
        if not self.is_ready():
            logger.error("Table not ready for warping.")
            return frame
        return cv.warpPerspective(frame, self.warp_matrix, self.frame_size)

    def play_size(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.play_area
        return x1 - x0, y1 - y0

    def percent_to_px(self, x: float, y: float) -> Tuple[float, float]:
        """Exercise coordinates (percent of the playing surface) to warped px."""
        x0, y0, _, _ = self.play_area
        w, h = self.play_size()
        return x0 + x / 100.0 * w, y0 + y / 100.0 * h

    def px_to_percent(self, x: float, y: float) -> Tuple[float, float]:
        x0, y0, _, _ = self.play_area
        w, h = self.play_size()
        return (x - x0) / w * 100.0, (y - y0) / h * 100.0

    def distance_to_edge(self, point: np.ndarray) -> float:
        """Distance from a warped point to the nearest cushion nose.

        Negative when the point lies beyond a cushion line (e.g. in a pocket mouth).
        """
        if self.play_area is None:
            logger.error("Play area not calculated.")
            return float("inf")
        x0, y0, x1, y1 = self.play_area
        px, py = float(point[0]), float(point[1])
        return min(px - x0, x1 - px, py - y0, y1 - py)

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def _detect(self):
        mask = cloth_mask(self.empty_frame)

        # Only open (no close): closing bridges the dark gap between cloth and
        # glossy rail reflections and glues them to the cloth. Opening also keeps
        # the cushion strips apart from the bed, separated by the nose shadow.
        size = TableConfig.MASK_OPEN_KERNEL
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size))
        self.mask = cv.morphologyEx(
            mask, cv.MORPH_OPEN, kernel, iterations=TableConfig.MASK_OPEN_ITERATIONS
        )

        count, labels, stats, _ = cv.connectedComponentsWithStats(self.mask)
        if count < 2:
            raise ValueError("No cloth found in empty-table frame.")

        bed = 1 + int(np.argmax(stats[1:, cv.CC_STAT_AREA]))
        bx, by, bw, bh = stats[bed, :4]
        reach = TableConfig.CUSHION_SEARCH_DISTANCE

        cushions = [
            i
            for i in range(1, count)
            if i != bed
            and stats[i, cv.CC_STAT_AREA] >= TableConfig.MIN_CUSHION_AREA
            and stats[i, 0] > bx - reach
            and stats[i, 1] > by - reach
            and stats[i, 0] + stats[i, 2] < bx + bw + reach
            and stats[i, 1] + stats[i, 3] < by + bh + reach
        ]
        if len(cushions) != 6:
            logger.warning(f"Expected 6 cushion strips, found {len(cushions)}.")

        bed_mask = (labels == bed).astype(np.uint8) * 255
        outer_mask = np.isin(labels, [bed, *cushions]).astype(np.uint8) * 255
        size = TableConfig.OUTER_CLOSE_KERNEL
        outer_mask = cv.morphologyEx(
            outer_mask,
            cv.MORPH_CLOSE,
            cv.getStructuringElement(cv.MORPH_ELLIPSE, (size, size)),
        )

        self.inner_points = self._fit_quadrilateral(bed_mask, "inner")
        self.outer_points = self._fit_quadrilateral(outer_mask, "outer")

    def _fit_quadrilateral(self, mask: np.ndarray, name: str) -> List[List[int]]:
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv.contourArea)
        approx = cv.approxPolyDP(contour, 0.01 * cv.arcLength(contour, True), True)
        hull = cv.convexHull(approx).squeeze()

        lines = []
        for rough in self._find_longest_edges(hull):
            line, support = self._refine_edge(rough, contour)
            lines.append(line)
            self.edge_support[name].append(support)
        return self.find_intersections(lines)

    def _calculate_warp(self):
        outer = np.array(self.outer_points, dtype=np.float32)
        width = int(outer[:, 0].max() - outer[:, 0].min())
        height = int(outer[:, 1].max() - outer[:, 1].min())
        m = TableConfig.FRAME_MARGIN

        dst = np.array(
            [
                [m, m],
                [m + width - 1, m],
                [m + width - 1, m + height - 1],
                [m, m + height - 1],
            ],
            dtype=np.float32,
        )
        self.warp_matrix = cv.getPerspectiveTransform(outer, dst)
        self.frame_size = (width + 2 * m, height + 2 * m)

        inner = cv.perspectiveTransform(
            np.array(self.inner_points, dtype=np.float32).reshape(-1, 1, 2),
            self.warp_matrix,
        ).reshape(-1, 2)
        tl, tr, br, bl = inner
        self.play_area = (
            float((tl[0] + bl[0]) / 2),
            float((tl[1] + tr[1]) / 2),
            float((tr[0] + br[0]) / 2),
            float((bl[1] + br[1]) / 2),
        )
        self.empty_warped_frame = self.warp_perspective(self.empty_frame)

        x0, y0, x1, y1 = self.play_area
        logger.info(
            f"Warped frame {self.frame_size}, play area "
            f"({x0:.0f}, {y0:.0f}, {x1:.0f}, {y1:.0f}), "
            f"cushion widths l={x0 - m:.0f} t={y0 - m:.0f} "
            f"r={m + width - 1 - x1:.0f} b={m + height - 1 - y1:.0f} px"
        )

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    def _refine_edge(self, line, contour: np.ndarray):
        """Fit the edge line through all contour points along a rough hull edge.

        A hull edge is defined by just two hull vertices, so one bump in the mask
        tilts the whole edge. Fitting through every nearby contour point (twice,
        with a tighter band the second time) makes it robust to such outliers.
        """
        pts = contour.reshape(-1, 2).astype(np.float64)
        p1, p2 = (np.asarray(p, dtype=np.float64) for p in line)
        length = np.linalg.norm(p2 - p1)
        direction = (p2 - p1) / length
        origin = p1

        along = (pts - p1) @ direction
        margin = TableConfig.EDGE_FIT_END_MARGIN * length
        on_segment = (along > margin) & (along < length - margin)

        support = None
        for band in (TableConfig.EDGE_FIT_BAND, TableConfig.EDGE_FIT_TIGHT):
            normal = np.array([-direction[1], direction[0]])
            near = on_segment & (np.abs((pts - origin) @ normal) < band)
            if near.sum() < 20:
                break
            support = pts[near]
            vx, vy, x0, y0 = cv.fitLine(
                support.astype(np.float32), cv.DIST_HUBER, 0, 0.01, 0.01
            ).ravel()
            direction = np.array([vx, vy], dtype=np.float64)
            origin = np.array([x0, y0], dtype=np.float64)

        if support is None:
            logger.warning("Edge refinement failed, using rough hull edge.")
            return line, np.empty((0, 2))

        fitted = (
            (origin - direction * length).tolist(),
            (origin + direction * length).tolist(),
        )
        return fitted, support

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
            cross_product = vec_ref[0] * vec[1] - vec_ref[1] * vec[0]
            if abs(cross_product) < 1e-6:
                group1.append(line)
            else:
                group2.append(line)

        if not (len(group1) == 2 and len(group2) == 2):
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

        corners = []
        for line1 in group1:
            for line2 in group2:
                point = self._get_intersection(line1, line2)
                if point:
                    corners.append(point)

        corners = sorted(corners, key=lambda p: p[1])
        top_corners = sorted(corners[:2], key=lambda p: p[0])
        bottom_corners = sorted(corners[2:], key=lambda p: p[0], reverse=True)

        return top_corners + bottom_corners
