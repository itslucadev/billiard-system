import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import cv2 as cv
import numpy as np
from skimage.filters import threshold_otsu

from models import Ball

from .base import BallDetectionStrategy

logger = logging.getLogger("BALL_DETECTION")


class DownsamplingStrategy:
    """
    Defines how to downsample and rescale coordinates.
    Keeps detection independent of scaling logic.
    """

    def __init__(self, enabled: bool = False, factor: int = 2):
        self.enabled = enabled
        self.factor = factor

    def downsample(self, frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return frame
        return cv.pyrDown(frame)

    def scale_value(self, value: float) -> float:
        return value * self.factor if self.enabled else value


class OpenCVBallDetectionStrategy(BallDetectionStrategy):
    """
    OpenCV-based multi-method ball detection strategy.
    Works with a dynamic reference frame (passed from stage).
    """

    def __init__(self, downsampling: Optional[DownsamplingStrategy] = None):
        self.downsampling = downsampling or DownsamplingStrategy(False)

    def _merge_duplicates(self, balls: List[Ball], dist_thresh: int) -> List[Ball]:
        merged = []
        used = [False] * len(balls)
        for i, b1 in enumerate(balls):
            if used[i]:
                continue
            group = [b1]
            for j, b2 in enumerate(balls[i + 1 :], start=i + 1):
                if np.hypot(b1.x - b2.x, b1.y - b2.y) < dist_thresh:
                    group.append(b2)
                    used[j] = True
            avg_x = int(np.mean([b.x for b in group]))
            avg_y = int(np.mean([b.y for b in group]))
            avg_r = int(np.mean([b.radius for b in group]))
            merged.append(Ball(x=avg_x, y=avg_y, radius=avg_r))
        return merged

    def _process_contour(
        self,
        contour: np.ndarray,
        diff_gray_roi: np.ndarray,
        roi_offset: int,
        scale_factor: float,
        min_area: int,
        min_radius: float,
        max_radius: float,
        min_dist: int,
    ) -> List[Ball]:
        balls: List[Ball] = []
        area = cv.contourArea(contour)
        if area < min_area:
            return balls

        x, y, w, h = cv.boundingRect(contour)
        # Optional
        # if x <= 0 or y <= 0 or (x + w) >= roi_w or (y + h) >= roi_h:
        #     continue

        # --- 1️⃣ minEnclosingCircle ---
        (cx, cy), radius = cv.minEnclosingCircle(contour)
        circle_area = np.pi * radius**2
        if (
            abs(area - circle_area) / circle_area < 0.3
            and min_radius <= radius <= max_radius
        ):
            balls.append(
                Ball(
                    x=int((cx + roi_offset) * scale_factor),
                    y=int((cy + roi_offset) * scale_factor),
                    radius=int(radius * scale_factor),
                )
            )
            return balls

        # --- 2️⃣ Ellipse fit fallback ---
        if len(contour) >= 5:
            try:
                ellipse = cv.fitEllipse(contour)
                (ex, ey), (major, minor), _ = ellipse
                ellipse_area = np.pi * (major / 2) * (minor / 2)
                ellipse_threshold = 500 if self.downsampling.enabled else 1000
                if abs(area - ellipse_area) < ellipse_threshold:
                    aspect_ratio = max(major, minor) / min(major, minor)
                    if aspect_ratio <= 2.0:
                        equiv_radius = np.sqrt(area / np.pi)
                        balls.append(
                            Ball(
                                x=int((ex + roi_offset) * scale_factor),
                                y=int((ey + roi_offset) * scale_factor),
                                radius=int(equiv_radius * scale_factor),
                            )
                        )
                        return balls
            except cv.error:
                pass

        # --- 3️⃣ Hough fallback ---
        roi_gray = diff_gray_roi[y : y + h, x : x + w]
        if roi_gray.size == 0:
            return balls

        roi_circles = cv.HoughCircles(
            roi_gray,
            cv.HOUGH_GRADIENT,
            dp=2,
            minDist=min_dist,
            param1=30,
            param2=40,
            minRadius=min_radius,
            maxRadius=max_radius,
        )

        if roi_circles is not None:
            roi_circles = np.round(roi_circles[0, :]).astype("int")
            for hx, hy, hr in roi_circles:
                global_x = hx + x + roi_offset
                global_y = hy + y + roi_offset
                balls.append(
                    Ball(
                        x=int(global_x * scale_factor),
                        y=int(global_y * scale_factor),
                        radius=int(hr * scale_factor),
                    )
                )

        return balls

    # ------------------------------------------------------------------
    def detect(
        self,
        current_frame: np.ndarray,
        reference_frame: np.ndarray,
    ) -> List[Ball]:
        scale_factor = self.downsampling.scale_value(1)

        reference = self.downsampling.downsample(reference_frame)
        current = self.downsampling.downsample(current_frame)

        min_dist = 30 if self.downsampling.enabled else 60
        min_radius = 15 if self.downsampling.enabled else 39
        max_radius = 30 if self.downsampling.enabled else 45
        min_area = 750 if self.downsampling.enabled else 3000

        diff = cv.absdiff(reference, current)
        diff_gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)

        cv.imshow("Diff", diff)
        # cv.imwrite("diff.png", diff)

        roi_offset = 30
        h, w = diff_gray.shape[:2]
        diff_gray_roi = diff_gray[
            roi_offset : h - roi_offset, roi_offset : w - roi_offset
        ]

        blurred = cv.GaussianBlur(diff_gray_roi, (5, 5), 1.5)

        thresh_otsu_val = threshold_otsu(blurred)
        thresh = (blurred > thresh_otsu_val).astype(np.uint8) * 255

        cv.imshow("Thresh Otsu", thresh)

        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))

        thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel, iterations=2)
        thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel, iterations=1)

        cv.imshow("Thresh after morph", thresh)
        # cv.imwrite("threshold.png", thresh)

        cv.imshow("Thresh", thresh)

        contours, _ = cv.findContours(thresh, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
        balls: List[Ball] = []

        roi_h, roi_w = diff_gray_roi.shape[:2]

        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(
                    self._process_contour,
                    contour,
                    diff_gray_roi,
                    roi_offset,
                    scale_factor,
                    min_area,
                    min_radius,
                    max_radius,
                    min_dist,
                )
                for contour in contours
            ]

            for future in as_completed(futures):
                contour_balls = future.result()
                balls.extend(contour_balls)

        # copy_frame = current_frame.copy()
        # for ball in balls:
        #     cv.circle(
        #         copy_frame, (int(ball.x), int(ball.y)), int(ball.radius), (0, 255, 0), 2
        #     )
        # cv.imshow("Ball Detection Results", copy_frame)

        return self._merge_duplicates(balls, dist_thresh=min_dist)
