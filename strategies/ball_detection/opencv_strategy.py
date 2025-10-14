import logging
from typing import List, Optional

import cv2 as cv
import numpy as np

from models.ball import Ball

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

    # ------------------------------------------------------------------
    def detect(
        self, current_frame: np.ndarray, reference_frame: np.ndarray
    ) -> List[Ball]:
        """Detects balls based on difference between reference and current warped frames."""
        if reference_frame is None:
            logger.warning("No reference frame provided to OpenCVBallDetection.")
            return []

        warped = self.downsampling.downsample(reference_frame)
        current = self.downsampling.downsample(current_frame)
        scale_factor = self.downsampling.factor if self.downsampling.enabled else 1

        min_dist = 30 if self.downsampling.enabled else 60
        min_radius = 15 if self.downsampling.enabled else 39
        max_radius = 30 if self.downsampling.enabled else 45
        min_area = 750 if self.downsampling.enabled else 3000

        diff = cv.absdiff(warped, current)
        gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)
        blurred = cv.GaussianBlur(gray, (7, 7), 0)

        _, thresh = cv.threshold(blurred, 35, 255, cv.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)

        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        balls: List[Ball] = []

        for contour in contours:
            area = cv.contourArea(contour)
            if area < min_area:
                continue

            x, y, w, h = cv.boundingRect(contour)
            height, width = current.shape[:2]
            if x <= 0 or y <= 0 or (x + w) >= width or (y + h) >= height:
                continue

            # --- 1️⃣ minEnclosingCircle ---
            (cx, cy), radius = cv.minEnclosingCircle(contour)
            circle_area = np.pi * radius**2
            if (
                abs(area - circle_area) / circle_area < 0.3
                and min_radius <= radius <= max_radius
            ):
                balls.append(
                    Ball(
                        x=int(cx * scale_factor),
                        y=int(cy * scale_factor),
                        radius=int(radius * scale_factor),
                    )
                )
                continue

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
                                    x=int(ex * scale_factor),
                                    y=int(ey * scale_factor),
                                    radius=int(equiv_radius * scale_factor),
                                )
                            )
                            continue
                except cv.error:
                    pass

            # --- 3️⃣ Hough fallback ---
            roi_gray = gray[y : y + h, x : x + w]
            if roi_gray.size == 0:
                continue

            balls_blur = cv.GaussianBlur(roi_gray, (9, 9), 1.5)
            roi_circles = cv.HoughCircles(
                balls_blur,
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
                    global_x = (hx + x) * scale_factor
                    global_y = (hy + y) * scale_factor
                    balls.append(
                        Ball(
                            x=int(global_x),
                            y=int(global_y),
                            radius=int(hr * scale_factor),
                        )
                    )

        logger.debug(f"[OpenCVBallDetection] Found {len(balls)} balls.")
        return balls
