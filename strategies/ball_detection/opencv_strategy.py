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

    def _compute_motion(
        self,
        cx_f: float,
        cy_f: float,
        flow_pc: Optional[np.ndarray],
        flow_rp: Optional[np.ndarray],
        scale: int,
        window_radius: int = 3,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if flow_pc is None or flow_rp is None:
            return None, None, None
        cx_i = int(round(cx_f))
        cy_i = int(round(cy_f))
        x1 = max(0, cx_i - window_radius)
        y1 = max(0, cy_i - window_radius)
        x2 = min(flow_pc.shape[1], cx_i + window_radius + 1)
        y2 = min(flow_pc.shape[0], cy_i + window_radius + 1)
        window_pc = flow_pc[y1:y2, x1:x2]
        window_rp = flow_rp[y1:y2, x1:x2]
        if window_pc.size == 0 or window_rp.size == 0:
            return None, None, None
        vx_vy_pc = window_pc.reshape(-1, 2).mean(axis=0)
        vx_vy_rp = window_rp.reshape(-1, 2).mean(axis=0)
        vx = float(vx_vy_pc[0] * scale)
        vy = float(vx_vy_pc[1] * scale)
        dvx = float((vx_vy_pc[0] - vx_vy_rp[0]) * scale)
        dvy = float((vx_vy_pc[1] - vx_vy_rp[1]) * scale)
        direction_tuple = np.array([vx, vy], dtype=float)
        velocity_value = np.array(np.hypot(vx, vy), dtype=float)
        acceleration_value = np.array(np.hypot(dvx, dvy), dtype=float)
        return direction_tuple, acceleration_value, velocity_value

    # ------------------------------------------------------------------
    def detect(
        self,
        current_frame: np.ndarray,
        reference_frame: np.ndarray,
        last_frame: np.ndarray,
    ) -> List[Ball]:
        """Detects balls based on difference between reference and current warped frames."""
        warped = self.downsampling.downsample(reference_frame)
        current = self.downsampling.downsample(current_frame)
        previous = (
            self.downsampling.downsample(last_frame) if last_frame is not None else None
        )
        scale_factor = self.downsampling.factor if self.downsampling.enabled else 1

        min_dist = 30 if self.downsampling.enabled else 60
        min_radius = 15 if self.downsampling.enabled else 39
        max_radius = 30 if self.downsampling.enabled else 45
        min_area = 750 if self.downsampling.enabled else 3000

        diff = cv.absdiff(warped, current)
        gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)
        current_gray_full = cv.cvtColor(current, cv.COLOR_BGR2GRAY)
        warped_gray_full = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)
        previous_gray_full = (
            cv.cvtColor(previous, cv.COLOR_BGR2GRAY) if previous is not None else None
        )
        blurred = cv.GaussianBlur(gray, (7, 7), 0)

        _, thresh = cv.threshold(blurred, 35, 255, cv.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)

        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)
        balls: List[Ball] = []

        flow_prev_to_curr = None
        flow_ref_to_prev = None
        if previous_gray_full is not None:
            flow_prev_to_curr = cv.calcOpticalFlowFarneback(
                previous_gray_full,
                current_gray_full,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )
            flow_ref_to_prev = cv.calcOpticalFlowFarneback(
                warped_gray_full,
                previous_gray_full,
                None,
                0.5,
                3,
                15,
                3,
                5,
                1.2,
                0,
            )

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
                direction_tuple, acceleration_value, velocity_value = (
                    self._compute_motion(
                        cx,
                        cy,
                        flow_prev_to_curr,
                        flow_ref_to_prev,
                        scale_factor,
                    )
                )
                balls.append(
                    Ball(
                        x=int(cx * scale_factor),
                        y=int(cy * scale_factor),
                        radius=int(radius * scale_factor),
                        direction=direction_tuple,
                        velocity=velocity_value,
                        acceleration=acceleration_value,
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
                            direction_tuple, acceleration_value, velocity_value = (
                                self._compute_motion(
                                    ex,
                                    ey,
                                    flow_prev_to_curr,
                                    flow_ref_to_prev,
                                    scale_factor,
                                )
                            )
                            balls.append(
                                Ball(
                                    x=int(ex * scale_factor),
                                    y=int(ey * scale_factor),
                                    radius=int(equiv_radius * scale_factor),
                                    direction=direction_tuple,
                                    velocity=velocity_value,
                                    acceleration=acceleration_value,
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
                    global_x = hx + x
                    global_y = hy + y
                    direction_tuple, acceleration_value, velocity_value = (
                        self._compute_motion(
                            float(global_x),
                            float(global_y),
                            flow_prev_to_curr,
                            flow_ref_to_prev,
                            scale_factor,
                        )
                    )
                    balls.append(
                        Ball(
                            x=int(global_x * scale_factor),
                            y=int(global_y * scale_factor),
                            radius=int(hr * scale_factor),
                            direction=direction_tuple,
                            velocity=velocity_value,
                            acceleration=acceleration_value,
                        )
                    )

        logger.debug(f"[OpenCVBallDetection] Found {len(balls)} balls.")
        return balls
