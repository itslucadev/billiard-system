import cv2
import numpy as np
import logging
from typing import Dict, List
from .motion_state import BallMotionState
from models import Ball

logger = logging.getLogger("HIT_DETECTION")


class KalmanManager:
    def __init__(self, dt: float = 1 / 60):
        self.filters: Dict[int, cv2.KalmanFilter] = {}
        self.motions: Dict[int, BallMotionState] = {}
        self.dt = dt
        self.v_on = 7
        self.v_off = 4
        self.confirm_frames = 3

    # -----------------------------
    # Kalman initialization
    # -----------------------------
    def _create_filter(self, pos: np.ndarray) -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, self.dt, 0], [0, 1, 0, self.dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
        kf.statePost = np.array([pos[0], pos[1], 0, 0], dtype=np.float32)
        return kf

    def ensure_filter(self, tracker_id: int, pos: np.ndarray):
        if tracker_id not in self.filters:
            self.filters[tracker_id] = self._create_filter(pos)
            self.motions[tracker_id] = BallMotionState(pos)
            logger.debug(f"Created Kalman filter for ID {tracker_id}")

    # -----------------------------
    # Main update per frame
    # -----------------------------
    def update_for_frame(self, balls: List[Ball]):
        for ball in balls:
            if ball.tracker_id is None:
                continue

            self.ensure_filter(ball.tracker_id, ball.center)
            kf = self.filters[ball.tracker_id]
            motion = self.motions[ball.tracker_id]

            # Predict
            predicted = kf.predict()
            pred_pos = predicted[:2]

            # Correct
            measurement = np.array([[np.float32(ball.x)], [np.float32(ball.y)]])
            corrected = kf.correct(measurement)
            pos_filt = corrected[:2].flatten()
            vel_filt = corrected[2:].flatten()

            # Update motion state
            motion.update(
                pos_filt, vel_filt, self.dt, self.v_on, self.v_off, self.confirm_frames
            )

            # Write back to ball
            ball.velocity = motion.speed_smooth
            ball.direction = motion.direction
            ball.acceleration = motion.accel_mag
            ball.extra["state"] = motion.state

            logger.debug(
                f"Ball {ball.tracker_id}: |v|={motion.speed_smooth:.2f}, "
                f"|a|={motion.accel_mag:.2f}, state={motion.state}"
            )

        return balls
