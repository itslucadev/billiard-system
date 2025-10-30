import logging
from typing import Dict, List, Tuple

import cv2 as cv
import numpy as np

from config import MovementConfig
from models.ball import Ball
from models.motion import Motion, MotionState

logger = logging.getLogger("MOTION_MANAGER")


class MotionManager:
    """
    Manages motion computation for all balls including Kalman filtering and state tracking.
    """

    def __init__(self):
        self.kalman_filters: Dict[int, cv.KalmanFilter] = {}
        self.dt = MovementConfig.DT
        self.v_on = MovementConfig.V_ON
        self.v_off = MovementConfig.V_OFF
        self.confirm_frames = MovementConfig.CONFIRM_FRAMES

        # Frames to boost Q factor for Kalman filter [tracker_id: frames]
        self.q_boost_frames: Dict[int, int] = {}

    def compute_motion_for_ball(self, ball: Ball, prev_balls: List[Ball]) -> Motion:
        """
        Compute motion for a single ball using Kalman filtering and state machine.

        Args:
            ball: Current ball state
            prev_balls: Previous ball states for this tracker_id

        Returns:
            Motion object with computed velocity, acceleration, and state
        """
        if not prev_balls:
            return Motion()

        motion = Motion()

        # Compute raw motion
        motion.raw_velocity, motion.raw_acceleration = self._compute_raw_motion(
            prev_balls, ball
        )

        # Compute smoothed motion using Kalman filter
        self.ensure_kalman_filter(ball.tracker_id, ball.center)
        kalman_filter = self.kalman_filters[ball.tracker_id]
        prev_motion = prev_balls[-1].motion

        (
            motion.velocity,
            motion.acceleration,
            motion.predicted_position,
            motion.predicted_velocity,
        ) = self._compute_smoothed_motion(kalman_filter, prev_motion, ball)

        # Update state machine
        prev_state = prev_motion.state if prev_motion else MotionState.STATIONARY
        prev_frames_in_state = prev_motion.frames_in_state if prev_motion else 0

        new_state, new_frames_in_state = self._update_state_machine(
            prev_state,
            prev_frames_in_state,
            motion.speed,
            ball.tracker_id,
        )

        motion.state = new_state
        motion.frames_in_state = new_frames_in_state

        return motion

    def _create_kalman_filter(self, pos: np.ndarray) -> cv.KalmanFilter:
        """Create a new Kalman filter for position tracking."""
        kf = cv.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, self.dt, 0], [0, 1, 0, self.dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = (
            np.eye(4, dtype=np.float32) * MovementConfig.PROCESS_NOISE_COV
        )
        kf.measurementNoiseCov = (
            np.eye(2, dtype=np.float32) * MovementConfig.MEASUREMENT_NOISE_COV
        )
        kf.statePost = np.array([pos[0], pos[1], 0, 0], dtype=np.float32)
        return kf

    def ensure_kalman_filter(self, tracker_id: int, pos: np.ndarray):
        """Ensure a Kalman filter exists for the given tracker_id."""
        if tracker_id not in self.kalman_filters:
            self.kalman_filters[tracker_id] = self._create_kalman_filter(pos)
            logger.debug(f"Created Kalman filter for ID {tracker_id}")

    def _compute_smoothed_motion(
        self,
        kf: cv.KalmanFilter,
        prev_motion: Motion,
        ball: Ball,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute smoothed motion using Kalman filter."""
        self.adjust_process_noise_cov_boost(ball.tracker_id, kf)
        _predicted = kf.predict()
        measurement = np.array([[np.float32(ball.x)], [np.float32(ball.y)]])
        corrected = kf.correct(measurement)

        pred_pos = _predicted[:2].flatten()
        pred_vel = _predicted[2:].flatten() / self.dt

        velocity_vector = corrected[2:].flatten() / self.dt

        if prev_motion.speed == 0:
            acceleration_vector = np.zeros(2)
        else:
            acceleration_vector = (velocity_vector - prev_motion.velocity) / self.dt

        logger.debug(
            f"Computed smoothed movement for ball {ball.tracker_id}: "
            f"VEL={np.linalg.norm(velocity_vector):.3f}, ACC={np.linalg.norm(acceleration_vector):.3f}"
        )

        return velocity_vector, acceleration_vector, pred_pos, pred_vel

    def _update_state_machine(
        self,
        prev_state: MotionState,
        frames_in_state: int,
        smoothed_speed: float,
        tracker_id: int,
    ) -> Tuple[MotionState, int]:
        """Update the motion state machine with hysteresis."""
        new_state = prev_state

        # Transition logic with hysteresis
        if prev_state == MotionState.STATIONARY and smoothed_speed > self.v_on:
            frames_in_state += 1
            if frames_in_state >= self.confirm_frames:
                new_state = MotionState.MOVING
                frames_in_state = 0
                logger.info(
                    f"Ball {tracker_id} state changed: STATIONARY -> MOVING (speed={smoothed_speed:.2f})"
                )
        elif prev_state == MotionState.MOVING and smoothed_speed < self.v_off:
            frames_in_state += 1
            if frames_in_state >= self.confirm_frames:
                new_state = MotionState.STATIONARY
                frames_in_state = 0
                logger.info(
                    f"Ball {tracker_id} state changed: MOVING -> STATIONARY (speed={smoothed_speed:.2f})"
                )
        else:
            # Stable state — increment counter
            frames_in_state += 1

        return new_state, frames_in_state

    def _compute_raw_motion(
        self, prev_balls: List[Ball], curr_ball: Ball
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute raw velocity and acceleration from ball positions."""
        velocity = self._compute_velocity(prev_balls[-1], curr_ball)
        if len(prev_balls) >= 2:
            acceleration = self._compute_acceleration(
                prev_balls[-2], prev_balls[-1], curr_ball
            )
        else:
            acceleration = np.zeros(2)

        logger.debug(
            f"Computed raw movement for ball {curr_ball.tracker_id}: VEL={np.linalg.norm(velocity):.3f}, ACC={np.linalg.norm(acceleration):.3f}",
        )

        return velocity, acceleration

    def _compute_velocity(self, prev_ball: Ball, curr_ball: Ball) -> np.ndarray:
        """Compute velocity between two ball positions."""
        dx = curr_ball.x - prev_ball.x
        dy = curr_ball.y - prev_ball.y
        return np.array([dx, dy]) / self.dt

    def _compute_acceleration(
        self, prev_prev_ball: Ball, prev_ball: Ball, curr_ball: Ball
    ) -> np.ndarray:
        """Compute acceleration from three consecutive ball positions."""
        v1 = self._compute_velocity(prev_prev_ball, prev_ball)
        v2 = self._compute_velocity(prev_ball, curr_ball)
        acceleration = (v2 - v1) / self.dt
        return acceleration

    def reset_kalman(self, tracker_id: int, pos: np.ndarray, vel_px_s: np.ndarray):
        """Soft reset Kalman filter after a confirmed hit."""

        if tracker_id not in self.kalman_filters:
            logger.warning(f"Tried to reset non-existent Kalman for ID {tracker_id}")
            return

        kf = self.kalman_filters[tracker_id]

        # Update state: position in px, velocity converted to px/frame
        kf.statePost[:2] = np.float32(pos)
        kf.statePost[2:] = np.float32(vel_px_s * self.dt)

        # 🟢 Soft reset: moderate uncertainty (no blow-up)
        kf.errorCovPost = np.diag([50.0, 50.0, 25.0, 25.0]).astype(np.float32)

        # 🟢 Activate Q boost for next 5 frames
        self.q_boost_frames[tracker_id] = 5

        logger.info(f"Soft-reset Kalman for ball {tracker_id} with Q boost (5 frames)")

    def adjust_process_noise_cov_boost(self, tracker_id: int, kf: cv.KalmanFilter):
        if tracker_id in self.q_boost_frames.keys():
            if self.q_boost_frames[tracker_id] > 0:
                kf.processNoiseCov = (
                    np.eye(4, dtype=np.float32)
                    * MovementConfig.PROCESS_NOISE_COV
                    * 10.0  # ⬅️ Q ×10 for stability
                )
                self.q_boost_frames[tracker_id] -= 1
            else:
                # restore normal Q after 5 frames
                kf.processNoiseCov = (
                    np.eye(4, dtype=np.float32) * MovementConfig.PROCESS_NOISE_COV
                )
                del self.q_boost_frames[tracker_id]
