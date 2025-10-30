import logging
from typing import Callable, Dict, List

import numpy as np

from config import HitDetectionConfig, MovementConfig
from models import Ball, HitEvent, HitType, MotionState

logger = logging.getLogger("HIT_DETECTOR")


class HitDetector:
    def __init__(self):
        self.a_thresh = HitDetectionConfig.A_THRESH
        self.v_thresh = HitDetectionConfig.V_THRESH
        self.theta_thresh = HitDetectionConfig.THETA_THRESH
        self.start_thresh = HitDetectionConfig.START_THRESH

    # ------------------------------------------------------------------
    def detect_hits(
        self,
        balls: List[Ball],
        history: Dict[int, List[Ball]],
        frame_num: int,
        reset_kalman: Callable[[int, np.ndarray, np.ndarray], None],
    ) -> List[HitEvent]:
        events: List[HitEvent] = []

        for ball in balls:
            if ball.tracker_id is None:
                continue

            ball_history = history.get(ball.tracker_id, [])
            if len(ball_history) == 0:
                continue

            prev_ball = ball_history[-1]
            curr_ball = ball

            prev_motion = prev_ball.motion
            curr_motion = curr_ball.motion

            # --- Skip if both states stationary ---
            if (
                prev_motion.state == MotionState.STATIONARY
                and curr_motion.state == MotionState.STATIONARY
            ):
                continue

            # =====================================================
            # 1️⃣ Compute prediction–measurement errors
            # =====================================================
            errors = curr_motion.compute_prediction_error(
                measured_pos=curr_ball.center,
                measured_vel=curr_motion.velocity,
            )
            pos_error = errors["pos_error"]
            vel_error = errors["vel_error"]

            # --- Adaptive position threshold ---
            travel_pf = curr_motion.speed * MovementConfig.DT
            pos_thresh = max(
                ball.radius * HitDetectionConfig.BASE_POS_FACTOR,
                HitDetectionConfig.NOISE_PX + HitDetectionConfig.K_TRAVEL * travel_pf,
            )

            # --- Adaptive velocity threshold ---
            vel_floor = HitDetectionConfig.BASE_VEL_THRESH
            vel_thresh = max(
                vel_floor,
                HitDetectionConfig.K_REL
                * np.linalg.norm(curr_motion.predicted_velocity),
            )

            if frame_num % 60 == 0:  # once per second
                logger.debug(
                    f"[HIT_STATS] frame={frame_num} | ball={ball.tracker_id} | "
                    f"pos_err={pos_error:.2f} | vel_err={vel_error:.2f} | "
                    f"pos_thresh={pos_thresh:.2f} | vel_thresh={vel_thresh:.2f}"
                )

            # =====================================================
            # 3️⃣ Classify hit type“
            # =====================================================
            # --- Sudden start ---
            if (
                prev_motion.state == MotionState.STATIONARY
                and curr_motion.state == MotionState.MOVING
                and (pos_error > pos_thresh or vel_error > vel_thresh)
            ):
                events.append(
                    HitEvent(
                        frame=frame_num,
                        ball_id=ball.tracker_id,
                        position=curr_ball.center,
                        type=HitType.SUDDEN_START,
                        delta_speed=vel_error,
                        delta_direction=0.0,
                        acceleration=curr_motion.acceleration_value,
                    )
                )
                logger.info(
                    f"[HIT] Sudden start | ID={ball.tracker_id} | pos_err={pos_error:.2f} | vel_err={vel_error:.2f}"
                )
                if reset_kalman:
                    reset_kalman(
                        ball.tracker_id, curr_ball.center, curr_motion.velocity
                    )
                continue

            # --- Motion-change hit ---
            if prev_motion.state == MotionState.MOVING and (
                pos_error > pos_thresh or vel_error > vel_thresh
            ):
                events.append(
                    HitEvent(
                        frame=frame_num,
                        ball_id=ball.tracker_id,
                        position=curr_ball.center,
                        type=HitType.MOTION_CHANGE,
                        delta_speed=vel_error,
                        delta_direction=0.0,
                        acceleration=curr_motion.acceleration_value,
                    )
                )
                logger.info(
                    f"[HIT] Motion change | ID={ball.tracker_id} | pos_err={pos_error:.2f} | vel_err={vel_error:.2f}"
                )
                if reset_kalman:
                    reset_kalman(
                        ball.tracker_id, curr_ball.center, curr_motion.velocity
                    )

        return events

    # ------------------------------------------------------------------
    def _angle_diff(self, d1: np.ndarray, d2: np.ndarray) -> float:
        """Safely compute angle difference between two direction vectors."""
        if np.allclose(d1, 0) or np.allclose(d2, 0):
            return 0.0  # stationary -> no direction change
        dot = np.clip(np.dot(d1, d2), -1.0, 1.0)
        return np.arccos(dot)
