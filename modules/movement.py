import logging
from typing import List, Optional

import numpy as np

from models import Ball

logger = logging.getLogger("MOVEMENT")


class Movement:
    @staticmethod
    def compute_movement(
        balls: List[Ball], balls_history: List[List[Ball]]
    ) -> List[Ball]:
        """
        Compute direction, velocity, and acceleration for all balls
        based on their current and historical positions.

        Args:
            balls: Current list of Ball objects.
            balls_history: History of previous Ball lists (oldest → newest).
        """
        if not balls_history or len(balls_history) < 2:
            logger.info("No history provided — skipping movement computation.")
            return balls

        prev_balls = balls_history[-2]

        for ball in balls:
            prev_ball = next(
                (b for b in prev_balls if b.tracker_id == ball.tracker_id), None
            )
            if prev_ball is None:
                logger.debug(f"No previous data for Ball {ball.tracker_id}, skipping.")
                continue

            ball.direction = Movement._compute_direction(prev_ball, ball)
            ball.velocity = Movement._compute_velocity(prev_ball, ball)
            ball.acceleration = Movement._compute_acceleration(
                prev_ball, ball, balls_history
            )

            logger.debug(
                f"Ball {ball.tracker_id}: vel={ball.velocity:.3f}, "
                f"acc={ball.acceleration if ball.acceleration else 0:.3f}, "
                f"dir={ball.direction}"
            )

        return balls

    # ---------------- Internal functions ---------------- #

    @staticmethod
    def _compute_direction(prev_ball: Ball, curr_ball: Ball) -> Optional[np.ndarray]:
        """Compute normalized direction vector."""
        dx = curr_ball.x - prev_ball.x
        dy = curr_ball.y - prev_ball.y
        vector = np.array([dx, dy])
        norm = np.linalg.norm(vector)
        direction = vector / norm if norm > 0 else None
        logger.debug(f"Ball {curr_ball.tracker_id}: direction={direction}")
        return direction

    @staticmethod
    def _compute_velocity(prev_ball: Ball, curr_ball: Ball) -> float:
        """Compute velocity magnitude (distance per frame)."""
        dx = curr_ball.x - prev_ball.x
        dy = curr_ball.y - prev_ball.y
        velocity = float(np.sqrt(dx**2 + dy**2))
        logger.debug(f"Ball {curr_ball.tracker_id}: velocity={velocity}")
        return velocity

    @staticmethod
    def _compute_acceleration(
        prev_ball: Ball, curr_ball: Ball, history: List[List[Ball]]
    ) -> Optional[float]:
        """Compute acceleration using velocity difference over last two frames."""
        if len(history) < 2:
            logger.debug(
                f"Ball {curr_ball.tracker_id}: insufficient history for acceleration."
            )
            return None

        older_balls = history[-2]
        older_ball = next(
            (b for b in older_balls if b.tracker_id == curr_ball.tracker_id), None
        )
        if older_ball is None:
            logger.debug(
                f"Ball {curr_ball.tracker_id}: no older data for acceleration."
            )
            return None

        v1 = Movement._compute_velocity(older_ball, prev_ball)
        v2 = Movement._compute_velocity(prev_ball, curr_ball)
        acceleration = v2 - v1
        logger.debug(f"Ball {curr_ball.tracker_id}: acceleration={acceleration}")
        return acceleration
