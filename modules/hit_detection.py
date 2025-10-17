import logging
from typing import List

from models import Ball

from .kalman_manager import KalmanManager

logger = logging.getLogger("HIT_DETECTION")


class HitDetection:
    """Handles motion analysis and later collision (hit) detection."""

    def __init__(self):
        self.kalman_manager = KalmanManager()

    def update_motion(self, balls: List[Ball]):
        """Updates all ball motion data using the Kalman manager."""
        if not balls:
            logger.debug("No balls to update in this frame.")
            return
        self.kalman_manager.update_for_frame(balls)
        logger.debug(f"Updated motion for {len(balls)} balls.")
