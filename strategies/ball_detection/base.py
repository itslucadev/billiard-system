# modules/ball_detection/base.py
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from models.ball import Ball


class BallDetectionStrategy(ABC):
    """Base interface for ball detection algorithms."""

    @abstractmethod
    def detect(
        self,
        current_frame: np.ndarray,
        reference_frame: np.ndarray,
        last_frame: np.ndarray,
    ) -> List[Ball]:
        """Detect balls and return a list of Ball objects."""
        pass
