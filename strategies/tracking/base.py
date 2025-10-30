# modules/tracking/base.py
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from models import Ball
from modules import TrackerState


class TrackingStrategy(ABC):
    @abstractmethod
    def update(
        self, balls: List[Ball], frame: np.ndarray, tracker: TrackerState
    ) -> List[Ball]:
        pass
