from typing import List

import numpy as np

from models import Ball


class TrackerState:
    def __init__(self):
        self.max_history_size = 15
        self.balls_history: List[List[Ball]] = []

    def update(self, balls: List[Ball], frame: np.ndarray):
        if len(self.balls_history) >= self.max_history_size:
            self.balls_history.pop(0)
        self.balls_history.append(balls)

    def get_history(self) -> List[List[Ball]]:
        return self.balls_history
