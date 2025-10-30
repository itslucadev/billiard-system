import logging
from collections import defaultdict, deque
from typing import Deque, Dict, List

from models import Ball

logger = logging.getLogger("TRACKER_STATE")


class TrackerState:
    def __init__(self):
        self.balls_history: Deque[List[Ball]] = deque(maxlen=15)

    def update(self, balls: List[Ball]):
        self.balls_history.append(balls)

    def get_history(self) -> List[List[Ball]]:
        return list(self.balls_history)

    def get_history_by_id(self) -> Dict[int, List[Ball]]:
        history = defaultdict(list)
        [
            history[ball.tracker_id].append(ball)
            for frame in self.balls_history
            for ball in frame
            if ball.tracker_id is not None
        ]
        return dict(history)
