from __future__ import annotations

import supervision as sv
from typing import Any
from sort import Sort


class SORTTracker:
    def __init__(self, **kwargs: Any):
        self.tracker = Sort(**kwargs)

    def update(self, detections: sv.Detections):
        return self.tracker.update(detections)
