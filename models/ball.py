from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import supervision as sv

from .motion import Motion, MotionState


@dataclass
class Ball:
    x: int
    y: int
    radius: int
    confidence: Optional[float] = None
    class_id: Optional[int] = None
    tracker_id: Optional[int] = None
    motion: Motion = field(default_factory=Motion)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure all numeric values are plain floats, not numpy arrays."""
        self.x = float(np.squeeze(self.x))
        self.y = float(np.squeeze(self.y))
        self.radius = float(np.squeeze(self.radius))

        if self.confidence:
            self.confidence = float(np.squeeze(self.confidence))

    def __hash__(self):
        return hash((self.x, self.y, self.radius, self.tracker_id, self.motion))

    def __repr__(self):
        return f"Ball {self.tracker_id}(\nx={self.x}, y={self.y}, r={self.radius}, {'Class ID: ' + str(self.class_id) if self.class_id else ''}, \n{self.motion}\n)"

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=int)

    @property
    def state(self) -> MotionState | None:
        return self.motion.state if self.motion else None

    @property
    def xyxy(self) -> np.ndarray:
        """Bounding box in [x1, y1, x2, y2] format (for SORT, supervision, etc.)"""
        return np.array(
            [
                self.x - self.radius,
                self.y - self.radius,
                self.x + self.radius,
                self.y + self.radius,
            ],
            dtype=int,
        )

    @staticmethod
    def empty() -> List["Ball"]:
        return []

    @staticmethod
    def merge(balls: List[List["Ball"]]) -> List["Ball"]:
        return [ball for sublist in balls for ball in sublist]

    @staticmethod
    def to_supervision_detections(balls: List["Ball"]) -> sv.Detections:
        if not balls:
            return sv.Detections.empty()

        return sv.Detections(
            xyxy=np.stack([ball.xyxy for ball in balls], axis=0),
            confidence=np.array(
                [ball.confidence or 1.0 for ball in balls], dtype=float
            ),
            class_id=np.array([ball.class_id or -1 for ball in balls], dtype=int),
            tracker_id=np.array([ball.tracker_id or -1 for ball in balls], dtype=int),
            data={
                "radius": np.array([ball.radius for ball in balls], dtype=float),
                "state": np.array([ball.motion.state for ball in balls], dtype=str),
                "evidence": np.array(
                    [ball.extra.get("evidence", "detection") for ball in balls],
                    dtype=str,
                ),
                "missed_frames": np.array(
                    [ball.extra.get("missed_frames", 0) for ball in balls],
                    dtype=int,
                ),
                "position_confidence": np.array(
                    [
                        ball.extra.get("position_confidence", 1.0)
                        for ball in balls
                    ],
                    dtype=float,
                ),
                "direction": np.array(
                    [ball.motion.direction for ball in balls], dtype=float
                ),
            },
        )
