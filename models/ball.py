from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import supervision as sv


@dataclass
class Ball:
    x: int
    y: int
    radius: int
    confidence: Optional[float] = None
    class_id: Optional[int] = None
    tracker_id: Optional[int] = None
    color: Optional[tuple[int, int, int]] = None  # Optional for annotation
    direction: Optional[np.ndarray] = None
    velocity: Optional[np.ndarray] = None
    acceleration: Optional[np.ndarray] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure all numeric values are plain floats, not numpy arrays."""
        self.x = float(np.squeeze(self.x))
        self.y = float(np.squeeze(self.y))
        self.radius = float(np.squeeze(self.radius))

        if self.confidence is not None:
            self.confidence = float(np.squeeze(self.confidence))
        if self.direction is not None:
            self.direction = np.array(self.direction, dtype=float).reshape(
                2,
            )
        if self.velocity is not None:
            self.velocity = np.array(self.velocity, dtype=float).reshape(())
        if self.acceleration is not None:
            self.acceleration = np.array(self.acceleration, dtype=float).reshape(())

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=int)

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

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a dict (useful for logging or JSON export)."""
        return {
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
            "confidence": self.confidence,
            "class_id": self.class_id,
            "tracker_id": self.tracker_id,
            "direction": self.direction,
            "velocity": self.velocity,
            "acceleration": self.acceleration,
            "extra": self.extra,
        }

    def update_tracker_id(self, tracker_id: int):
        self.tracker_id = tracker_id

    def distance_to(self, other: "Ball") -> float:
        """Euclidean distance to another ball."""
        return float(np.linalg.norm(self.center - other.center))

    def __repr__(self):
        return f"Ball(x={self.x}, y={self.y}, r={self.radius}, tracker_id={self.tracker_id})\n\n"

    @staticmethod
    def empty() -> List["Ball"]:
        return []

    @staticmethod
    def merge(balls: List[List["Ball"]]) -> List["Ball"]:
        return [ball for sublist in balls for ball in sublist]

    @staticmethod
    def to_supervision_detections(balls: List["Ball"]) -> sv.Detections:
        if not balls:
            return sv.Detections(
                xyxy=np.empty((0, 4), dtype=int),
                confidence=np.empty((0,), dtype=float),
                data={
                    "radius": np.empty((0,), dtype=float),
                    "direction": np.empty((0, 2), dtype=float),
                    "velocity": np.empty((0,), dtype=float),
                    "acceleration": np.empty((0,), dtype=float),
                    "jerk": np.empty((0,), dtype=float),
                    "state": np.empty((0,), dtype=str),
                },
                class_id=np.empty((0,), dtype=int),
                tracker_id=np.empty((0,), dtype=int),
            )

        xyxy = np.stack([ball.xyxy for ball in balls], axis=0).astype(int)

        confidence = np.array(
            [ball.confidence if ball.confidence is not None else 1.0 for ball in balls],
            dtype=float,
        )

        radius = np.array([ball.radius for ball in balls], dtype=float)

        direction = np.stack(
            [
                (
                    ball.direction
                    if ball.direction is not None
                    else np.array([np.nan, np.nan])
                )
                for ball in balls
            ],
            axis=0,
        ).astype(float)

        velocity = np.array(
            [
                float(ball.velocity) if ball.velocity is not None else np.nan
                for ball in balls
            ],
            dtype=float,
        )

        acceleration = np.array(
            [
                float(ball.acceleration) if ball.acceleration is not None else np.nan
                for ball in balls
            ],
            dtype=float,
        )

        jerk = np.array(
            [float(ball.extra.get("jerk", np.nan)) for ball in balls],
            dtype=float,
        )

        # include state if available (stationary/moving)
        state = np.array(
            [
                ball.extra.get("state", getattr(ball, "state", "unknown"))
                for ball in balls
            ],
            dtype=str,
        )

        class_id = np.array(
            [(-1 if ball.class_id is None else ball.class_id) for ball in balls],
            dtype=int,
        )

        tracker_id = np.array(
            [(-1 if ball.tracker_id is None else ball.tracker_id) for ball in balls],
            dtype=int,
        )

        return sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            data={
                "radius": radius,
                "direction": direction,
                "velocity": velocity,
                "acceleration": acceleration,
                "jerk": jerk,
                "state": state,
            },
            class_id=class_id,
            tracker_id=tracker_id,
        )
