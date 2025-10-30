from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import numpy as np


class HitType(Enum):
    """Type of physical hit or impact detected."""

    UNKNOWN = auto()
    SUDDEN_START = auto()  # Ball starts moving from rest (cue or ball impact)
    MOTION_CHANGE = auto()  # Sudden acceleration/direction change during motion
    BALL_COLLISION = auto()  # (future) Two moving balls collide
    CUSHION = auto()  # (future) Ball bounces off a cushion


@dataclass
class HitEvent:
    """Describes a detected hit event for a single ball in one frame."""

    frame: int
    ball_id: int
    position: np.ndarray  # (x, y) of the ball center
    type: HitType  # classification of the hit
    delta_speed: float  # change in speed vs previous frame
    delta_direction: float  # angle change (radians)
    acceleration: float  # acceleration magnitude
    related_ball_id: Optional[int] = None  # for ball–ball hits (future)

    def __repr__(self) -> str:
        return (
            f"<HitEvent(ball={self.ball_id}, type={self.type.name}, "
            f"Δv={self.delta_speed:.2f}, Δθ={np.degrees(self.delta_direction):.1f}°, "
            f"|a|={self.acceleration:.2f}, frame={self.frame})>"
        )
