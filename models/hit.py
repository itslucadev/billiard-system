from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional

import numpy as np


class HitType(Enum):
    """Type of physical hit or impact detected."""

    CUE_TO_BALL = auto()
    BALL_TO_BALL = auto()
    BALL_TO_CUSHION = auto()
    BALL_TO_POCKET = auto()


@dataclass
class HitEvent:
    """Describes a detected hit event for a single ball in one frame."""

    frame: int
    ball_id: int
    position: np.ndarray
    type: HitType
    delta_speed: float
    delta_direction: float
    acceleration: float
    related_ball_id: Optional[int] = None

    def __repr__(self) -> str:
        return (
            f"<HitEvent(ball={self.ball_id}, type={self.type.name}, "
            f"Δv={self.delta_speed:.2f}, Δθ={np.degrees(self.delta_direction):.1f}°, "
            f"|a|={self.acceleration:.2f}, frame={self.frame})>"
        )


@dataclass
class BallFrameData:
    """Data for a single ball in a single frame during an episode."""

    tracker_id: int
    frame: int
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    pos_error: float
    vel_error: float
    state: str


@dataclass
class EpisodeHit:
    """Episode-level hit classification with full context."""

    frame: int
    type: HitType
    ball_id: int
    position: np.ndarray
    velocity: np.ndarray
    related_ball_id: Optional[int] = None
    distance_to_edge: Optional[float] = None
    delta_speed: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "frame": int(self.frame),
            "type": self.type.name,
            "ball_id": int(self.ball_id),
            "position": self.position.tolist()
            if isinstance(self.position, np.ndarray)
            else self.position,
            "velocity": self.velocity.tolist()
            if isinstance(self.velocity, np.ndarray)
            else self.velocity,
            "related_ball_id": int(self.related_ball_id)
            if self.related_ball_id is not None
            else None,
            "distance_to_edge": float(self.distance_to_edge)
            if self.distance_to_edge is not None
            else None,
            "delta_speed": float(self.delta_speed)
            if self.delta_speed is not None
            else None,
        }


@dataclass
class Episode:
    """Complete episode data from stillstand to stillstand."""

    start_frame: int
    end_frame: int
    balls_data: Dict[int, List[BallFrameData]] = field(default_factory=dict)
    hits: List[EpisodeHit] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "start_frame": int(self.start_frame),
            "end_frame": int(self.end_frame),
            "duration_frames": int(self.end_frame - self.start_frame),
            "balls_data": {
                str(tracker_id): [
                    {
                        "tracker_id": int(data.tracker_id),
                        "frame": int(data.frame),
                        "position": data.position.tolist()
                        if isinstance(data.position, np.ndarray)
                        else list(data.position),
                        "velocity": data.velocity.tolist()
                        if isinstance(data.velocity, np.ndarray)
                        else list(data.velocity),
                        "acceleration": data.acceleration.tolist()
                        if isinstance(data.acceleration, np.ndarray)
                        else list(data.acceleration),
                        "pos_error": float(data.pos_error),
                        "vel_error": float(data.vel_error),
                        "state": str(data.state),
                    }
                    for data in frames
                ]
                for tracker_id, frames in self.balls_data.items()
            },
            "hits": [hit.to_dict() for hit in self.hits],
            "metadata": self.metadata,
        }
