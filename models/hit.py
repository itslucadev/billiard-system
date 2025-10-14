from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple, Union

HitType = Literal["ball_to_ball", "ball_to_cushion"]


class Hit(ABC):
    @property
    @abstractmethod
    def type(self) -> HitType:
        raise NotImplementedError


@dataclass
class BallHit(Hit):
    frame: int
    position: Tuple[float, float]
    ball1_id: int
    ball2_id: int
    distance: Optional[float] = None
    rel_speed: Optional[float] = None
    type: Literal["ball_to_ball"] = field(init=False, default="ball_to_ball")


@dataclass
class CushionHit(Hit):
    frame: int
    position: Tuple[float, float]
    ball_id: int
    cushion: Literal["left", "right", "top", "bottom"]
    type: Literal["ball_to_cushion"] = field(init=False, default="ball_to_cushion")


HitLike = Union[BallHit, CushionHit]
