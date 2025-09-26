import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Union

# ------------------------
# Grundtypen
# ------------------------


@dataclass
class Position:
    x: float
    y: float


@dataclass
class CircleArea:
    type: str = "circle"
    x: float = 0
    y: float = 0
    radius: float = 0


@dataclass
class RectangleArea:
    type: str = "rectangle"
    x: float = 0
    y: float = 0
    width: float = 0
    height: float = 0


@dataclass
class PolygonArea:
    type: str = "polygon"
    points: List[Position] = field(default_factory=list)


Area = Union[CircleArea, RectangleArea, PolygonArea]

# ------------------------
# Setup: Balls
# ------------------------


@dataclass
class Ball:
    id: str
    type: str  # "cueball", "object", "extra"
    position: Optional[Position] = None


# ------------------------
# Rules
# ------------------------


@dataclass
class Rules:
    cueball_in_hand: Optional[bool] = None
    cueball_area: Optional[Area] = None


# ------------------------
# Constraints
# ------------------------


@dataclass
class Constraint:
    type: str  # "no_contact" | "contact"
    targets: Optional[List[str]] = None
    sides: Optional[List[str]] = None


# ------------------------
# Goals
# ------------------------


@dataclass
class Goal:
    type: str  # "pocket", "position", "path"
    target_ball: Optional[str] = None
    target_pocket: Optional[Position] = None
    area: Optional[Area] = None
    optional: Optional[bool] = None
    constraints: Optional[List[Constraint]] = None


# ------------------------
# Exercise
# ------------------------


@dataclass
class Exercise:
    exercise_id: str
    name: str
    description: str
    setup: Dict[str, Any]
    goals: List[Union[Goal, List[Goal]]]
    rules: Optional[Rules] = None

    def to_json(self, filepath: str):
        """Speichert die Übung als JSON"""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
