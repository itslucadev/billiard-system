from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from config import MotionStateConfig


class MotionState(Enum):
    STATIONARY = "stationary"
    MOVING = "moving"

    def __str__(self):
        return self.value

    def __repr__(self):
        return self.value

    def __eq__(self, other):
        return self.value == other.value

    def __hash__(self):
        return hash(self.value)


@dataclass
class Motion:
    # --- measured (filtered) values ---
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(2))

    # --- raw (frame-to-frame) values ---
    raw_velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    raw_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(2))

    # --- predicted (from Kalman) values ---
    predicted_position: np.ndarray = field(default_factory=lambda: np.zeros(2))
    predicted_velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    predicted_acceleration: np.ndarray = field(default_factory=lambda: np.zeros(2))

    # --- meta state ---
    state: MotionState = field(default_factory=lambda: MotionState.STATIONARY)
    frames_in_state: int = field(default_factory=lambda: 0)

    # =====================================================
    # ================ DERIVED PROPERTIES =================
    # =====================================================

    # ----- measured -----
    @property
    def direction(self) -> np.ndarray:
        norm = np.linalg.norm(self.velocity)
        return (
            self.velocity / norm
            if norm > MotionStateConfig.MIN_SPEED_FOR_DIRECTION
            else np.zeros(2)
        )

    @property
    def speed(self) -> float:
        return np.linalg.norm(self.velocity)

    @property
    def acceleration_value(self) -> float:
        return np.linalg.norm(self.acceleration)

    # ----- raw -----
    @property
    def raw_direction(self) -> np.ndarray:
        norm = np.linalg.norm(self.raw_velocity)
        return (
            self.raw_velocity / norm
            if norm > MotionStateConfig.MIN_SPEED_FOR_DIRECTION
            else np.zeros(2)
        )

    @property
    def raw_speed(self) -> float:
        return np.linalg.norm(self.raw_velocity)

    @property
    def raw_acceleration_value(self) -> float:
        return np.linalg.norm(self.raw_acceleration)

    # ----- predicted -----
    @property
    def predicted_speed(self) -> float:
        return np.linalg.norm(self.predicted_velocity)

    @property
    def predicted_direction(self) -> np.ndarray:
        norm = np.linalg.norm(self.predicted_velocity)
        return (
            self.predicted_velocity / norm
            if norm > MotionStateConfig.MIN_SPEED_FOR_DIRECTION
            else np.zeros(2)
        )

    # =====================================================
    # ================ HELPER METHODS =====================
    # =====================================================

    def set_prediction(self, pos: np.ndarray, vel: np.ndarray):
        """Store predicted position and velocity (from Kalman filter)."""
        self.predicted_position = np.asarray(pos, dtype=float)
        self.predicted_velocity = np.asarray(vel, dtype=float)

    def compute_prediction_error(
        self, measured_pos: np.ndarray, measured_vel: np.ndarray
    ) -> dict:
        """Compute difference between predicted and measured states."""
        err_pos = np.linalg.norm(self.predicted_position - measured_pos)
        err_vel = np.linalg.norm(self.predicted_velocity - measured_vel)
        return {
            "pos_error": err_pos,
            "vel_error": err_vel,
            "pos_error_vector": self.predicted_position - measured_pos,
            "vel_error_vector": self.predicted_velocity - measured_vel,
        }

    def __hash__(self):
        return hash(
            (
                tuple(self.velocity),
                tuple(self.acceleration),
                tuple(self.raw_velocity),
                tuple(self.raw_acceleration),
                tuple(self.predicted_velocity),
                tuple(self.predicted_position),
                self.state,
                self.frames_in_state,
            )
        )
