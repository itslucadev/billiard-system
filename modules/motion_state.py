import numpy as np
from collections import deque
from dataclasses import dataclass


@dataclass
class BallMotionState:
    pos_filt: np.ndarray
    vel_filt: np.ndarray
    speed_raw: float
    speed_smooth: float
    accel: np.ndarray
    accel_mag: float
    direction: np.ndarray
    jerk: float
    state: str
    frames_in_state: int

    def __init__(self, pos_init: np.ndarray):
        self.pos_filt = np.array(pos_init, dtype=float)
        self.vel_filt = np.zeros(2, dtype=float)
        self.speed_raw = 0.0
        self.speed_smooth = 0.0
        self.accel = np.zeros(2, dtype=float)
        self.accel_mag = 0.0
        self.direction = np.array([np.nan, np.nan], dtype=float)
        self.jerk = 0.0
        self.state = "stationary"
        self.frames_in_state = 0

        self.speed_history = deque(maxlen=5)
        self.accel_history = deque(maxlen=3)
        self.last_accel_mag = 0.0

    def update(
        self,
        pos_filt: np.ndarray,
        vel_filt: np.ndarray,
        dt: float,
        v_on: float = 7,
        v_off: float = 4,
        confirm_frames: int = 3,
    ):
        # Compute speed and acceleration
        self.pos_filt = pos_filt
        self.vel_filt = vel_filt
        self.speed_raw = float(np.linalg.norm(vel_filt))

        # Smooth speed using median
        self.speed_history.append(self.speed_raw)
        self.speed_smooth = float(np.median(self.speed_history))

        # Base drift removal
        if self.speed_smooth < 5:
            self.speed_smooth = 0.0

        # Acceleration and jerk
        accel = (vel_filt - self.accel) / dt
        self.accel = accel
        self.accel_mag = float(np.linalg.norm(accel))

        self.accel_history.append(self.accel_mag)
        if len(self.accel_history) >= 2:
            self.jerk = (self.accel_history[-1] - self.accel_history[-2]) / dt

        # Direction (only if moving)
        if self.speed_smooth > 0:
            self.direction = vel_filt / np.linalg.norm(vel_filt)
        else:
            self.direction = np.array([np.nan, np.nan], dtype=float)

        # Update state machine
        prev_state = self.state
        if self.state == "stationary" and self.speed_smooth > v_on:
            self.frames_in_state += 1
            if self.frames_in_state >= confirm_frames:
                self.state = "moving"
                self.frames_in_state = 0
        elif self.state == "moving" and self.speed_smooth < v_off:
            self.frames_in_state += 1
            if self.frames_in_state >= confirm_frames:
                self.state = "stationary"
                self.frames_in_state = 0
        else:
            self.frames_in_state = 0

        state_changed = prev_state != self.state
        return state_changed
