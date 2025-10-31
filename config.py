# =============================================================================
# VISUALIZATION CONSTANTS
# =============================================================================
STABLE_BALL_COLOR = (0, 255, 0)  # Green
UNSTABLE_BALL_COLOR = (0, 0, 255)  # Red
TRAJECTORY_COLOR = (0, 255, 255)  # Cyan


# =============================================================================
# HIT DETECTION CONSTANTS
# =============================================================================
class HitDetectionConfig:
    # Acceleration threshold for strong acceleration spike
    A_THRESH = 150.0  # px/s²

    # Velocity threshold for sudden velocity change
    V_THRESH = 40.0  # px/s

    # Direction change threshold
    THETA_THRESH = 0.5235987755982988  # 30 degrees in radians

    # Speed jump threshold from rest
    START_THRESH = 30.0  # px/s

    # Position error multiplier on ball radius
    BASE_POS_FACTOR = 1.5

    # Minimum velocity deviation threshold
    BASE_VEL_THRESH = 30.0  # px/s

    # Adaptive threshold parameters
    NOISE_PX = 2.0  # Base noise level in pixels Way to detect a hit
    K_TRAVEL = 0.75  # Travel distance factor for position threshold
    K_REL = 0.40  # Relative velocity factor for adaptive velocity threshold


# =============================================================================
# MOVEMENT DETECTION CONSTANTS
# =============================================================================
class MovementConfig:
    # Frame rate (assumed 60 FPS)
    DT = 1 / 60

    # Velocity thresholds for state transitions
    V_ON = 110.0  # px/s - threshold to transition from stationary to moving
    V_OFF = 60.0  # px/s - threshold to transition from moving to stationary

    # Number of frames to confirm state change
    CONFIRM_FRAMES = 10

    # Kalman filter noise parameters
    PROCESS_NOISE_COV = 0.03
    MEASUREMENT_NOISE_COV = 2.0


# =============================================================================
# MOTION STATE CONSTANTS
# =============================================================================
class MotionStateConfig:
    # Minimum speed threshold for direction calculation
    MIN_SPEED_FOR_DIRECTION = 1e-6


class EpisodeConfig:
    BALL_COLLISION_DISTANCE = 60.0
    CUSHION_DISTANCE = 30.0
    POCKET_DISTANCE = 30.0
    MIN_STATIONARY_FRAMES = 5
    EPISODE_OUTPUT_DIR = "episodes"
    BALL_RADIUS = 30.0
    VELOCITY_CHANGE_THRESHOLD = 40.0
    TRAJECTORY_INTERPOLATION_STEPS = 10
    COLLISION_SEARCH_RADIUS = 100.0
