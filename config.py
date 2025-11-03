# =============================================================================
# VISUALIZATION CONSTANTS
# =============================================================================
STABLE_BALL_COLOR = (0, 255, 0)  # Green
UNSTABLE_BALL_COLOR = (0, 0, 255)  # Red
TRAJECTORY_COLOR = (0, 255, 255)  # Cyan


# =============================================================================
# MOVEMENT DETECTION CONSTANTS
# =============================================================================
class MovementConfig:
    # Frame rate (assumed 60 FPS)
    DT = 1 / 60

    # Velocity threshold for state transitions (same for both directions)
    V_ACTIVE = (
        110.0  # px/s - threshold to transition between stationary and moving states
    )

    # Number of frames to confirm state change
    CONFIRM_FRAMES = 3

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
    BALL_RADIUS = 45.0
    VELOCITY_CHANGE_THRESHOLD = 40.0
    TRAJECTORY_INTERPOLATION_STEPS = 10
    COLLISION_SEARCH_RADIUS = 100.0
