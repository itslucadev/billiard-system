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
    # Fallback absolute values (used when no observed ball radius is available)
    BALL_COLLISION_DISTANCE = 60.0
    CUSHION_DISTANCE = 30.0
    POCKET_DISTANCE = 30.0
    BALL_RADIUS = 45.0
    VELOCITY_CHANGE_THRESHOLD = 40.0
    COLLISION_SEARCH_RADIUS = 100.0

    # Scale factors relative to observed ball radius
    BALL_COLLISION_DISTANCE_FACTOR = 1.33  # ~2 ball radii center-to-center
    CUSHION_DISTANCE_FACTOR = 0.67  # ball center to cushion when touching
    POCKET_DISTANCE_FACTOR = 0.67  # ball center near pocket opening
    VELOCITY_CHANGE_THRESHOLD_FACTOR = 0.89  # velocity change relative to ball size
    COLLISION_SEARCH_RADIUS_FACTOR = 2.22  # search area around a ball

    MIN_STATIONARY_FRAMES = 5
    EPISODE_OUTPUT_DIR = "episodes"
    TRAJECTORY_INTERPOLATION_STEPS = 10

    @classmethod
    def scaled(cls, observed_radius: float) -> "EpisodeConfig":
        """Create a config instance with thresholds scaled to observed ball radius."""
        instance = cls()
        instance.BALL_COLLISION_DISTANCE = observed_radius * cls.BALL_COLLISION_DISTANCE_FACTOR
        instance.CUSHION_DISTANCE = observed_radius * cls.CUSHION_DISTANCE_FACTOR
        instance.POCKET_DISTANCE = observed_radius * cls.POCKET_DISTANCE_FACTOR
        instance.VELOCITY_CHANGE_THRESHOLD = observed_radius * cls.VELOCITY_CHANGE_THRESHOLD_FACTOR
        instance.COLLISION_SEARCH_RADIUS = observed_radius * cls.COLLISION_SEARCH_RADIUS_FACTOR
        instance.BALL_RADIUS = observed_radius
        return instance
