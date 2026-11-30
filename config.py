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


class TableConfig:
    # Opening that cuts thin bridges between cloth and rail reflections
    MASK_OPEN_KERNEL = 31
    MASK_OPEN_ITERATIONS = 2
    # Cushion strips: mask components of at least this area within this distance
    # (px) of the bed's bounding box
    MIN_CUSHION_AREA = 20000
    CUSHION_SEARCH_DISTANCE = 200
    # Closing that joins bed and cushion strips across the nose shadow line
    OUTER_CLOSE_KERNEL = 41
    # Extra warped px around the outer cushion edge, keeps pocket mouths in frame
    FRAME_MARGIN = 40
    # Contour points within this distance of a rough hull edge are used to fit the edge line
    EDGE_FIT_BAND = 25.0
    # Second pass: only points this close to the first fit are kept
    EDGE_FIT_TIGHT = 6.0
    # Ignore the outer 5% of each edge (corner pocket arcs)
    EDGE_FIT_END_MARGIN = 0.05
