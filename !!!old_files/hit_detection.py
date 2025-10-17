import logging
import math
from typing import Dict, List, Optional, Tuple

from models import Ball, BallHit, CushionHit, Hit

from .tracker_state import TrackerState

logger = logging.getLogger(__name__)


class HitDetection:
    """
    Detects ball-to-ball and ball-to-cushion hits based on Ball objects
    and the table boundaries. Reads movement history from TrackerState.
    """

    def __init__(self):
        # Parameters
        self.velocity_threshold = 0.3  # px/frame
        self.distance_tolerance = 1.0
        self.cushion_margin = 10.0

        # State flags
        self._pair_touching = set()  # {(id1,id2)}
        self._cushion_state: Dict[int, Dict[str, bool]] = {}

        logger.info("✅ HitDetection initialized")

    # -------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------
    def detect_hits(
        self,
        balls: List[Ball],
        tracker_state: TrackerState,
        table_points: Optional[Tuple[int, int, int, int]],
        frame_idx: int,
    ) -> List[Hit]:
        """
        Detects all hit types using tracked ball positions and table bounds.

        Args:
            tracker_state: Global tracker state with ball position history.
            table_points: (x_min, y_min, x_max, y_max)
            frame_idx: current frame index
        """

        hits: List[Hit] = []
        hits.extend(self._detect_ball_to_ball(balls, tracker_state, frame_idx))

        if table_points is not None:
            hits.extend(self._detect_ball_to_cushion(balls, table_points, frame_idx))

        if hits:
            logger.debug(f"🎯 Hits detected @ frame {frame_idx}: {hits}")

        return hits

    # -------------------------------------------------------------
    # Ball-to-Ball detection
    # -------------------------------------------------------------
    def _detect_ball_to_ball(
        self, balls: List[Ball], tracker_state: TrackerState, frame_idx: int
    ) -> List[Hit]:
        hits: List[Hit] = []

        if len(balls) < 2:
            return hits

        for i in range(len(balls)):
            for j in range(i + 1, len(balls)):
                b1, b2 = balls[i], balls[j]
                if b1.tracker_id is None or b2.tracker_id is None:
                    continue

                id1, id2 = int(b1.tracker_id), int(b2.tracker_id)
                key = (min(id1, id2), max(id1, id2))

                # geometric distance
                dx, dy = b1.x - b2.x, b1.y - b2.y
                dist = math.hypot(dx, dy)
                contact_thresh = b1.radius + b2.radius + self.distance_tolerance

                # relative velocity
                v1 = self.get_ball_velocity(id1, tracker_state)
                v2 = self.get_ball_velocity(id2, tracker_state)
                rel_speed = math.hypot(v1[0] - v2[0], v1[1] - v2[1])

                touching_now = dist <= contact_thresh
                if touching_now:
                    hits.append(
                        BallHit(
                            frame=frame_idx,
                            position=((b1.x + b2.x) / 2, (b1.y + b2.y) / 2),
                            ball1_id=id1,
                            ball2_id=id2,
                            distance=dist,
                            rel_speed=rel_speed,
                        )
                    )

                # update pair state
                if touching_now:
                    self._pair_touching.add(key)
                else:
                    self._pair_touching.discard(key)

        return hits

    # -------------------------------------------------------------
    # Ball-to-Cushion detection
    # -------------------------------------------------------------
    def _detect_ball_to_cushion(
        self,
        balls: List[Ball],
        table_points: Tuple[int, int, int, int],
        frame_idx: int,
    ) -> List[Hit]:
        hits: List[Hit] = []

        x_coords = int(table_points[:, 0])
        y_coords = int(table_points[:, 1])
        x_min = int(x_coords.min())
        x_max = int(x_coords.max())
        y_min = int(y_coords.min())
        y_max = int(y_coords.max())

        for ball in balls:
            if ball.tracker_id is None:
                continue

            tid = int(ball.tracker_id)
            pos = (ball.x, ball.y)
            r = ball.radius

            d_left = float((pos[0] - r) - x_min)
            d_right = float(x_max - (pos[0] + r))
            d_top = float((pos[1] - r) - y_min)
            d_bottom = float(y_max - (pos[1] + r))

            # Initialize cushion state for this ball if missing
            if tid not in self._cushion_state:
                self._cushion_state[tid] = {
                    "left": False,
                    "right": False,
                    "top": False,
                    "bottom": False,
                }

            st = self._cushion_state[tid]
            checks = {
                "left": d_left <= self.cushion_margin,
                "right": d_right <= self.cushion_margin,
                "top": d_top <= self.cushion_margin,
                "bottom": d_bottom <= self.cushion_margin,
            }

            for side, near_now in checks.items():
                near_before = st[side]
                if near_now and not near_before:
                    hits.append(
                        CushionHit(
                            frame=frame_idx,
                            position=pos,
                            ball_id=tid,
                            cushion=side,
                        )
                    )
                st[side] = near_now

        return hits

    # -------------------------------------------------------------
    # Velocity estimation (uses TrackerState)
    # -------------------------------------------------------------
    def get_ball_velocity(
        self, tracker_id: int, tracker_state: TrackerState
    ) -> Tuple[float, float]:
        """Estimate ball velocity using historical frames from TrackerState."""
        history = tracker_state.get_history()
        if len(history) < 2:
            return (0.0, 0.0)

        # get positions of this ball across frames
        positions = []
        for frame_balls in history[-tracker_state.max_history_size :]:
            for b in frame_balls:
                if b.tracker_id == tracker_id:
                    positions.append((b.x, b.y))
                    break

        if len(positions) < 2:
            return (0.0, 0.0)

        N = min(5, len(positions))
        x0, y0 = positions[-N]
        x1, y1 = positions[-1]
        return ((x1 - x0) / (N - 1), (y1 - y0) / (N - 1))
