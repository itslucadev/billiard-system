import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from models.ball import Ball
from models.tracker import TrackerState

logger = logging.getLogger(__name__)


class HitDetection:
    """
    Detects ball-to-ball and ball-to-cushion collisions using tracked Ball objects.

    - Uses TrackerState for velocity estimation.
    - Uses table_points (corner coordinates) from GlobalContext.table.
    - Returns a list of hit event dictionaries.
    """

    def __init__(self):
        # Parameters
        self.velocity_threshold = 0.3  # px/frame
        self.distance_tolerance = 1.0
        self.cushion_margin = 10.0

        # State flags
        self._pair_touching = set()  # {(id1, id2)}
        self._cushion_state: Dict[int, Dict[str, bool]] = {}

        logger.info("✅ HitDetection initialized")

    # ---------------------------------------------------------------------
    # Main API
    # ---------------------------------------------------------------------
    def detect_hits(
        self,
        balls: List[Ball],
        tracker_state: TrackerState,
        table_points: Optional[np.ndarray],
        frame_num: int,
    ) -> List[Dict]:
        """
        Detects collisions and returns structured hit events.

        Args:
            balls: Current frame's tracked Ball objects.
            tracker_state: TrackerState providing historical Ball data.
            table_points: Nx2 NumPy array or list of table corner points.
            frame_num: Current frame number.
        """
        hits: List[Dict] = []
        if not balls:
            return hits

        hits.extend(self._detect_ball_to_ball(balls, tracker_state, frame_num))

        if table_points is not None and len(table_points) >= 4:
            hits.extend(self._detect_ball_to_cushion(balls, table_points, frame_num))

        if hits:
            logger.debug(f"🎯 Hits detected @ frame {frame_num}: {hits}")

        return hits

    # ---------------------------------------------------------------------
    # Ball-to-Ball Detection
    # ---------------------------------------------------------------------
    def _detect_ball_to_ball(
        self, balls: List[Ball], tracker_state: TrackerState, frame_num: int
    ) -> List[Dict]:
        hits: List[Dict] = []

        if len(balls) < 2:
            return hits

        for i in range(len(balls)):
            for j in range(i + 1, len(balls)):
                b1, b2 = balls[i], balls[j]
                if b1.tracker_id is None or b2.tracker_id is None:
                    continue

                id1, id2 = int(b1.tracker_id), int(b2.tracker_id)
                key = (min(id1, id2), max(id1, id2))

                dx, dy = b1.x - b2.x, b1.y - b2.y
                dist = math.hypot(dx, dy)
                contact_thresh = b1.radius + b2.radius + self.distance_tolerance

                v1 = self.get_ball_velocity(id1, tracker_state)
                v2 = self.get_ball_velocity(id2, tracker_state)
                rel_speed = math.hypot(v1[0] - v2[0], v1[1] - v2[1])

                touching_now = dist <= contact_thresh

                if touching_now:
                    hits.append(
                        {
                            "type": "ball_to_ball",
                            "ball1_id": id1,
                            "ball2_id": id2,
                            "position": ((b1.x + b2.x) / 2, (b1.y + b2.y) / 2),
                            "distance": dist,
                            "rel_speed": rel_speed,
                            "frame": frame_num,
                        }
                    )

                # Maintain state to avoid redundant detections
                if touching_now:
                    self._pair_touching.add(key)
                else:
                    self._pair_touching.discard(key)

        return hits

    # ---------------------------------------------------------------------
    # Ball-to-Cushion Detection (using table_points)
    # ---------------------------------------------------------------------
    def _detect_ball_to_cushion(
        self,
        balls: List[Ball],
        table_points: np.ndarray,
        frame_num: int,
    ) -> List[Dict]:
        hits: List[Dict] = []

        # Convert to bounding rectangle for cushion proximity check
        if isinstance(table_points, list):
            table_points = np.array(table_points, dtype=float)

        x_min = float(np.min(table_points[:, 0]))
        y_min = float(np.min(table_points[:, 1]))
        x_max = float(np.max(table_points[:, 0]))
        y_max = float(np.max(table_points[:, 1]))

        for ball in balls:
            if ball.tracker_id is None:
                continue

            tid = int(ball.tracker_id)
            pos = (ball.x, ball.y)
            r = ball.radius

            d_left = (pos[0] - r) - x_min
            d_right = x_max - (pos[0] + r)
            d_top = (pos[1] - r) - y_min
            d_bottom = y_max - (pos[1] + r)

            # Initialize cushion state for each ball if needed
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
                if near_now and not st[side]:
                    hits.append(
                        {
                            "type": "ball_to_cushion",
                            "ball_id": tid,
                            "cushion": side,
                            "position": pos,
                            "frame": frame_num,
                        }
                    )
                st[side] = near_now

        return hits

    # ---------------------------------------------------------------------
    # Velocity Estimation
    # ---------------------------------------------------------------------
    def get_ball_velocity(
        self, tracker_id: int, tracker_state: TrackerState
    ) -> Tuple[float, float]:
        """Estimate velocity using positions from TrackerState history."""
        history = tracker_state.get_history()
        if len(history) < 2:
            return (0.0, 0.0)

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
