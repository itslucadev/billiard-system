import math
from typing import Dict, List, Tuple

import cv2 as cv
import numpy as np
import supervision as sv

import logging

logger = logging.getLogger(__name__)

class HitDetection:
    def __init__(self, table=None):
        self.ball_positions_history: Dict[int, List[Tuple[float, float]]] = {}
        self.cushion_margin = 10  # Distance from edge to consider as cushion hit
        self.hit_threshold_distance = (
            50.0  # Distance threshold for ball-to-ball collision
        )
        self.table = table
        self.velocity_threshold = 5.0  # Minimum velocity change to detect collision

    def update_position_history(self, detections: sv.Detections):
        """Update position history for velocity calculations."""
        if detections is None or len(detections) == 0:
            return

        for i in range(len(detections)):
            if detections.tracker_id is not None:
                tracker_id = detections.tracker_id[i]
                center_x = (detections.xyxy[i][0] + detections.xyxy[i][2]) / 2
                center_y = (detections.xyxy[i][1] + detections.xyxy[i][3]) / 2

                if tracker_id not in self.ball_positions_history:
                    self.ball_positions_history[tracker_id] = []

                self.ball_positions_history[tracker_id].append((center_x, center_y))

                # Keep only last 5 positions for velocity calculation
                if len(self.ball_positions_history[tracker_id]) > 5:
                    self.ball_positions_history[tracker_id].pop(0)

    def get_ball_velocity(self, tracker_id: int) -> Tuple[float, float]:
        """Calculate ball velocity from position history."""
        if tracker_id not in self.ball_positions_history:
            return (0.0, 0.0)

        positions = self.ball_positions_history[tracker_id]
        if len(positions) < 2:
            return (0.0, 0.0)

        # Calculate velocity from last two positions
        dx = positions[-1][0] - positions[-2][0]
        dy = positions[-1][1] - positions[-2][1]

        return (dx, dy)

    def get_ball_center(
        self, detection_index: int, detections: sv.Detections
    ) -> Tuple[float, float]:
        """Get ball center coordinates."""
        bbox = detections.xyxy[detection_index]
        center_x = (bbox[0] + bbox[2]) / 2
        center_y = (bbox[1] + bbox[3]) / 2
        return (center_x, center_y)

    def get_ball_radius(self, detection_index: int, detections: sv.Detections) -> float:
        """Get ball radius from detection data."""
        if hasattr(detections, "data") and "radius" in detections.data:
            return detections.data["radius"][detection_index]
        else:
            # Estimate radius from bounding box
            bbox = detections.xyxy[detection_index]
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            return min(width, height) / 2

    def detect_hits(
        self,
        current_detections: sv.Detections,
        detections_history: List[sv.Detections],
        frame_num: int,
    ) -> List[Dict]:
        """Detect ball-to-ball and ball-to-cushion collisions."""
        hits = []

        if (
            current_detections is None
            or len(current_detections) == 0
            or not detections_history
            or detections_history[-1] is None
        ):
            return hits

        ball_hits = self._detect_ball_to_ball_collisions(current_detections, frame_num)
        cushion_hits = self._detect_ball_to_cushion_collisions(
            current_detections, frame_num
        )
        hits.extend(ball_hits + cushion_hits)

        if len(hits) != 0:
            logger.info(f"Hits detected and simulating: {hits}")

        # Simulate hits (IMPORTANT)
        for _ in hits:
            logger.info(f"Simulating hit for frame {frame_num}")
            self.simulate_hit(current_detections, detections_history, frame_num)

        return hits

    def simulate_hit(
        self,
        current_detections: sv.Detections,
        detections_history: List[sv.Detections],
        frame_num: int,
    ):
        """Create a visual simulation of the detected hit for verification."""
        if self.table is None:
            return

        table_bounds = self.table.get_table_bounds()
        if table_bounds is None:
            return

        width, height = table_bounds
        sim_frame = np.zeros((height, width, 3), dtype=np.uint8)

        logger.debug(
            f"Detections history: {detections_history} length: {len(detections_history)}"
        )

        points_with_time = []
        time_idx = 0

        for detections in detections_history:
            if detections is None or len(detections) == 0:
                continue

            for i in range(len(detections)):
                pos = self.get_ball_center(i, detections)
                radius = self.get_ball_radius(i, detections)

                color = (255, 255, 255)

                cv.circle(
                    sim_frame,
                    (int(pos[0]), int(pos[1])),
                    int(radius),
                    color,
                    2,
                )
                points_with_time.append((float(pos[0]), float(pos[1]), time_idx))
                time_idx += 1

        # Draw current frame detections as green circles
        for i in range(len(current_detections)):
            curr_pos = self.get_ball_center(i, current_detections)
            curr_radius = self.get_ball_radius(i, current_detections)

            cv.circle(
                sim_frame,
                (int(curr_pos[0]), int(curr_pos[1])),
                int(curr_radius),
                (0, 255, 0),
                3,
            )
            points_with_time.append((float(curr_pos[0]), float(curr_pos[1]), time_idx))
            time_idx += 1

        if len(points_with_time) > 1:
            K = len(current_detections) if current_detections is not None else 1
            K = max(1, min(K, len(points_with_time)))

            Z = np.float32([[p[0], p[1]] for p in points_with_time])
            criteria = (
                cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER,
                10,
                1.0,
            )

            compactness, labels, centers = cv.kmeans(
                Z, K, None, criteria, 10, cv.KMEANS_PP_CENTERS
            )

            labels = labels.flatten().tolist()

            groups = [[] for _ in range(K)]
            for idx, lbl in enumerate(labels):
                x, y, t = points_with_time[idx]
                groups[lbl].append((t, x, y))

            for g in groups:
                if len(g) < 2:
                    continue
                g.sort(key=lambda e: e[0])
                pts = np.array([[int(e[1]), int(e[2])] for e in g], dtype=np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv.polylines(sim_frame, [pts], False, (0, 0, 255), 2)

        filename = f"hit_detections/frame_{frame_num:06d}.png"
        cv.imwrite(filename, sim_frame)

    def _detect_ball_to_ball_collisions(
        self, current_detections: sv.Detections, frame_num: int
    ) -> List[Dict]:
        """Detect collisions between balls."""
        hits = []

        if current_detections.tracker_id is None or len(current_detections) < 2:
            return hits

        # Check all pairs of balls
        for i in range(len(current_detections)):
            for j in range(i + 1, len(current_detections)):
                ball1_id = current_detections.tracker_id[i]
                ball2_id = current_detections.tracker_id[j]

                # Get current positions
                pos1 = self.get_ball_center(i, current_detections)
                pos2 = self.get_ball_center(j, current_detections)

                # Get radii
                radius1 = self.get_ball_radius(i, current_detections)
                radius2 = self.get_ball_radius(j, current_detections)

                # Calculate distance
                distance = math.sqrt(
                    (pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2
                )

                # Check if balls are touching/overlapping
                if distance <= (radius1 + radius2 + 5):  # Small tolerance
                    # Get velocities to confirm collision
                    vel1 = self.get_ball_velocity(ball1_id)
                    vel2 = self.get_ball_velocity(ball2_id)

                    # Check if there's significant relative velocity
                    rel_velocity = math.sqrt(
                        (vel1[0] - vel2[0]) ** 2 + (vel1[1] - vel2[1]) ** 2
                    )

                    if rel_velocity > self.velocity_threshold:
                        hits.append(
                            {
                                "type": "ball_to_ball",
                                "ball1_id": ball1_id,
                                "ball2_id": ball2_id,
                                "position": (
                                    (pos1[0] + pos2[0]) / 2,
                                    (pos1[1] + pos2[1]) / 2,
                                ),
                                "distance": distance,
                                "relative_velocity": rel_velocity,
                                "frame": frame_num,
                            }
                        )

        return hits

    def _detect_ball_to_cushion_collisions(
        self, current_detections: sv.Detections, frame_num: int
    ) -> List[Dict]:
        """Detect collisions between balls and table cushions."""
        hits = []

        if (
            current_detections is None
            or len(current_detections) == 0
            or self.table is None
        ):
            return hits

        table_bounds = self.table.get_table_bounds()
        if table_bounds is None:
            return hits

        table_width, table_height = table_bounds

        for i in range(len(current_detections)):
            if current_detections.tracker_id is not None:
                ball_id = current_detections.tracker_id[i]
                pos = self.get_ball_center(i, current_detections)
                radius = self.get_ball_radius(i, current_detections)
                velocity = self.get_ball_velocity(ball_id)

                # Check proximity to each cushion
                cushion_hit = None

                # Left cushion
                if pos[0] - radius <= self.cushion_margin and velocity[0] < 0:
                    cushion_hit = "left"
                # Right cushion
                elif (
                    pos[0] + radius >= table_width - self.cushion_margin
                    and velocity[0] > 0
                ):
                    cushion_hit = "right"
                # Top cushion
                elif pos[1] - radius <= self.cushion_margin and velocity[1] < 0:
                    cushion_hit = "top"
                # Bottom cushion
                elif (
                    pos[1] + radius >= table_height - self.cushion_margin
                    and velocity[1] > 0
                ):
                    cushion_hit = "bottom"

                if cushion_hit:
                    speed = math.sqrt(velocity[0] ** 2 + velocity[1] ** 2)
                    if speed > self.velocity_threshold:
                        hits.append(
                            {
                                "type": "ball_to_cushion",
                                "ball_id": ball_id,
                                "cushion": cushion_hit,
                                "position": pos,
                                "velocity": velocity,
                                "speed": speed,
                                "frame": frame_num,
                            }
                        )

        return hits
