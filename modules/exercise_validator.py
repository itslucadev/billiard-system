import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from models import Ball, Episode
from models.hit import HitType

logger = logging.getLogger("EXERCISE_VALIDATOR")


class ExerciseSetupError(Exception):
    pass


class GoalNotMetError(Exception):
    pass


class ExerciseValidator:
    def __init__(self, exercise_path: str, table, episode_manager=None):
        self.table = table
        self.episode_manager = episode_manager
        self.exercise_path = Path(exercise_path)

        if not self.exercise_path.exists():
            raise ExerciseSetupError(f"Exercise file not found: {exercise_path}")

        with open(self.exercise_path, "r") as f:
            self.exercise_data = json.load(f)

        self.json_id_to_tracker_id: Dict[str, int] = {}
        self.tracker_id_to_json_id: Dict[int, str] = {}
        self.current_goal_index = 0
        self.is_initialized = False

        logger.info(f"Loaded exercise: {self.exercise_data.get('name')}")
        logger.info(f"Description: {self.exercise_data.get('description')}")

    def initialize_ball_mapping(self, balls: List[Ball]) -> None:
        if self.is_initialized:
            return

        logger.info("Initializing ball ID mapping from exercise setup...")

        table_bounds = self.table.get_table_bounds()
        if table_bounds is None:
            raise ExerciseSetupError("Table bounds not available")

        table_width, table_height = table_bounds

        for ball in balls:
            if ball.tracker_id is not None:
                normalized_x = (ball.x / table_width) * 100.0
                normalized_y = (ball.y / table_height) * 100.0
                logger.info(
                    f"Tracker ID {ball.tracker_id}: "
                    f"normalized=({normalized_x:.1f}, {normalized_y:.1f}) "
                    f"position=({ball.x:.0f}, {ball.y:.0f})"
                )

        exercise_balls = self.exercise_data.get("setup", {}).get("balls", [])

        logger.info("Expected balls from exercise:")
        for exercise_ball in exercise_balls:
            json_id = exercise_ball["id"]
            json_x = exercise_ball["position"]["x"]
            json_y = exercise_ball["position"]["y"]
            expected_x, expected_y = self._scale_position(json_x, json_y)
            logger.info(
                f" '{json_id}': "
                f"normalized=({json_x}, {json_y}) "
                f"position=({expected_x:.0f}, {expected_y:.0f})"
            )

        tolerance = 100

        for exercise_ball in exercise_balls:
            json_id = exercise_ball["id"]
            json_x = exercise_ball["position"]["x"]
            json_y = exercise_ball["position"]["y"]

            expected_x, expected_y = self._scale_position(json_x, json_y)

            matched_ball = None
            min_distance = float("inf")

            for ball in balls:
                if ball.tracker_id is None:
                    continue

                distance = np.linalg.norm(
                    np.array([ball.x, ball.y]) - np.array([expected_x, expected_y])
                )

                if distance < min_distance and distance < tolerance:
                    min_distance = distance
                    matched_ball = ball

            if matched_ball is None:
                raise ExerciseSetupError(
                    f"Could not find ball '{json_id}' at expected position "
                    f"({expected_x:.0f}, {expected_y:.0f}). No ball within {tolerance}px tolerance."
                )

            if matched_ball.tracker_id in self.tracker_id_to_json_id:
                raise ExerciseSetupError(
                    f"Ball tracker_id={matched_ball.tracker_id} matched multiple exercise balls"
                )

            self.json_id_to_tracker_id[json_id] = matched_ball.tracker_id
            self.tracker_id_to_json_id[matched_ball.tracker_id] = json_id

            logger.info(
                f"Mapped '{json_id}' -> tracker_id={matched_ball.tracker_id} "
                f"(distance: {min_distance:.1f}px)"
            )

        self.is_initialized = True

    def validate_episode_goals(self, episode: Episode) -> None:
        if not self.is_initialized:
            logger.warning("Exercise validator not initialized, skipping validation")
            return

        if self.current_goal_index >= len(self.exercise_data["goals"]):
            logger.info("🎉 All exercise goals completed!")
            if self.episode_manager:
                self.episode_manager.should_stop_processing = True
            return

        if len(episode.hits) == 1 and episode.hits[0].type == HitType.CUE_TO_BALL:
            logger.debug(
                "[TEMPORARY FIX] Skipping validation: episode only contains CUE_TO_BALL hit (nothing happened)"
            )
            return

        current_goals = self.exercise_data["goals"][self.current_goal_index]

        logger.info(
            f"Validating goal {self.current_goal_index + 1}/{len(self.exercise_data['goals'])}"
        )

        for goal_idx, goal in enumerate(current_goals):
            goal_type = goal["type"]
            json_targets = goal["targets"]
            tracker_targets = [
                self.json_id_to_tracker_id[json_id] for json_id in json_targets
            ]

            logger.debug(f"Checking {goal_type} for {json_targets}")

            if goal_type == "pocket":
                if not self._check_pocket_goal(tracker_targets, episode):
                    logger.error(
                        f"✗ Goal {self.current_goal_index + 1} failed: "
                        f"Ball(s) {json_targets} were not pocketed"
                    )
                    if self.episode_manager:
                        self.episode_manager.should_stop_processing = True
                    return

            elif goal_type == "no_contact":
                if not self._check_no_contact_goal(tracker_targets, episode):
                    logger.error(
                        f"✗ Goal {self.current_goal_index + 1} failed: "
                        f"Ball(s) {json_targets} had unwanted contact"
                    )
                    if self.episode_manager:
                        self.episode_manager.should_stop_processing = True
                    return

            elif goal_type == "position":
                area = goal["area"]
                if not self._check_position_goal(tracker_targets, area, episode):
                    logger.error(
                        f"✗ Goal {self.current_goal_index + 1} failed: "
                        f"Ball(s) {json_targets} not in target area"
                    )
                    if self.episode_manager:
                        self.episode_manager.should_stop_processing = True
                    return

        logger.info(f"✓ Goal {self.current_goal_index + 1} completed!")
        self.current_goal_index += 1

        if self.current_goal_index >= len(self.exercise_data["goals"]):
            logger.info("🎉 All exercise goals completed successfully!")
            if self.episode_manager:
                self.episode_manager.should_stop_processing = True

    def _check_pocket_goal(self, tracker_ids: List[int], episode: Episode) -> bool:
        ball_ids_at_start = set(episode.metadata.get("ball_ids_at_start", []))
        ball_ids_at_end = set(episode.metadata.get("ball_ids_at_end", []))
        pocketed_balls = ball_ids_at_start - ball_ids_at_end

        for tracker_id in tracker_ids:
            if tracker_id not in pocketed_balls:
                json_id = self.tracker_id_to_json_id.get(tracker_id, tracker_id)
                logger.error(
                    f"Ball '{json_id}' (tracker_id={tracker_id}) was not pocketed"
                )
                return False

        return True

    def _check_no_contact_goal(self, tracker_ids: List[int], episode: Episode) -> bool:
        for hit in episode.hits:
            if hit.type == HitType.BALL_TO_BALL:
                if hit.ball_id in tracker_ids or hit.related_ball_id in tracker_ids:
                    involved_ids = [hit.ball_id]
                    if hit.related_ball_id:
                        involved_ids.append(hit.related_ball_id)

                    json_ids = [
                        self.tracker_id_to_json_id.get(tid, tid) for tid in involved_ids
                    ]
                    logger.error(
                        f"Unwanted contact detected: {json_ids} at frame {hit.frame}"
                    )
                    return False

        return True

    def _check_position_goal(
        self, tracker_ids: List[int], area: Dict[str, Any], episode: Episode
    ) -> bool:
        for tracker_id in tracker_ids:
            if tracker_id not in episode.balls_data:
                json_id = self.tracker_id_to_json_id.get(tracker_id, tracker_id)
                logger.error(f"Ball '{json_id}' (tracker_id={tracker_id}) has no data")
                return False

            ball_frames = episode.balls_data[tracker_id]
            if not ball_frames:
                json_id = self.tracker_id_to_json_id.get(tracker_id, tracker_id)
                logger.error(
                    f"Ball '{json_id}' (tracker_id={tracker_id}) has no frame data"
                )
                return False

            final_position = ball_frames[-1].position

            area_type = area["type"]

            if area_type == "polygon":
                points = area["points"]
                scaled_points = [self._scale_position(p["x"], p["y"]) for p in points]

                if not self._point_in_polygon(final_position, scaled_points):
                    json_id = self.tracker_id_to_json_id.get(tracker_id, tracker_id)
                    logger.error(
                        f"Ball '{json_id}' (tracker_id={tracker_id}) at "
                        f"({final_position[0]:.0f}, {final_position[1]:.0f}) "
                        f"not in target polygon"
                    )
                    return False

            elif area_type == "circle":
                center = area["center"]
                radius = area["radius"]

                scaled_center_x, scaled_center_y = self._scale_position(
                    center["x"], center["y"]
                )
                table_bounds = self.table.get_table_bounds()
                scaled_radius = (radius / 100.0) * min(table_bounds)

                if not self._point_in_circle(
                    final_position,
                    np.array([scaled_center_x, scaled_center_y]),
                    scaled_radius,
                ):
                    json_id = self.tracker_id_to_json_id.get(tracker_id, tracker_id)
                    logger.error(
                        f"Ball '{json_id}' (tracker_id={tracker_id}) at "
                        f"({final_position[0]:.0f}, {final_position[1]:.0f}) "
                        f"not in target circle"
                    )
                    return False

        return True

    def _scale_position(self, x: float, y: float) -> Tuple[float, float]:
        table_bounds = self.table.get_table_bounds()
        if table_bounds is None:
            raise ExerciseSetupError("Table bounds not available")

        table_width, table_height = table_bounds

        scaled_x = (x / 100.0) * table_width
        scaled_y = (y / 100.0) * table_height

        return scaled_x, scaled_y

    def _point_in_polygon(
        self, point: np.ndarray, polygon_points: List[Tuple[float, float]]
    ) -> bool:
        x, y = point[0], point[1]
        n = len(polygon_points)
        inside = False

        p1x, p1y = polygon_points[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon_points[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y

        return inside

    def _point_in_circle(
        self, point: np.ndarray, center: np.ndarray, radius: float
    ) -> bool:
        distance = np.linalg.norm(point - center)
        return distance <= radius
