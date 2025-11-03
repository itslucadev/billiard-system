import json
import logging
import queue
import threading
from collections import defaultdict
from enum import Enum, auto
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from config import EpisodeConfig, MovementConfig
from models import Ball, BallFrameData, Episode, EpisodeHit, HitType
from models.motion import MotionState
from modules.table import Table

logger = logging.getLogger("EPISODE_MANAGER")


class EpisodeState(Enum):
    IDLE = auto()
    RECORDING = auto()


class EpisodeManager:
    def __init__(self, table: Table, global_context=None):
        self.table = table
        self.global_context = global_context
        self.state = EpisodeState.IDLE
        self.stationary_frame_count = 0

        self.current_episode_start_frame: Optional[int] = None
        self.current_episode_balls_data: Dict[int, List[BallFrameData]] = defaultdict(
            list
        )
        self.current_episode_ball_ids_at_start: Set[int] = set()

        self.episode_queue: queue.Queue = queue.Queue()
        self.processing_thread: Optional[threading.Thread] = None
        self.shutdown_event = threading.Event()
        self.should_stop_processing = False

        self._ensure_output_dir()

    def start(self):
        """Start the background episode processing thread."""
        self.processing_thread = threading.Thread(
            target=self._process_episodes_worker, daemon=True
        )
        self.processing_thread.start()
        logger.info("Episode manager background thread started")

    def stop(self):
        """Stop the background episode processing thread."""
        self.shutdown_event.set()
        if self.processing_thread:
            self.processing_thread.join(timeout=5)
        logger.info("Episode manager stopped")

    def update(self, frame_num: int, balls: List[Ball]) -> None:
        """Update episode manager with current frame data."""
        if self.should_stop_processing:
            import sys

            sys.exit(1)

        if not balls:
            return

        all_stationary = all(
            ball.motion.state == MotionState.STATIONARY for ball in balls
        )
        any_moving = any(ball.motion.state == MotionState.MOVING for ball in balls)

        if self.state == EpisodeState.IDLE:
            if any_moving:
                self._start_episode(frame_num, balls)
                self.stationary_frame_count = 0
            else:
                self.stationary_frame_count += 1

        elif self.state == EpisodeState.RECORDING:
            self._record_frame_data(frame_num, balls)

            if all_stationary:
                self.stationary_frame_count += 1
                if self.stationary_frame_count >= EpisodeConfig.MIN_STATIONARY_FRAMES:
                    self._end_episode(frame_num, balls)
            else:
                self.stationary_frame_count = 0

    def _start_episode(self, frame_num: int, balls: List[Ball]) -> None:
        """Start recording a new episode."""
        self.state = EpisodeState.RECORDING
        self.current_episode_start_frame = frame_num
        self.current_episode_balls_data = defaultdict(list)
        self.current_episode_ball_ids_at_start = {
            ball.tracker_id for ball in balls if ball.tracker_id is not None
        }

        logger.info(
            f"Episode started at frame {frame_num} with balls {self.current_episode_ball_ids_at_start}"
        )

        self._record_frame_data(frame_num, balls)

    def _record_frame_data(self, frame_num: int, balls: List[Ball]) -> None:
        """Record ball data for the current frame."""
        for ball in balls:
            if ball.tracker_id is None:
                continue

            errors = ball.motion.compute_prediction_error(
                measured_pos=ball.center, measured_vel=ball.motion.velocity
            )

            ball_data = BallFrameData(
                tracker_id=ball.tracker_id,
                frame=frame_num,
                position=ball.center.copy(),
                velocity=ball.motion.velocity.copy(),
                acceleration=ball.motion.acceleration.copy(),
                pos_error=errors["pos_error"],
                vel_error=errors["vel_error"],
                state=str(ball.motion.state),
            )
            self.current_episode_balls_data[ball.tracker_id].append(ball_data)

    def _end_episode(self, frame_num: int, balls: List[Ball]) -> None:
        """End the current episode and queue it for analysis."""
        if self.current_episode_start_frame is None:
            return

        logger.info(
            f"Episode ended at frame {frame_num} (started at {self.current_episode_start_frame})"
        )

        current_ball_ids = {
            ball.tracker_id for ball in balls if ball.tracker_id is not None
        }

        episode = Episode(
            start_frame=self.current_episode_start_frame,
            end_frame=frame_num,
            balls_data=dict(self.current_episode_balls_data),
            metadata={
                "ball_ids_at_start": list(self.current_episode_ball_ids_at_start),
                "ball_ids_at_end": list(current_ball_ids),
            },
        )

        self.episode_queue.put(episode)

        self.state = EpisodeState.IDLE
        self.current_episode_start_frame = None
        self.current_episode_balls_data = defaultdict(list)
        self.current_episode_ball_ids_at_start = set()
        self.stationary_frame_count = 0

    def _process_episodes_worker(self) -> None:
        """Background worker thread that processes queued episodes."""
        logger.info("Episode processing worker started")

        while not self.shutdown_event.is_set():
            try:
                episode = self.episode_queue.get(timeout=0.5)
                self._analyze_and_export_episode(episode)
                self.episode_queue.task_done()
            except queue.Empty:
                continue

        logger.info("Episode processing worker stopped")

    def _analyze_and_export_episode(self, episode: Episode) -> None:
        """Analyze hits in episode and export to JSON."""
        logger.info(
            f"Analyzing episode (frames {episode.start_frame}-{episode.end_frame})"
        )

        episode.hits = self._classify_hits(episode)

        self._log_episode_summary(episode)
        self._export_to_json(episode)

        if self.global_context and self.global_context.exercise_validator:
            self.global_context.exercise_validator.validate_episode_goals(episode)

    def _classify_hits(self, episode: Episode) -> List[EpisodeHit]:
        """Classify all hits in the episode."""
        hits: List[EpisodeHit] = []

        hits.extend(self._detect_cue_to_ball(episode))
        hits.extend(self._detect_ball_to_ball(episode))
        hits.extend(self._detect_ball_to_cushion(episode))
        hits.extend(self._detect_ball_to_pocket(episode))

        hits.sort(key=lambda h: h.frame)
        return hits

    def _build_ball_kdtree(
        self, frame_data: Dict[int, BallFrameData]
    ) -> Tuple[Optional[cKDTree], Dict[int, int]]:
        """Build KD Tree from ball positions for spatial queries."""
        if not frame_data:
            return None, {}

        positions = []
        index_to_ball_id = {}

        for idx, (ball_id, data) in enumerate(frame_data.items()):
            positions.append(data.position)
            index_to_ball_id[idx] = ball_id

        if not positions:
            return None, {}

        kdtree = cKDTree(positions)
        return kdtree, index_to_ball_id

    def _find_nearby_balls(
        self,
        kdtree: Optional[cKDTree],
        query_pos: np.ndarray,
        radius: float,
        index_to_ball_id: Dict[int, int],
    ) -> List[int]:
        """Find balls within radius using KD Tree."""
        if kdtree is None or not index_to_ball_id:
            return []

        indices = kdtree.query_ball_point(query_pos, radius)
        return [index_to_ball_id[idx] for idx in indices if idx in index_to_ball_id]

    def _trajectory_intersects(
        self,
        pos1: np.ndarray,
        vel1: np.ndarray,
        pos2: np.ndarray,
        vel2: np.ndarray,
        dt: float,
    ) -> Tuple[bool, Optional[float]]:
        """Check if two trajectory segments intersect.

        Returns:
            (intersects, t) where t is the intersection time (0-1) if intersects, else None
        """
        p1_start = pos1
        p1_end = pos1 + vel1 * dt
        p2_start = pos2
        p2_end = pos2 + vel2 * dt

        d1 = p1_end - p1_start
        d2 = p2_end - p2_start
        d = p2_start - p1_start

        cross = d1[0] * d2[1] - d1[1] * d2[0]

        if abs(cross) < 1e-10:
            return False, None

        t1 = (d[0] * d2[1] - d[1] * d2[0]) / cross
        t2 = (d[0] * d1[1] - d[1] * d1[0]) / cross

        if 0 <= t1 <= 1 and 0 <= t2 <= 1:
            return True, t1
        return False, None

    def _min_distance_between_trajectories(
        self,
        pos1: np.ndarray,
        vel1: np.ndarray,
        pos2: np.ndarray,
        vel2: np.ndarray,
        dt: float,
    ) -> Tuple[float, float]:
        """Calculate minimum distance between two trajectory segments.

        Returns:
            (min_distance, t_at_min) where t_at_min is the time (0-1) when distance is minimum
        """
        steps = EpisodeConfig.TRAJECTORY_INTERPOLATION_STEPS
        min_dist_sq = float("inf")
        t_at_min = 0.0

        vel1_dt = vel1 * dt
        vel2_dt = vel2 * dt
        pos_diff = pos1 - pos2

        for i in range(steps + 1):
            t = i / steps
            p_diff = pos_diff + (vel1_dt - vel2_dt) * t
            dist_sq = np.dot(p_diff, p_diff)
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                t_at_min = t

        return np.sqrt(min_dist_sq), t_at_min

    def _trajectory_hits_edge(
        self, pos: np.ndarray, vel: np.ndarray, dt: float
    ) -> Tuple[bool, Optional[float], Optional[np.ndarray]]:
        """Check if trajectory hits table edge between frames.

        Returns:
            (hits_edge, t_at_hit, hit_position) where t_at_hit is time (0-1) when edge is hit
        """
        steps = EpisodeConfig.TRAJECTORY_INTERPOLATION_STEPS
        prev_dist = self.table.distance_to_edge(pos)

        for i in range(1, steps + 1):
            t = i / steps
            p = pos + vel * dt * t
            dist = self.table.distance_to_edge(p)

            if (
                dist < EpisodeConfig.CUSHION_DISTANCE
                and prev_dist >= EpisodeConfig.CUSHION_DISTANCE
            ):
                return True, t, p

            prev_dist = dist

        return False, None, None

    def _velocity_change_magnitude(
        self, vel_before: np.ndarray, vel_after: np.ndarray
    ) -> Tuple[float, float]:
        """Calculate velocity change magnitude and direction change.

        Returns:
            (magnitude_change, angle_change) in px/s and radians
        """
        mag_before = np.linalg.norm(vel_before)
        mag_after = np.linalg.norm(vel_after)
        magnitude_change = abs(mag_after - mag_before)

        if mag_before < 1e-6 or mag_after < 1e-6:
            angle_change = 0.0
        else:
            vel_before_norm = vel_before / mag_before
            vel_after_norm = vel_after / mag_after
            dot = np.clip(np.dot(vel_before_norm, vel_after_norm), -1.0, 1.0)
            angle_change = np.arccos(dot)

        return magnitude_change, angle_change

    def _interpolate_collision_frame(
        self,
        frame1: int,
        frame2: int,
        distance_at_frame1: float,
        distance_at_frame2: float,
    ) -> int:
        """Estimate exact collision frame between two frames based on distance."""
        if distance_at_frame1 <= EpisodeConfig.BALL_COLLISION_DISTANCE:
            return frame1
        if distance_at_frame2 <= EpisodeConfig.BALL_COLLISION_DISTANCE:
            return frame2

        t = (EpisodeConfig.BALL_COLLISION_DISTANCE - distance_at_frame1) / (
            distance_at_frame2 - distance_at_frame1
        )
        t = np.clip(t, 0.0, 1.0)
        return int(frame1 + (frame2 - frame1) * t)

    def _check_velocity_reversal(
        self,
        vel_before: np.ndarray,
        vel_after: np.ndarray,
        edge_normal: Optional[np.ndarray] = None,
    ) -> bool:
        """Check if velocity reversed after edge collision."""
        if np.linalg.norm(vel_before) < 1e-6 or np.linalg.norm(vel_after) < 1e-6:
            return False

        vel_before_norm = vel_before / np.linalg.norm(vel_before)
        vel_after_norm = vel_after / np.linalg.norm(vel_after)

        dot = np.dot(vel_before_norm, vel_after_norm)
        return dot < -0.5

    def _detect_cue_to_ball(self, episode: Episode) -> List[EpisodeHit]:
        """Detect cue-to-ball hit (first ball to move)."""
        hits = []

        first_moving_frame = None
        first_moving_ball_id = None

        for ball_id, frames_data in episode.balls_data.items():
            for data in frames_data:
                if data.state == str(MotionState.MOVING):
                    if first_moving_frame is None or data.frame < first_moving_frame:
                        first_moving_frame = data.frame
                        first_moving_ball_id = ball_id
                    break

        if first_moving_ball_id is not None and first_moving_frame is not None:
            moving_data = next(
                (
                    d
                    for d in episode.balls_data[first_moving_ball_id]
                    if d.frame == first_moving_frame
                ),
                None,
            )

            if moving_data:
                hits.append(
                    EpisodeHit(
                        frame=first_moving_frame,
                        type=HitType.CUE_TO_BALL,
                        ball_id=first_moving_ball_id,
                        position=moving_data.position,
                        velocity=moving_data.velocity,
                    )
                )
                logger.info(
                    f"CUE_TO_BALL | frame={first_moving_frame} | ball={first_moving_ball_id}"
                )

        return hits

    def _detect_ball_to_ball(self, episode: Episode) -> List[EpisodeHit]:
        """Detect ball-to-ball collisions using trajectory analysis."""
        hits = []
        ball_ids = list(episode.balls_data.keys())

        if len(ball_ids) < 2:
            return hits

        frame_to_balls: Dict[int, Dict[int, BallFrameData]] = defaultdict(dict)
        for ball_id, frames_data in episode.balls_data.items():
            for data in frames_data:
                frame_to_balls[data.frame][ball_id] = data

        frames = sorted(frame_to_balls.keys())
        dt = MovementConfig.DT

        for frame_idx in range(len(frames) - 1):
            frame1 = frames[frame_idx]
            frame2 = frames[frame_idx + 1]

            balls_frame1 = frame_to_balls[frame1]
            balls_frame2 = frame_to_balls[frame2]

            if len(balls_frame1) < 2:
                continue

            kdtree, index_to_ball_id = self._build_ball_kdtree(balls_frame1)

            processed_pairs = set()

            for ball_id_1 in ball_ids:
                if ball_id_1 not in balls_frame1 or ball_id_1 not in balls_frame2:
                    continue

                ball1_frame1 = balls_frame1[ball_id_1]
                ball1_frame2 = balls_frame2.get(ball_id_1)

                if ball1_frame2 is None:
                    continue

                nearby_ball_ids = self._find_nearby_balls(
                    kdtree,
                    ball1_frame1.position,
                    EpisodeConfig.COLLISION_SEARCH_RADIUS,
                    index_to_ball_id,
                )

                for ball_id_2 in nearby_ball_ids:
                    if ball_id_2 == ball_id_1:
                        continue

                    pair_key = tuple(sorted([ball_id_1, ball_id_2]))
                    if pair_key in processed_pairs:
                        continue

                    if ball_id_2 not in balls_frame1 or ball_id_2 not in balls_frame2:
                        continue

                    ball2_frame1 = balls_frame1[ball_id_2]
                    ball2_frame2 = balls_frame2[ball_id_2]

                    vel1 = ball1_frame1.velocity
                    vel2 = ball2_frame1.velocity
                    vel1_norm = np.linalg.norm(vel1)
                    vel2_norm = np.linalg.norm(vel2)

                    if vel1_norm < 20.0 and vel2_norm < 20.0:
                        continue

                    min_dist, t_at_min = self._min_distance_between_trajectories(
                        ball1_frame1.position,
                        vel1,
                        ball2_frame1.position,
                        vel2,
                        dt,
                    )

                    if min_dist < EpisodeConfig.BALL_COLLISION_DISTANCE:
                        vel1_after = ball1_frame2.velocity
                        vel2_after = ball2_frame2.velocity

                        vel_change1_mag, vel_change1_angle = (
                            self._velocity_change_magnitude(vel1, vel1_after)
                        )
                        vel_change2_mag, vel_change2_angle = (
                            self._velocity_change_magnitude(vel2, vel2_after)
                        )

                        if (
                            vel_change1_mag > EpisodeConfig.VELOCITY_CHANGE_THRESHOLD
                            and vel_change2_mag
                            > EpisodeConfig.VELOCITY_CHANGE_THRESHOLD
                            and (vel_change1_angle > 0.2 or vel_change2_angle > 0.2)
                        ):
                            dist_at_frame2 = np.linalg.norm(
                                ball1_frame2.position - ball2_frame2.position
                            )
                            collision_frame = self._interpolate_collision_frame(
                                frame1, frame2, min_dist, dist_at_frame2
                            )

                            collision_pos = ball1_frame1.position + vel1 * dt * t_at_min

                            hits.append(
                                EpisodeHit(
                                    frame=collision_frame,
                                    type=HitType.BALL_TO_BALL,
                                    ball_id=ball_id_1,
                                    position=collision_pos,
                                    velocity=vel1,
                                    related_ball_id=ball_id_2,
                                    delta_speed=vel_change1_mag,
                                )
                            )
                            logger.info(
                                f"BALL_TO_BALL | frame={collision_frame} | ball1={ball_id_1} | ball2={ball_id_2} | "
                                f"min_dist={min_dist:.2f} | vel_change1={vel_change1_mag:.2f} | vel_change2={vel_change2_mag:.2f}"
                            )

                            processed_pairs.add(pair_key)

        return hits

    def _detect_ball_to_cushion(self, episode: Episode) -> List[EpisodeHit]:
        """Detect ball-to-cushion hits using trajectory analysis."""
        hits = []
        dt = MovementConfig.DT

        frame_to_balls: Dict[int, Dict[int, BallFrameData]] = defaultdict(dict)
        for ball_id, frames_data in episode.balls_data.items():
            for data in frames_data:
                frame_to_balls[data.frame][ball_id] = data

        frames = sorted(frame_to_balls.keys())

        for frame_idx in range(len(frames) - 1):
            frame1 = frames[frame_idx]
            frame2 = frames[frame_idx + 1]

            balls_frame1 = frame_to_balls[frame1]
            balls_frame2 = frame_to_balls[frame2]

            for ball_id, ball1_data in balls_frame1.items():
                if ball1_data.state != str(MotionState.MOVING):
                    continue

                if ball_id not in balls_frame2:
                    continue

                ball2_data = balls_frame2[ball_id]

                if ball2_data.state != str(MotionState.MOVING):
                    continue

                vel_before = ball1_data.velocity
                vel_after = ball2_data.velocity
                vel_before_norm = np.linalg.norm(vel_before)

                if vel_before_norm < 20.0:
                    continue

                hits_edge, t_at_hit, hit_position = self._trajectory_hits_edge(
                    ball1_data.position, vel_before, dt
                )

                if hits_edge and hit_position is not None:
                    kdtree, index_to_ball_id = self._build_ball_kdtree(balls_frame1)
                    nearby_balls = self._find_nearby_balls(
                        kdtree,
                        hit_position,
                        EpisodeConfig.BALL_COLLISION_DISTANCE,
                        index_to_ball_id,
                    )

                    nearby_balls = [b for b in nearby_balls if b != ball_id]

                    if len(nearby_balls) == 0:
                        vel_change_mag, vel_change_angle = (
                            self._velocity_change_magnitude(vel_before, vel_after)
                        )

                        if vel_change_mag > EpisodeConfig.VELOCITY_CHANGE_THRESHOLD:
                            is_reversal = self._check_velocity_reversal(
                                vel_before, vel_after
                            )

                            if is_reversal or vel_change_angle > 0.3:
                                collision_frame = int(
                                    frame1 + (frame2 - frame1) * t_at_hit
                                )

                                hits.append(
                                    EpisodeHit(
                                        frame=collision_frame,
                                        type=HitType.BALL_TO_CUSHION,
                                        ball_id=ball_id,
                                        position=hit_position,
                                        velocity=vel_before,
                                        distance_to_edge=self.table.distance_to_edge(
                                            hit_position
                                        ),
                                        delta_speed=vel_change_mag,
                                    )
                                )
                                logger.info(
                                    f"BALL_TO_CUSHION | frame={collision_frame} | ball={ball_id} | "
                                    f"dist_to_edge={self.table.distance_to_edge(hit_position):.2f} | "
                                    f"vel_change={vel_change_mag:.2f} | reversal={is_reversal}"
                                )

        return hits

    def _detect_ball_to_pocket(self, episode: Episode) -> List[EpisodeHit]:
        """Detect ball-to-pocket events by verifying ball was near edge before disappearance."""
        hits = []

        ball_ids_at_start = set(episode.metadata.get("ball_ids_at_start", []))
        ball_ids_at_end = set(episode.metadata.get("ball_ids_at_end", []))

        pocketed_ball_ids = ball_ids_at_start - ball_ids_at_end

        for ball_id in pocketed_ball_ids:
            if ball_id not in episode.balls_data:
                continue

            frames_data = episode.balls_data[ball_id]

            if not frames_data:
                continue

            last_data = frames_data[-1]

            distance_to_edge = self.table.distance_to_edge(last_data.position)

            frames_before_disappearance = frames_data[-min(5, len(frames_data)) :]

            was_near_edge = any(
                self.table.distance_to_edge(data.position)
                < EpisodeConfig.POCKET_DISTANCE
                for data in frames_before_disappearance
            )

            if was_near_edge and distance_to_edge < EpisodeConfig.POCKET_DISTANCE:
                last_vel_norm = np.linalg.norm(last_data.velocity)
                if last_vel_norm > 20.0:
                    hits.append(
                        EpisodeHit(
                            frame=last_data.frame,
                            type=HitType.BALL_TO_POCKET,
                            ball_id=ball_id,
                            position=last_data.position,
                            velocity=last_data.velocity,
                            distance_to_edge=distance_to_edge,
                        )
                    )
                    logger.info(
                        f"BALL_TO_POCKET | frame={last_data.frame} | ball={ball_id} | "
                        f"dist_to_edge={distance_to_edge:.2f} | velocity={last_vel_norm:.2f}"
                    )

        return hits

    def _log_episode_summary(self, episode: Episode) -> None:
        """Log summary of episode hits."""
        hit_counts = defaultdict(int)
        for hit in episode.hits:
            hit_counts[hit.type.name] += 1

        logger.info(
            f"Episode summary (frames {episode.start_frame}-{episode.end_frame}): "
            f"{len(episode.hits)} total hits"
        )

        for hit_type, count in sorted(hit_counts.items()):
            logger.info(f"  {hit_type}: {count}")

    def _export_to_json(self, episode: Episode) -> None:
        """Export episode data to JSON file."""
        filename = f"episode-frame-{episode.start_frame}-{episode.end_frame}.json"
        filepath = Path(EpisodeConfig.EPISODE_OUTPUT_DIR) / filename

        episode_dict = episode.to_dict()

        with open(filepath, "w") as f:
            json.dump(episode_dict, f, indent=2)

        logger.info(f"Episode exported to {filepath}")

    def _ensure_output_dir(self) -> None:
        """Ensure the output directory exists."""
        output_dir = Path(EpisodeConfig.EPISODE_OUTPUT_DIR)
        output_dir.mkdir(parents=True, exist_ok=True)
