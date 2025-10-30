"""
SORT: A Simple, Online and Realtime Tracker
Copyright (C) 2016-2020 Alex Bewley alex@bewley.ai

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

from __future__ import print_function

from pprint import pformat
from typing import List, Optional

import matplotlib
import numpy as np
from supervision import Detections

from models import Ball
from modules import TrackerState

from .base import TrackingStrategy
from .utils import (
    center_distance,
    convert_bbox_to_z,
    convert_x_to_bbox,
    iou_batch,
    linear_assignment,
)

matplotlib.use("Agg")

import logging

from filterpy.kalman import KalmanFilter

logger = logging.getLogger("SORT")

np.random.seed(0)


class KalmanBoxTracker(object):
    """
    This class represents the internal state of individual tracked objects observed as bbox.
    """

    count = 0

    def __init__(self, bbox):
        """
        Initialises a tracker using initial bounding box.
        """
        # define constant velocity model
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array(
            [
                [1, 0, 0, 0, 1, 0, 0],
                [0, 1, 0, 0, 0, 1, 0],
                [0, 0, 1, 0, 0, 0, 1],
                [0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 0, 1],
            ]
        )
        self.kf.H = np.array(
            [
                [1, 0, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0],
            ]
        )

        self.kf.R[2:, 2:] *= 10.0
        self.kf.P[4:, 4:] *= (
            1000.0  # give high uncertainty to the unobservable initial velocities
        )
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.confirmed = False

    def update(self, bbox):
        """
        Updates the state vector with observed bbox.
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))

    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1]

    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return convert_x_to_bbox(self.kf.x)


def associate_detections_to_trackers_distance_aware(
    detections: np.ndarray,
    trackers: np.ndarray,
    iou_threshold: float = 0.3,
    use_distance_matching: bool = True,
    distance_weight: float = 0.6,
    max_match_distance: float = 100.0,
):
    """
    Assigns detections to tracked objects using both IoU and center distance.

    Args:
        detections: Nx5 array [x1, y1, x2, y2, score]
        trackers:   Mx5 array [x1, y1, x2, y2, score] (score ignored)
        iou_threshold: Minimum IoU for a valid match (if distance matching disabled)
        use_distance_matching: Whether to include center-distance in cost
        distance_weight: Relative weight for distance vs IoU in combined cost
        max_match_distance: Maximum allowed center distance (in pixels)

    Returns:
        matches: Nx2 array of [det_idx, trk_idx]
        unmatched_detections: list of unmatched detection indices
        unmatched_trackers: list of unmatched tracker indices
    """

    # --- Early exit if no trackers ---
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections)),
            np.empty((0, 5), dtype=int),
        )

    logger.debug(f"Trackers: {pformat(trackers)}")
    logger.debug(f"Detections: {pformat(detections)}")

    # --- Strip scores if present ---
    det_boxes = detections[:, :4] if detections.shape[1] >= 4 else detections
    trk_boxes = trackers[:, :4] if trackers.shape[1] >= 4 else trackers

    # --- Compute IoU matrix ---
    iou_matrix = iou_batch(det_boxes, trk_boxes)

    # --- Compute distance matrix (center-point Euclidean distance) ---
    distance_matrix = np.zeros_like(iou_matrix)
    for d, det in enumerate(det_boxes):
        for t, trk in enumerate(trk_boxes):
            distance_matrix[d, t] = center_distance(det, trk)

    # Clip distances to prevent extreme values from dominating
    distance_matrix = np.clip(distance_matrix, 0, max_match_distance)
    norm_distance_matrix = distance_matrix / max_match_distance

    # --- Combined cost matrix ---
    if use_distance_matching:
        # Low cost → better match
        cost_matrix = distance_weight * norm_distance_matrix + (1 - distance_weight) * (
            1 - iou_matrix
        )
    else:
        cost_matrix = 1 - iou_matrix

    # --- Hungarian (LAPJV) assignment ---
    matched_indices = linear_assignment(cost_matrix)
    if matched_indices.ndim == 1:
        matched_indices = matched_indices.reshape(-1, 2)

    # --- Unmatched lists ---
    if matched_indices.size == 0:
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(trackers)))
    else:
        unmatched_detections = [
            d for d in range(len(detections)) if d not in matched_indices[:, 0]
        ]
        unmatched_trackers = [
            t for t in range(len(trackers)) if t not in matched_indices[:, 1]
        ]

    # --- Validate matches ---
    matches = []
    for m in matched_indices:
        d, t = m

        if use_distance_matching:
            # Reject matches if distance exceeds max_match_distance
            if distance_matrix[d, t] > max_match_distance:
                unmatched_detections.append(d)
                unmatched_trackers.append(t)
            else:
                matches.append(m.reshape(1, 2))
        else:
            # Reject matches if IoU below threshold
            if iou_matrix[d, t] < iou_threshold:
                unmatched_detections.append(d)
                unmatched_trackers.append(t)
            else:
                matches.append(m.reshape(1, 2))

    # --- Final output formatting ---
    matches = (
        np.concatenate(matches, axis=0)
        if len(matches) > 0
        else np.empty((0, 2), dtype=int)
    )

    logger.debug("🚀 ~ ASSOCIATED DETECTIONS TO TRACKERS")
    logger.debug(f"matched={pformat(matches)}")
    logger.debug(f"unmatched_dets={pformat(np.array(unmatched_detections))}")
    logger.debug(f"unmatched_trks={pformat(np.array(unmatched_trackers))}")

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class SortTrackingStrategy(TrackingStrategy):
    def __init__(
        self,
        max_age=1,
        min_hits=3,
        iou_threshold=0.3,
        use_distance_matching=True,
        distance_weight=0.6,
        max_match_distance=50,
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.use_distance_matching = use_distance_matching
        self.distance_weight = distance_weight
        self.max_match_distance = max_match_distance
        self.trackers = []
        self.detections_history: List[Optional[Detections]] = []
        self.frame_count = 0
        self.is_initialized = False
        self.max_allowed_trackers = None
        self.available_ids = set(range(16))
        self.blacklisted_ids = set()

    def update(
        self, balls: List[Ball], frame: np.ndarray, tracker: TrackerState
    ) -> Detections:
        if not self.is_initialized:
            if len(balls) == 0:
                raise ValueError("First frame must contain at least one ball detection")
            self.max_allowed_trackers = len(balls)
            logger.info(f"Tracker initialized with max {self.max_allowed_trackers} balls")

        input = self._to_sort_input(balls)

        self.frame_count += 1

        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []

        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))

        for t in reversed(to_del):
            self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = (
            associate_detections_to_trackers_distance_aware(
                input,
                trks,
                iou_threshold=self.iou_threshold,
                use_distance_matching=self.use_distance_matching,
                distance_weight=self.distance_weight,
                max_match_distance=self.max_match_distance,
            )
        )

        # Update matched tracker
        for m in matched:
            self.trackers[m[1]].update(input[m[0], :])

        if not self.is_initialized:
            for i in unmatched_dets:
                if len(self.available_ids) == 0:
                    raise RuntimeError("No available tracker IDs remaining")
                
                trk = KalmanBoxTracker(input[i, :])
                assigned_id = self.available_ids.pop()
                trk.id = assigned_id
                self.trackers.append(trk)
                logger.info(f"Created tracker with ID {assigned_id}")
            self.is_initialized = True
        else:
            if len(unmatched_dets) > 0:
                logger.debug(f"Ignoring {len(unmatched_dets)} false detections (post-initialization)")

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            # Promote tracker to confirmed once it has reached min_hits consecutively at least once
            if not trk.confirmed and trk.hit_streak >= self.min_hits:
                trk.confirmed = True
            # Because of min_hits some detections will not be shown for new/unconfirmed tracks
            if (trk.time_since_update < 1) and (
                trk.confirmed
                or trk.hit_streak >= self.min_hits
                or self.frame_count <= self.min_hits
            ):
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))

            i -= 1

            if trk.time_since_update > self.max_age:
                deleted_id = trk.id
                self.trackers.pop(i)
                self.blacklisted_ids.add(deleted_id)
                logger.info(f"Deleted and blacklisted tracker ID {deleted_id}")

        logger.debug(f"SORT UPDATED: {ret}")

        if len(ret) == 0:
            return Ball.empty()

        tracks = np.concatenate(ret)

        # unmatched_tracks_detections = self._fill_unmatched_tracks_with_history(
        #     unmatched_trks, tracker
        # )
        unmatched_tracks_detections = []

        detections = self._sort_tracks_to_balls(tracks, balls)

        # if len(unmatched_tracks_detections) > 0:
        #     detections = Ball.merge([detections, unmatched_tracks_detections])

        return detections

    def _sort_tracks_to_balls(
        self,
        tracks: np.ndarray,
        current_balls: List[Ball],
        iou_threshold: float = 0.3,
    ) -> List[Ball]:
        """
        Converts SORT tracks to a list of Ball objects, using IoU matching
        against the current detected balls to transfer metadata.

        Args:
            tracks: np.ndarray of shape (N, 5) with [x1, y1, x2, y2, tracker_id]
            current_balls: list of Ball objects from the current detection stage
            iou_threshold: IoU threshold for metadata association

        Returns:
            List[Ball]: tracked Ball objects with tracker_id and inherited metadata
        """

        if tracks is None or len(tracks) == 0:
            return []

        # Convert SORT output to ndarray and extract tracking info
        tracks = np.asarray(tracks, dtype=float)
        tr_xyxy = tracks[:, :4]
        tr_ids = tracks[:, 4].astype(int)

        # Build an array of detection boxes from current Ball list
        if not current_balls:
            det_xyxy = np.empty((0, 4), dtype=float)
        else:
            det_xyxy = np.array([b.xyxy for b in current_balls], dtype=float)

        # Compute IoU between tracks and current detections
        if len(det_xyxy) > 0:
            iou = iou_batch(tr_xyxy, det_xyxy)
            matches = iou.argmax(axis=1)
            matched_iou = iou[np.arange(len(tr_xyxy)), matches]
        else:
            matches = np.full((len(tr_xyxy),), -1, dtype=int)
            matched_iou = np.zeros((len(tr_xyxy),), dtype=float)

        balls: List[Ball] = []

        for idx, xyxy in enumerate(tr_xyxy):
            x1, y1, x2, y2 = xyxy
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            radius = max((x2 - x1), (y2 - y1)) / 2.0
            tracker_id = int(tr_ids[idx])

            # --- Defaults ---
            class_id = None
            confidence = 1.0
            color = None
            extra = {}

            # --- Match with the closest detection ---
            det_idx = matches[idx]
            if (
                det_idx >= 0
                and matched_iou[idx] >= iou_threshold
                and det_idx < len(current_balls)
            ):
                matched_ball = current_balls[det_idx]

                # Copy over useful metadata
                class_id = matched_ball.class_id
                confidence = matched_ball.confidence or confidence
                extra = matched_ball.extra.copy()

            ball = Ball(
                x=float(cx),
                y=float(cy),
                radius=float(radius),
                tracker_id=tracker_id,
                class_id=class_id,
                confidence=confidence,
                extra=extra,
            )
            balls.append(ball)

        return balls

    def _fill_unmatched_tracks_with_history(
        self,
        unmatched_tracks: List[int],
        tracker_state: TrackerState,
    ):
        """
        Reconstructs metadata (class_id, radius, etc.) for unmatched tracks using TrackerState.

        Args:
            unmatched_tracks: list of tracker_ids that disappeared this frame.
            tracker_state: TrackerState instance containing balls_history.

        Returns:
            List[Ball]: reconstructed balls with last known metadata.
        """

        if tracker_state is None or not tracker_state.get_history():
            return []

        history = tracker_state.get_history()
        reconstructed_balls: List[Ball] = []

        for tracker_id in unmatched_tracks:
            found_ball = None

            # search backwards for the most recent occurrence of this tracker_id
            for past_frame_balls in reversed(history):
                for b in past_frame_balls:
                    if b.tracker_id == tracker_id:
                        found_ball = Ball(
                            x=b.x,
                            y=b.y,
                            radius=b.radius,
                            tracker_id=b.tracker_id,
                            class_id=b.class_id,
                            confidence=b.confidence,
                            extra=b.extra.copy(),
                        )
                        break
                if found_ball:
                    break

            if found_ball:
                reconstructed_balls.append(found_ball)

        return reconstructed_balls

    def _to_sort_input(self, balls: List[Ball]) -> np.ndarray:
        """
        Build Nx5 numpy array: [x1, y1, x2, y2, score] for each ball.
        Ball.x / Ball.y are centers; convert to corners using radius.
        """
        if not balls:
            return np.empty((0, 5), dtype=float)

        rows = []
        for b in balls:
            r = float(b.radius)
            x1 = float(b.x) - r
            y1 = float(b.y) - r
            x2 = float(b.x) + r
            y2 = float(b.y) + r
            score = float(b.confidence) if (b.confidence is not None) else 1.0
            rows.append([x1, y1, x2, y2, score])

        return np.asarray(rows, dtype=float)
