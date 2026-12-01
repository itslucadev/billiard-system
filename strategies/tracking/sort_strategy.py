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

import logging
from pprint import pformat
from typing import List

import numpy as np
from filterpy.kalman import KalmanFilter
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

logger = logging.getLogger("SORT")

np.random.seed(0)

# A track's ball number counts only when at least this share of its
# confidence-weighted class votes agree. Below that the detector is unsure
# which ball it is, and handing it that ball's ID would be a guess.
MIN_CLASS_SHARE = 0.6

# The detector's classes are ball_01..ball_15 (0..14) and ball_white (15).
WHITE_CLASS_ID = 15
CUE_BALL_ID = 0
# IDs 0-15 are the balls themselves. A ball whose number is unknown or already
# on the table (a second cue ball while lagging, a duplicate box) gets a
# fallback ID from here on.
FIRST_FALLBACK_ID = 16


def ball_number(class_id: int) -> int:
    return CUE_BALL_ID if class_id == WHITE_CLASS_ID else class_id + 1


class KalmanBoxTracker(object):
    def __init__(self, bbox):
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
        # High uncertainty to the unobservable initial velocities
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.kf.x[:4] = convert_bbox_to_z(bbox)
        self.time_since_update = 0
        # Set when the track is confirmed; see SortTrackingStrategy.
        self.id = None
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.confirmed = False
        # Confidence-weighted votes for the detector's ball number.
        self.class_votes = {}

    def update(self, bbox, class_id=None):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(convert_bbox_to_z(bbox))
        self.vote(class_id, bbox[4])

    def vote(self, class_id, confidence):
        if class_id is not None:
            self.class_votes[class_id] = self.class_votes.get(class_id, 0.0) + confidence

    def ball_class(self):
        """The ball number most detections agree on, or None if they disagree."""
        total = sum(self.class_votes.values())
        if total == 0:
            return None
        best = max(self.class_votes, key=self.class_votes.get)
        if self.class_votes[best] / total < MIN_CLASS_SHARE:
            return None
        return best

    def predict(self):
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

    # The gate must see the real distance. Clipping first would make the check
    # below impossible to fail: every detection, however far away, would pass.
    match_distance = distance_matrix.copy()

    # Clip distances to prevent extreme values from dominating
    distance_matrix = np.clip(distance_matrix, 0, max_match_distance)
    norm_distance_matrix = distance_matrix / max_match_distance

    # --- Combined cost matrix --- Low cost → better match
    if use_distance_matching:
        cost_matrix = distance_weight * norm_distance_matrix + (1 - distance_weight) * (
            1 - iou_matrix
        )
        # Pairs outside the gate must lose against every pair inside it.
        # Otherwise the assignment can spend a tracker on a far-away false
        # detection and leave the real ball without a match. Valid costs are
        # in [0, 1], so a penalty of 10 dominates; it stays small enough for
        # lap's integer solver (1e9 overflowed and produced wrong matches).
        cost_matrix[match_distance > max_match_distance] += 10.0
    else:
        cost_matrix = 1 - iou_matrix

    matched_indices = linear_assignment(cost_matrix)
    if matched_indices.ndim == 1:
        matched_indices = matched_indices.reshape(-1, 2)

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

    matches = []
    for m in matched_indices:
        d, t = m

        if (use_distance_matching and match_distance[d, t] > max_match_distance) or (
            not use_distance_matching and iou_matrix[d, t] < iou_threshold
        ):
            unmatched_detections.append(d)
            unmatched_trackers.append(t)
        else:
            matches.append(m.reshape(1, 2))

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
    """SORT with a centre-distance cost instead of IoU-only matching.

    Every unmatched detection starts a track. A track is confirmed and
    reported once it has min_hits total hits (consecutive hits are not
    required: a ball in a tight rack is occluded every few frames). From then
    on it is reported on every frame it is detected. A track that misses more
    than max_age frames is deleted; a later detection is never matched to it
    by position, so a false detection near a lost ball cannot revive it.

    The ID is the ball number (cue ball 0, balls 1-15), taken from the
    detector's class votes when the track is confirmed, and it never changes
    afterwards. A ball therefore keeps its ID across any gap, e.g. the cue
    ball moved by hand after the break or a scratch. If the number is already
    held by a track that is currently missing, that track is the same ball
    seen again: the new track takes over the number and the old one is
    dropped. If it is held by a track that is visible right now, or the
    detector does not agree on a number, the track gets a fallback ID from
    FIRST_FALLBACK_ID upwards.
    """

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
        self.next_fallback_id = FIRST_FALLBACK_ID

    def update(
        self, balls: List[Ball], frame: np.ndarray, tracker: TrackerState
    ) -> Detections:
        input = self._to_sort_input(balls)
        class_ids = [b.class_id for b in balls]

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

        for m in matched:
            self.trackers[m[1]].update(input[m[0], :], class_ids[m[0]])

        # A detection without a track starts a new one. It is only reported
        # after min_hits total hits (see below), so a single false positive
        # cannot appear as a ball.
        for i in unmatched_dets:
            trk = KalmanBoxTracker(input[i, :])
            trk.vote(class_ids[i], input[i, 4])
            self.trackers.append(trk)

        # Total hits, not consecutive ones: a ball in a tight rack is missed
        # every few frames, and a streak counter would never confirm it. A
        # false positive is short-lived and stays below min_hits.
        for trk in list(self.trackers):
            if not trk.confirmed and trk.hits >= self.min_hits:
                trk.confirmed = True
                self._assign_id(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            if trk.confirmed and trk.time_since_update < 1:
                ret.append(np.concatenate((d, [trk.id])).reshape(1, -1))

            i -= 1

            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
                logger.debug(f"Deleted track of ball {trk.id}")

        logger.debug(f"SORT UPDATED: {ret}")

        if len(ret) == 0:
            return Ball.empty()

        tracks = np.concatenate(ret)

        detections = self._sort_tracks_to_balls(tracks, balls)

        return detections

    def _assign_id(self, trk: KalmanBoxTracker) -> None:
        """Give a newly confirmed track its ball number, or a fallback ID."""
        ball_class = trk.ball_class()
        if ball_class is not None:
            number = ball_number(ball_class)
            holder = next(
                (t for t in self.trackers if t is not trk and t.id == number), None
            )
            if holder is None or holder.time_since_update > 0:
                if holder is not None:
                    self.trackers.remove(holder)
                    logger.debug(f"Ball {number} seen again at a new position")
                trk.id = number
                return
        trk.id = self.next_fallback_id
        self.next_fallback_id += 1
        logger.debug(
            f"Fallback ID {trk.id}: ball class {ball_class} is unknown or on the table"
        )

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

        tracks = np.asarray(tracks, dtype=float)
        tr_xyxy = tracks[:, :4]
        tr_ids = tracks[:, 4].astype(int)

        if not current_balls:
            det_xyxy = np.empty((0, 4), dtype=float)
        else:
            det_xyxy = np.array([b.xyxy for b in current_balls], dtype=float)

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

            class_id = None
            confidence = 1.0
            extra = {}

            det_idx = matches[idx]
            if (
                det_idx >= 0
                and matched_iou[idx] >= iou_threshold
                and det_idx < len(current_balls)
            ):
                matched_ball = current_balls[det_idx]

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

    def _to_sort_input(self, balls: List[Ball]) -> np.ndarray:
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
