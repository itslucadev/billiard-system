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
# which ball it is, and handing it another track's ID would be a guess.
MIN_CLASS_SHARE = 0.6


class KalmanBoxTracker(object):
    count = 0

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
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.confirmed = False
        self.reported = False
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

    Every unmatched detection starts a track. A track is reported once it has
    min_hits total hits (consecutive hits are not required: a ball in a tight
    rack is occluded every few frames). Tracks seen during the first min_hits
    frames are reported from the start, and once a track has been reported it
    stays reported on every frame it is detected, so an ID never disappears
    and comes back. A track that misses more than max_age frames is deleted;
    a ball that appears later is never matched to it by position, so a false
    detection near a lost ball cannot revive it.

    Each ball on the table is unique, so a ball keeps its ID across a gap
    through its number: when a new track is confirmed and the detector agrees
    it is the same ball number as a reported track that is currently missing
    (still alive or already deleted), it takes over that ID. This covers a
    ball moved by hand, e.g. the cue ball placed after the break or a scratch.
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
        self.frame_count = 0
        # Ball number -> ID of a reported track that has been deleted.
        self.lost_ids = {}

    def update(
        self, balls: List[Ball], frame: np.ndarray, tracker: TrackerState
    ) -> Detections:
        input = self._to_sort_input(balls)
        class_ids = [b.class_id for b in balls]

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

        for m in matched:
            self.trackers[m[1]].update(input[m[0], :], class_ids[m[0]])

        # A detection without a track starts a new one. It is only reported
        # after min_hits total hits (see below), so a single false positive
        # cannot appear as a ball.
        for i in unmatched_dets:
            trk = KalmanBoxTracker(input[i, :])
            trk.vote(class_ids[i], input[i, 4])
            self.trackers.append(trk)
            logger.debug(f"Created tracker with ID {trk.id + 1}")

        # Total hits, not consecutive ones: a ball in a tight rack is missed
        # every few frames, and a streak counter would never confirm it. A
        # false positive is short-lived and stays below min_hits.
        for trk in list(self.trackers):
            if not trk.confirmed and trk.hits >= self.min_hits:
                trk.confirmed = True
                if not trk.reported:
                    self._reclaim_id(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()[0]
            # A track that has been reported keeps being reported while it is
            # detected. Hiding it again until it reaches min_hits would make
            # the ID vanish for a few frames in the middle of the video.
            if trk.time_since_update < 1 and (
                trk.confirmed or trk.reported or self.frame_count <= self.min_hits
            ):
                trk.reported = True
                ret.append(np.concatenate((d, [trk.id + 1])).reshape(1, -1))

            i -= 1

            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
                ball_class = trk.ball_class()
                if trk.reported and ball_class is not None:
                    self.lost_ids[ball_class] = trk.id
                logger.debug(f"Deleted tracker ID {trk.id + 1}")

        logger.debug(f"SORT UPDATED: {ret}")

        if len(ret) == 0:
            return Ball.empty()

        tracks = np.concatenate(ret)

        detections = self._sort_tracks_to_balls(tracks, balls)

        return detections

    def _reclaim_id(self, trk: KalmanBoxTracker) -> None:
        """Give a newly confirmed track the ID of the same ball if it went missing."""
        ball_class = trk.ball_class()
        if ball_class is None:
            return
        for other in self.trackers:
            if (
                other is not trk
                and other.reported
                and other.time_since_update > 0
                and other.ball_class() == ball_class
            ):
                self.trackers.remove(other)
                self._take_id(trk, other.id)
                return
        if ball_class in self.lost_ids:
            self._take_id(trk, self.lost_ids.pop(ball_class))

    @staticmethod
    def _take_id(trk: KalmanBoxTracker, ball_id: int) -> None:
        logger.debug(f"Tracker ID {trk.id + 1} is ball ID {ball_id + 1} again")
        trk.id = ball_id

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
