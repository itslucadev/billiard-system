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
from typing import Any, Dict, List, Mapping, Optional, Tuple

import matplotlib
import numpy as np
from supervision import Detections

matplotlib.use("Agg")

import logging

from filterpy.kalman import KalmanFilter

logger = logging.getLogger("SORT")

np.random.seed(0)


def linear_assignment(cost_matrix):
    try:
        import lap

        _, x, y = lap.lapjv(cost_matrix, extend_cost=True)
        return np.array([[y[i], i] for i in x if i >= 0])  #
    except ImportError:
        from scipy.optimize import linear_sum_assignment

        x, y = linear_sum_assignment(cost_matrix)
        return np.array(list(zip(x, y)))


def iou_batch(bb_test, bb_gt):
    """
    From SORT: Computes IOU between two bboxes in the form [x1,y1,x2,y2]
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    o = wh / (
        (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
        + (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])
        - wh
    )
    return o


def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1,y1,x2,y2] and returns z in the form
      [x,y,s,r] where x,y is the centre of the box and s is the scale/area and r is
      the aspect ratio
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h  # scale is just area
    r = w / float(h)
    return np.array([x, y, s, r]).reshape((4, 1))


def convert_x_to_bbox(x, score=None):
    """
    Takes a bounding box in the centre form [x,y,s,r] and returns it in the form
      [x1,y1,x2,y2] where x1,y1 is the top left and x2,y2 is the bottom right
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w
    if score is None:
        return np.array(
            [x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0]
        ).reshape((1, 4))
    else:
        return np.array(
            [x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0, score]
        ).reshape((1, 5))


def bbox_center_distance(bb1, bb2):
    """Berechnet die euklidische Distanz zwischen den Mittelpunkten zweier BBoxen"""
    c1 = np.array([(bb1[0] + bb1[2]) / 2, (bb1[1] + bb1[3]) / 2])
    c2 = np.array([(bb2[0] + bb2[2]) / 2, (bb2[1] + bb2[3]) / 2])
    return np.linalg.norm(c1 - c2)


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
    detections,
    trackers,
    iou_threshold=0.3,
    use_distance_matching=True,
    distance_weight=0.6,
    max_match_distance=100,
):
    if len(trackers) == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(len(detections)),
            np.empty((0, 5), dtype=int),
        )

    iou_matrix = iou_batch(detections, trackers)
    distance_matrix = np.zeros_like(iou_matrix)

    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            distance_matrix[d, t] = bbox_center_distance(det, trk)

    distance_matrix = np.clip(distance_matrix, 0, max_match_distance)
    norm_distance_matrix = distance_matrix / max_match_distance

    # Kombinierte Kostenmatrix
    if use_distance_matching:
        cost_matrix = distance_weight * norm_distance_matrix + (1 - distance_weight) * (
            1 - iou_matrix
        )
    else:
        cost_matrix = 1 - iou_matrix

    matched_indices = linear_assignment(cost_matrix)

    unmatched_detections = []
    for d in range(len(detections)):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)

    unmatched_trackers = []
    for t in range(len(trackers)):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)

    matches = []
    for m in matched_indices:
        d, t = m
        if use_distance_matching:
            if distance_matrix[d, t] > max_match_distance:
                unmatched_detections.append(d)
                unmatched_trackers.append(t)
            else:
                matches.append(m.reshape(1, 2))
        else:
            if iou_matrix[d, t] < iou_threshold:
                unmatched_detections.append(d)
                unmatched_trackers.append(t)
            else:
                matches.append(m.reshape(1, 2))

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)

    logger.debug("🚀 ~ ASSOCIATED DETECTIONS TO TRACKERS")
    logger.debug(f"matched={pformat(matches)}")
    logger.debug(f"unmatched_dets={pformat(np.array(unmatched_detections))}")
    logger.debug(f"unmatched_trks={pformat(np.array(unmatched_trackers))}")
    logger.debug(f"detections={pformat(detections)}")

    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort(object):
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
        self.max_detections_history = 15
        self.trackers = []
        self.detections_history: List[Optional[Detections]] = []
        self.frame_count = 0

    def update(
        self, initial_detections: Detections, dets=np.empty((0, 5))
    ) -> Detections:
        dets, dets_meta = self.supervision_to_sort_input(initial_detections)

        self.frame_count += 1

        self.update_detections_history(initial_detections)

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
                dets,
                trks,
                iou_threshold=self.iou_threshold,
                use_distance_matching=self.use_distance_matching,
                distance_weight=self.distance_weight,
                max_match_distance=self.max_match_distance,
            )
        )

        # Update matched tracker
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])

        # Unmatched → neue Tracker
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :])
            self.trackers.append(trk)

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
                self.trackers.pop(i)

        logger.debug(f"SORT UPDATED: {ret}")

        if len(ret) == 0:
            return Detections.empty()

        tracks = np.concatenate(ret)

        unmatched_tracks_detections = self.fill_unmatched_tracks_with_history(
            unmatched_trks, tracker
        )

        detections = self.sort_tracks_to_supervision(tracks, dets_meta)

        logger.debug(f"Detections:\n{pformat(detections)}")
        logger.debug(
            f"Unmatched Tracks mapped to old detections:\n{pformat(unmatched_tracks_detections)}"
        )

        if len(unmatched_tracks_detections) > 0:
            detections = Detections.merge([detections, unmatched_tracks_detections])

        return detections

    def supervision_to_sort_input(
        self,
        detections: Detections,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if detections is None or len(detections) == 0:
            return np.empty((0, 5), dtype=float), {
                "xyxy": np.empty((0, 4), dtype=float),
                "per_index": [],
            }

        xyxy = np.asarray(detections.xyxy, dtype=float)
        has_conf = (
            hasattr(detections, "confidence") and detections.confidence is not None
        )
        scores = (
            np.asarray(detections.confidence, dtype=float)
            if has_conf
            else np.ones((len(xyxy),), dtype=float)
        )

        dets = np.concatenate([xyxy, scores.reshape(-1, 1)], axis=1)

        data_dict = detections.data if hasattr(detections, "data") else None

        per_index: List[Dict[str, Any]] = []
        for i in range(len(xyxy)):
            meta: Dict[str, Any] = {}
            if isinstance(data_dict, Mapping):
                for k, v in data_dict.items():
                    try:
                        meta_value = v[i]
                    except Exception:
                        meta_value = v
                    meta[k] = meta_value
            per_index.append(meta)

        return dets, {"xyxy": xyxy, "per_index": per_index}

    def sort_tracks_to_supervision(
        self,
        tracks: np.ndarray,
        dets_meta: Dict[str, Any],
        iou_threshold: float = 0.3,
    ) -> Detections:
        if tracks is None or len(tracks) == 0:
            return Detections.empty()

        tracks = np.asarray(tracks, dtype=float)
        tr_xyxy = tracks[:, :4]
        tr_ids = tracks[:, 4].astype(int)

        det_xyxy = np.asarray(dets_meta.get("xyxy", np.empty((0, 4))), dtype=float)
        per_index: List[Dict[str, Any]] = dets_meta.get("per_index", [])

        if len(det_xyxy) > 0:
            iou = iou_batch(tr_xyxy, det_xyxy)
            matches = iou.argmax(axis=1)
            matched_iou = iou[np.arange(len(tr_xyxy)), matches]
        else:
            matches = np.full((len(tr_xyxy),), -1, dtype=int)
            matched_iou = np.zeros((len(tr_xyxy),), dtype=float)

        # Collect all possible metadata keys seen in per_index
        all_keys: List[str] = []
        for meta in per_index:
            for k in meta.keys():
                if k not in all_keys:
                    all_keys.append(k)

        # Preallocate aggregated_data with NaNs to ensure consistent lengths
        aggregated_data: Dict[str, List[Any]] = {
            k: [np.nan] * len(tr_xyxy) for k in all_keys
        }

        # Fill aggregated_data where we have a confident match
        for idx in range(len(tr_xyxy)):
            det_idx = matches[idx]
            if (
                det_idx >= 0
                and matched_iou[idx] >= iou_threshold
                and det_idx < len(per_index)
            ):
                meta: Dict[str, Any] = per_index[det_idx]
                for k, v in meta.items():
                    aggregated_data[k][idx] = v

        dets = Detections(
            xyxy=tr_xyxy.astype(np.float32),
            confidence=np.ones((len(tr_xyxy),), dtype=np.float32),
        )
        dets.tracker_id = tr_ids
        if len(aggregated_data) > 0:
            dets.data = {
                k: np.asarray(v, dtype=object) for k, v in aggregated_data.items()
            }
        return dets

    def update_detections_history(self, detections: Detections):
        self.detections_history.append(detections)
        if len(self.detections_history) > self.max_detections_history:
            self.detections_history.pop(0)

    def fill_unmatched_tracks_with_history(
        self, unmatched_tracks: List[int], tracker: TrackerState
    ):
        """
        Versucht, Metadaten (class_id, radius, etc.) für unmatched tracks aus der detections_history zu rekonstruieren.
        Gibt ein Detections-Objekt mit den rekonstruierten Informationen zurück.
        """

        if self.detections_history is None or len(self.detections_history) == 0:
            return Detections.empty()

        if len(unmatched_tracks) == 0:
            return Detections.empty()

        detections_to_return = Detections.empty()

        for tracker_id in unmatched_tracks:
            for detections in reversed(self.detections_history):
                if detections is None or not detections.tracker_id:
                    continue

                for detection in detections:
                    if detection.tracker_id == tracker_id:
                        detections_to_return = Detections.merge(
                            [detections_to_return, detection]
                        )

                        break

        return detections_to_return
