from __future__ import annotations

from typing import Any
import numpy as np
import supervision as sv

from deep_sort import nn_matching
from deep_sort.tracker import Tracker as _DS_Tracker
from deep_sort.detection import Detection


class DeepSORTTracker:
    def __init__(self, max_iou_distance=0.7, max_age=30, n_init=3, matching_threshold=0.2):
        metric = nn_matching.NearestNeighborDistanceMetric("cosine", matching_threshold, None)
        self.tracker = _DS_Tracker(metric, max_iou_distance=max_iou_distance, max_age=max_age, n_init=n_init)

    def update(self, detections: sv.Detections) -> sv.Detections:
        if detections is None or len(detections) == 0:
            self.tracker.predict()
            self.tracker.update([])
            return sv.Detections.empty()

        self.tracker.predict()

        dets_ds = []
        for i in range(len(detections)):
            xyxy = detections.xyxy[i].astype(float)
            feature = np.zeros((128,), dtype=float)
            d = Detection(xyxy, 1.0, feature)
            d.class_id = getattr(detections, "class_id", [None] * len(detections))[i] if hasattr(detections, "class_id") else None
            d.class_name = getattr(detections, "class_name", [None] * len(detections))[i] if hasattr(detections, "class_name") else None
            d.radius = getattr(detections, "data", {}).get("radius", [None] * len(detections))[i] if hasattr(detections, "data") else None
            dets_ds.append(d)

        self.tracker.update(dets_ds)

        tr_xyxy = []
        tr_ids = []
        data = {}
        for t in self.tracker.tracks:
            if not t.is_confirmed() or t.time_since_update > 1:
                continue
            x1, y1, x2, y2 = t.to_tlbr()
            tr_xyxy.append([x1, y1, x2, y2])
            tr_ids.append(t.track_id)
        if len(tr_xyxy) == 0:
            return sv.Detections.empty()
        out = sv.Detections(xyxy=np.array(tr_xyxy, dtype=np.float32), confidence=np.ones((len(tr_xyxy),), dtype=np.float32))
        out.tracker_id = np.array(tr_ids, dtype=int)
        return out
