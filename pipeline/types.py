from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np
import supervision as sv


@dataclass
class FrameBatch:
    frame_bgr: np.ndarray
    frame_index: int
    timestamp_ms: Optional[float] = None


@dataclass
class TableData:
    cropped_frame_bgr: np.ndarray
    crop_bounds_xyxy: Optional[List[int]] = None


@dataclass
class DetectionData:
    detections: sv.Detections = field(default_factory=sv.Detections.empty)


@dataclass
class TrackingData:
    tracked: sv.Detections = field(default_factory=sv.Detections.empty)


@dataclass
class AnnotationData:
    annotated_frame_bgr: np.ndarray


@dataclass
class PipelineContext:
    config: Dict[str, Any]
    frame_count: int = 0
    history_detections: List[sv.Detections] = field(default_factory=list)
    shared: Dict[str, Any] = field(default_factory=dict)

    def push_history(self, dets: Optional[sv.Detections], max_len: int = 120) -> None:
        if dets is None or len(dets) == 0:
            return
        self.history_detections.append(dets)
        if len(self.history_detections) > max_len:
            self.history_detections.pop(0)
