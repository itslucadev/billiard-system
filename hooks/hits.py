from __future__ import annotations

from typing import List, Dict, Any
import supervision as sv

from hit_detection import HitDetection
from pipeline.types import PipelineContext


class HitsHook:
    def __init__(self, table, cfg: Dict[str, Any]):
        self.detector = HitDetection(table)
        if cfg:
            if 'cushion_margin' in cfg:
                self.detector.cushion_margin = float(cfg['cushion_margin'])
            if 'velocity_threshold' in cfg:
                self.detector.velocity_threshold = float(cfg['velocity_threshold'])
            if 'distance_tolerance' in cfg:
                self.detector.distance_tolerance = float(cfg['distance_tolerance'])

    def on_tracked(self, ctx: PipelineContext, tracked: sv.Detections, frame_idx: int, frame_bgr):
        self.detector.update_position_history(tracked)
        hits = self.detector.detect_hits(tracked, ctx.history_detections, frame_idx, frame_bgr)
        return hits or []
