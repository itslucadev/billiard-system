from __future__ import annotations

from typing import Any
import numpy as np
import supervision as sv

from .types import FrameBatch, TableData, DetectionData, TrackingData, AnnotationData, PipelineContext
from .interfaces import ITableProcessor, IDetector, ITracker, IAnnotator
from utils import get_undistorted_remapped_frame, convert_to_supervision_detections
from table import Table


class TableStage:
    def __init__(self, table: Table, undistort: bool = True):
        self.table = table
        self.undistort = undistort

    def __call__(self, ctx: PipelineContext, frame: FrameBatch) -> TableData:
        img = frame.frame_bgr
        if self.undistort:
            img = get_undistorted_remapped_frame(img)
        cropped = self.table.crop_to_table(img)
        return TableData(cropped_frame_bgr=cropped)


class ManualDetector:
    def __init__(self, table: Table, cfg: dict):
        self.table = table
        self.cfg = cfg
        m = cfg or {}
        self.table.diff_threshold = int(m.get("diff_threshold", self.table.diff_threshold))
        self.table.blur_kernel = int(m.get("blur_kernel", self.table.blur_kernel))
        self.table.morph_open_kernel = int(m.get("morph_open_kernel", self.table.morph_open_kernel))
        self.table.min_area = int(m.get("min_area", self.table.min_area))
        self.table.min_dist = int(m.get("minDist", m.get("min_dist", self.table.min_dist)))
        self.table.min_radius = int(m.get("min_radius", self.table.min_radius))
        self.table.max_radius = int(m.get("max_radius", self.table.max_radius))
        h = m.get("hough", {})
        self.table.hough_param1 = int(h.get("param1", self.table.hough_param1))
        self.table.hough_param2 = int(h.get("param2", self.table.hough_param2))

    def __call__(self, ctx: PipelineContext, table_data: TableData) -> DetectionData:
        circles = self.table.detect_balls(table_data.cropped_frame_bgr)
        dets = convert_to_supervision_detections(circles)
        return DetectionData(detections=dets)


class YoloDetector:
    def __init__(self, model: Any, class_ids=None):
        self.model = model
        self.class_ids = class_ids

    def __call__(self, ctx: PipelineContext, table_data: TableData) -> DetectionData:
        img = table_data.cropped_frame_bgr
        results = self.model(img, verbose=False)
        boxes = results[0].boxes.xyxy.cpu().numpy() if len(results) else np.empty((0, 4))
        conf = results[0].boxes.conf.cpu().numpy() if len(results) else np.empty((0,))
        dets = sv.Detections(xyxy=boxes.astype(np.float32), confidence=conf.astype(np.float32))
        return DetectionData(detections=dets)


class TrackerStage:
    def __init__(self, tracker_impl):
        self.tracker_impl = tracker_impl

    def __call__(self, ctx: PipelineContext, dets: DetectionData) -> TrackingData:
        tracked = self.tracker_impl.update(dets.detections)
        ctx.push_history(tracked)
        return TrackingData(tracked=tracked)


class AnnotatorsStage:
    def __init__(self, annotators: list[IAnnotator]):
        self.annotators = annotators

    def __call__(self, ctx: PipelineContext, pair: tuple[TableData, TrackingData]) -> AnnotationData:
        table_data, tracking = pair
        frame = table_data.cropped_frame_bgr
        for ann in self.annotators:
            out = ann.annotate(ctx, table_data, tracking)
            frame = out.annotated_frame_bgr
        return AnnotationData(annotated_frame_bgr=frame)


class HooksStage:
    def __init__(self, hooks: list):
        self.hooks = hooks

    def __call__(self, ctx: PipelineContext, table_and_tracking: tuple[TableData, TrackingData]):
        table_data, tracking = table_and_tracking
        for h in self.hooks:
            try:
                if hasattr(h, 'on_tracked'):
                    h.on_tracked(ctx, tracking.tracked, ctx.frame_count, table_data.cropped_frame_bgr)
            except Exception:
                pass
        return table_data, tracking
