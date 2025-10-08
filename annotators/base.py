from __future__ import annotations

from abc import ABC, abstractmethod
import supervision as sv
import numpy as np

from pipeline.types import PipelineContext, TableData, TrackingData, AnnotationData


class Annotator(ABC):
    @abstractmethod
    def annotate(self, ctx: PipelineContext, table: TableData, tracking: TrackingData) -> AnnotationData: ...


class CircleAnnotator(Annotator):
    def __init__(self, color_bgr=(0, 255, 0), thickness=5):
        self.ann = sv.CircleAnnotator(color=sv.Color.from_bgr_tuple(color_bgr), color_lookup=sv.ColorLookup.TRACK, thickness=thickness)

    def annotate(self, ctx: PipelineContext, table: TableData, tracking: TrackingData) -> AnnotationData:
        if tracking.tracked is None or len(tracking.tracked) == 0:
            return AnnotationData(annotated_frame_bgr=table.cropped_frame_bgr)
        out = self.ann.annotate(scene=table.cropped_frame_bgr, detections=tracking.tracked)
        return AnnotationData(annotated_frame_bgr=out)


class LabelAnnotator(Annotator):
    def __init__(self, color_bgr=(255, 0, 0)):
        self.ann = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER, color=sv.Color.from_bgr_tuple(color_bgr), color_lookup=sv.ColorLookup.TRACK)

    def annotate(self, ctx: PipelineContext, table: TableData, tracking: TrackingData) -> AnnotationData:
        if tracking.tracked is None or len(tracking.tracked) == 0:
            return AnnotationData(annotated_frame_bgr=table.cropped_frame_bgr)
        labels = [f"#{tid}" for tid in (tracking.tracked.tracker_id or [])]
        out = self.ann.annotate(scene=table.cropped_frame_bgr, detections=tracking.tracked, labels=labels)
        return AnnotationData(annotated_frame_bgr=out)


class TrajectoryAnnotator(Annotator):
    def __init__(self, still_thresh: float = 3.0, still_frames: int = 60, color_bgr=(0, 0, 255), thickness: int = 5):
        from trajectory_annotator import TrajectoryAnnotator as _T
        self._impl = _T(still_thresh=still_thresh, still_frames=still_frames, thickness=thickness)
        self.color_bgr = color_bgr

    def annotate(self, ctx: PipelineContext, table: TableData, tracking: TrackingData) -> AnnotationData:
        if tracking.tracked is None or len(tracking.tracked) == 0:
            return AnnotationData(annotated_frame_bgr=table.cropped_frame_bgr)
        out = self._impl.annotate(scene=table.cropped_frame_bgr, detections=tracking.tracked, frame_count=ctx.frame_count)
        return AnnotationData(annotated_frame_bgr=out)
