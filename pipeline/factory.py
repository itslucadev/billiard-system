from __future__ import annotations

from typing import Any, Dict, List

from .types import PipelineContext
from .engine import Pipeline
from .stages import TableStage, ManualDetector, YoloDetector, TrackerStage, AnnotatorsStage, HooksStage
from table import Table
from trackers.sort_tracker import SORTTracker
from trackers.deepsort_tracker import DeepSORTTracker
from annotators.base import CircleAnnotator, LabelAnnotator, TrajectoryAnnotator
from hooks.hits import HitsHook


def build_context(config: Dict[str, Any]) -> PipelineContext:
    return PipelineContext(config=config)


def build_table_stage(cfg: Dict[str, Any], table: Table) -> TableStage:
    undistort = cfg.get("stages", {}).get("table", {}).get("undistort", True)
    return TableStage(table=table, undistort=undistort)


def build_detector(cfg: Dict[str, Any], table: Table):
    det_cfg = cfg.get("stages", {}).get("detector", {})
    det_type = det_cfg.get("type", "manual").lower()
    if det_type == "manual":
        return ManualDetector(table, det_cfg.get("manual", {}))
    if det_type == "yolo":
        from ultralytics import YOLO
        ycfg = det_cfg.get("yolo", {})
        model = YOLO(ycfg.get("model", "yolov8n.pt"))
        return YoloDetector(model=model, class_ids=ycfg.get("classes"))
    raise ValueError(f"Unknown detector type: {det_type}")


def build_tracker(cfg: Dict[str, Any]):
    tr_cfg = cfg.get("stages", {}).get("tracker", {})
    tr_type = tr_cfg.get("type", "sort").lower()
    if tr_type == "sort":
        return SORTTracker(**tr_cfg.get("sort", {}))
    if tr_type == "deepsort":
        ds = tr_cfg.get("deepsort", {})
        return DeepSORTTracker(
            max_iou_distance=ds.get("max_iou_distance", 0.7),
            max_age=ds.get("max_age", 30),
            n_init=ds.get("n_init", 3),
        )
    raise ValueError(f"Unknown tracker type: {tr_type}")


def build_annotators(cfg: Dict[str, Any]):
    ann_cfg = cfg.get("stages", {}).get("annotators", {})
    enable: List[str] = [*(ann_cfg.get("enable", []) or [])]
    annotators = []
    if "circles" in enable:
        circles = ann_cfg.get("circles", {})
        annotators.append(
            CircleAnnotator(color_bgr=tuple(circles.get("color_bgr", [0, 255, 0])), thickness=circles.get("thickness", 5))
        )
    if "labels" in enable:
        labels = ann_cfg.get("labels", {})
        annotators.append(LabelAnnotator(color_bgr=tuple(labels.get("color_bgr", [255, 0, 0]))))
    if "trajectory" in enable:
        traj = ann_cfg.get("trajectory", {})
        annotators.append(
            TrajectoryAnnotator(
                still_thresh=float(traj.get("still_thresh", 3.0)),
                still_frames=int(traj.get("still_frames", 60)),
                color_bgr=tuple(traj.get("color_bgr", [0, 0, 255])),
                thickness=int(traj.get("thickness", 5)),
            )
        )
    return annotators


def build_pipeline(cfg: Dict[str, Any]) -> tuple[PipelineContext, Pipeline, Table, list, list]:
    ctx = build_context(cfg)
    table = Table()
    table_stage = build_table_stage(cfg, table)
    detector = build_detector(cfg, table)
    tracker = build_tracker(cfg)
    annotators = build_annotators(cfg)
    hooks_cfg = cfg.get("hooks", {})
    hooks_enable: List[str] = [*(hooks_cfg.get("enable", []) or [])]
    hooks = []
    if "hits" in hooks_enable:
        hooks.append(HitsHook(table, hooks_cfg.get("hits", {})))

    def stage_frame(ctx: PipelineContext, frame_batch):
        ctx.frame_count += 1
        return frame_batch

    def stage_table(ctx: PipelineContext, frame_batch):
        return table_stage(ctx, frame_batch)

    def stage_detect(ctx: PipelineContext, table_out):
        return detector(ctx, table_out)

    def stage_track(ctx: PipelineContext, det_out):
        from pipeline.types import TrackingData
        tr_out = tracker.update(det_out.detections)
        from pipeline.types import DetectionData
        ctx.push_history(tr_out)
        return TrackingData(tracked=tr_out)

    def stage_pair(ctx: PipelineContext, table_out):
        return table_out

    def stage_annotate(ctx: PipelineContext, table_out):
        from pipeline.types import AnnotationData, TrackingData
        # We need the latest tracking output; assume last pushed history refers to tracking result
        # Instead, call tracker directly in stage_track
        raise RuntimeError("stage_annotate should be composed differently")

    # Note: We keep annotate and hooks outside to allow flexible composition at call site
    pipe = Pipeline(stages=[stage_frame, stage_table, stage_detect, stage_track])
    return ctx, pipe, table, annotators, hooks
