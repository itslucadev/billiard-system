import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from models import Ball
from pipeline import FrameProcessRecord


@dataclass
class BenchmarkRunMetadata:
    source_type: str
    source_path: str
    start_frame: int
    fps_nominal: Optional[float]


class BenchmarkExporter:
    def __init__(self, metadata: BenchmarkRunMetadata):
        self.metadata = metadata
        self.started_ns = time.perf_counter_ns()
        self.records: List[Dict[str, Any]] = []

    def add_frame(self, record: FrameProcessRecord) -> None:
        ctx = record.ctx
        output_shape = (
            list(ctx.annotated.shape) if ctx.annotated is not None else None
        )
        raw_balls = _serialize_balls(ctx.raw_balls)
        filtered_balls = _serialize_balls(ctx.filtered_balls)
        tracked_balls = _serialize_balls(ctx.balls, include_motion=True)

        self.records.append(
            {
                "frame_index": record.index,
                "capture_timestamp_ns": record.capture_timestamp_ns,
                "presentation_timestamp_ns": record.presentation_timestamp_ns,
                "processing_started_ns": record.started_ns,
                "processing_finished_ns": record.finished_ns,
                "processing_duration_ns": record.duration_ns,
                "stage_timings": [
                    {
                        "name": timing.name,
                        "started_ns": timing.started_ns,
                        "finished_ns": timing.finished_ns,
                        "duration_ns": timing.duration_ns,
                    }
                    for timing in record.stage_timings
                ],
                "raw_ball_count": len(ctx.raw_balls),
                "filtered_ball_count": len(ctx.filtered_balls),
                "ball_count": len(ctx.balls),
                "tracker_ids": [
                    int(ball.tracker_id)
                    for ball in ctx.balls
                    if ball.tracker_id is not None
                ],
                "raw_balls": raw_balls,
                "filtered_balls": filtered_balls,
                "balls": tracked_balls,
                "output_shape": output_shape,
                "error": None,
            }
        )

    def add_error(
        self,
        frame_index: int,
        capture_timestamp_ns: Optional[int],
        presentation_timestamp_ns: Optional[int],
        error: Exception,
    ) -> None:
        self.records.append(
            {
                "frame_index": frame_index,
                "capture_timestamp_ns": capture_timestamp_ns,
                "presentation_timestamp_ns": presentation_timestamp_ns,
                "processing_started_ns": None,
                "processing_finished_ns": None,
                "processing_duration_ns": None,
                "stage_timings": [],
                "raw_ball_count": None,
                "filtered_ball_count": None,
                "ball_count": None,
                "tracker_ids": [],
                "raw_balls": [],
                "filtered_balls": [],
                "balls": [],
                "output_shape": None,
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                },
            }
        )

    def write(self, output_path: Path) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        finished_ns = time.perf_counter_ns()

        payload = {
            "schema_version": 3,
            "run": {
                "source_type": self.metadata.source_type,
                "source_path": self.metadata.source_path,
                "start_frame": self.metadata.start_frame,
                "fps_nominal": self.metadata.fps_nominal,
                "started_ns": self.started_ns,
                "finished_ns": finished_ns,
                "duration_ns": finished_ns - self.started_ns,
            },
            "summary": self._summary(),
            "frames": self.records,
        }

        with output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")

        return output_path

    def _summary(self) -> Dict[str, Any]:
        frame_durations = [
            record["processing_duration_ns"]
            for record in self.records
            if record["processing_duration_ns"] is not None
        ]
        stage_durations: Dict[str, List[int]] = {}

        for record in self.records:
            for timing in record["stage_timings"]:
                stage_durations.setdefault(timing["name"], []).append(
                    timing["duration_ns"]
                )

        return {
            "frame_count": len(self.records),
            "successful_frame_count": len(frame_durations),
            "error_count": sum(1 for record in self.records if record["error"]),
            "processing_duration_ns": sum(frame_durations),
            "avg_frame_duration_ns": _mean(frame_durations),
            "p50_frame_duration_ns": _quantile(frame_durations, 0.50),
            "p95_frame_duration_ns": _quantile(frame_durations, 0.95),
            "effective_processing_fps": _fps(frame_durations),
            "stages": {
                name: {
                    "avg_duration_ns": _mean(values),
                    "p50_duration_ns": _quantile(values, 0.50),
                    "p95_duration_ns": _quantile(values, 0.95),
                    "total_duration_ns": sum(values),
                }
                for name, values in stage_durations.items()
            },
        }


def video_timestamp_ns(frame_index: int, fps: Optional[float]) -> Optional[int]:
    if fps is None or fps <= 0:
        return None
    return int((frame_index / fps) * 1_000_000_000)


def _mean(values: List[int]) -> Optional[float]:
    if not values:
        return None
    return statistics.fmean(values)


def _quantile(values: List[int], quantile: float) -> Optional[int]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    sorted_values = sorted(values)
    index = round((len(sorted_values) - 1) * quantile)
    return sorted_values[index]


def _fps(frame_durations_ns: List[int]) -> Optional[float]:
    total_ns = sum(frame_durations_ns)
    if total_ns <= 0:
        return None
    return len(frame_durations_ns) / (total_ns / 1_000_000_000)


def _serialize_balls(
    balls: List[Ball],
    include_motion: bool = False,
) -> List[Dict[str, Any]]:
    serialized = []
    for ball in balls:
        item: Dict[str, Any] = {
            "tracker_id": int(ball.tracker_id)
            if ball.tracker_id is not None
            else None,
            "x": float(ball.x),
            "y": float(ball.y),
            "radius": float(ball.radius),
            "confidence": float(ball.confidence)
            if ball.confidence is not None
            else None,
            "class_id": int(ball.class_id) if ball.class_id is not None else None,
            "evidence": ball.extra.get("evidence", "detection"),
            "missed_frames": int(ball.extra.get("missed_frames", 0)),
            "position_confidence": float(
                ball.extra.get("position_confidence", 1.0)
            ),
        }
        if include_motion:
            item["motion_state"] = str(ball.motion.state)
            item["speed"] = float(ball.motion.speed)
        serialized.append(item)
    return serialized


def frame_label(record: FrameProcessRecord) -> str:
    timestamp = record.presentation_timestamp_ns
    timestamp_s = timestamp / 1_000_000_000 if timestamp is not None else None
    parts = [f"frame={record.index}"]
    if timestamp_s is not None:
        parts.append(f"t={timestamp_s:.3f}s")
    parts.append(f"raw={len(record.ctx.raw_balls)}")
    parts.append(f"filtered={len(record.ctx.filtered_balls)}")
    parts.append(f"tracked={len(record.ctx.balls)}")
    return " | ".join(parts)


def draw_benchmark_overlay(frame: np.ndarray, record: FrameProcessRecord) -> np.ndarray:
    import cv2 as cv

    annotated = frame.copy()
    for ball in record.ctx.raw_balls:
        center = (int(round(ball.x)), int(round(ball.y)))
        radius = max(2, int(round(ball.radius)))
        cv.circle(annotated, center, radius, (0, 255, 255), 2, cv.LINE_AA)
        cv.circle(annotated, center, 3, (0, 255, 255), -1, cv.LINE_AA)

    for ball in record.ctx.filtered_balls:
        center = (int(round(ball.x)), int(round(ball.y)))
        radius = max(2, int(round(ball.radius)))
        cv.circle(annotated, center, radius + 4, (255, 255, 0), 1, cv.LINE_AA)

    for ball in record.ctx.balls:
        if ball.extra.get("evidence") != "prediction":
            continue
        center = (int(round(ball.x)), int(round(ball.y)))
        radius = max(2, int(round(ball.radius)))
        missed_frames = int(ball.extra.get("missed_frames", 0))
        cv.circle(annotated, center, radius + 8, (255, 0, 255), 3, cv.LINE_AA)
        cv.putText(
            annotated,
            f"P{missed_frames}",
            (center[0] + radius + 10, center[1] - radius - 8),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 255),
            2,
            cv.LINE_AA,
        )

    cv.putText(
        annotated,
        frame_label(record),
        (16, 36),
        cv.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        3,
        cv.LINE_AA,
    )
    cv.putText(
        annotated,
        frame_label(record),
        (16, 36),
        cv.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        1,
        cv.LINE_AA,
    )
    return annotated
