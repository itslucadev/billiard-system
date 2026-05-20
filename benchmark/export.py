import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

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
                "ball_count": len(ctx.balls),
                "tracker_ids": [
                    int(ball.tracker_id)
                    for ball in ctx.balls
                    if ball.tracker_id is not None
                ],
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
                "ball_count": None,
                "tracker_ids": [],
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
            "schema_version": 1,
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
