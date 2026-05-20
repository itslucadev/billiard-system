import logging
from pathlib import Path
from typing import Optional

import supervision as sv
from tqdm import tqdm

from benchmark import BenchmarkExporter, BenchmarkRunMetadata
from benchmark.export import video_timestamp_ns

from .base import FrameProcessingStrategy

logger = logging.getLogger("video-benchmark")


class BenchmarkVideoStrategy(FrameProcessingStrategy):
    def __init__(
        self,
        video_path: Path,
        video_info: sv.VideoInfo,
        start_frame: int = 0,
        output_path: Path = Path("benchmark_results/current-baseline.json"),
        max_frames: Optional[int] = None,
    ):
        self.video_path = video_path
        self.video_info = video_info
        self.start_frame = start_frame
        self.output_path = output_path
        self.max_frames = max_frames

    def run(self, system, frame_generator):
        fps = float(self.video_info.fps) if self.video_info.fps else None
        exporter = BenchmarkExporter(
            BenchmarkRunMetadata(
                source_type="video_asset",
                source_path=str(self.video_path),
                start_frame=self.start_frame,
                fps_nominal=fps,
            )
        )

        total_frames = self.video_info.total_frames - self.start_frame
        if self.max_frames is not None:
            total_frames = min(total_frames, self.max_frames)

        with tqdm(total=total_frames) as pbar:
            for offset, frame in enumerate(frame_generator):
                if self.max_frames is not None and offset >= self.max_frames:
                    break

                frame_index = self.start_frame + offset
                timestamp_ns = video_timestamp_ns(frame_index, fps)

                try:
                    record = system.process_frame_record(
                        frame,
                        frame_index,
                        capture_timestamp_ns=timestamp_ns,
                        presentation_timestamp_ns=timestamp_ns,
                    )
                    exporter.add_frame(record)
                except Exception as e:
                    exporter.add_error(
                        frame_index=frame_index,
                        capture_timestamp_ns=timestamp_ns,
                        presentation_timestamp_ns=timestamp_ns,
                        error=e,
                    )
                    logger.exception(
                        f"Benchmark stopped at frame {frame_index}: {e}"
                    )
                    break
                pbar.update(1)

        output_path = exporter.write(self.output_path)
        logger.info(f"Benchmark results saved: {output_path}")
