import logging
from pathlib import Path
from typing import Optional

import cv2 as cv
import supervision as sv
from tqdm import tqdm

from benchmark import BenchmarkExporter, BenchmarkRunMetadata
from benchmark.export import draw_benchmark_overlay, video_timestamp_ns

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
        video_output_path: Optional[Path] = None,
    ):
        self.video_path = video_path
        self.video_info = video_info
        self.start_frame = start_frame
        self.output_path = output_path
        self.max_frames = max_frames
        self.video_output_path = video_output_path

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

        video_writer = None

        with tqdm(total=total_frames) as pbar:
            try:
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
                        if self.video_output_path is not None:
                            video_writer = self._write_verification_frame(
                                record, video_writer, fps
                            )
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
            finally:
                if video_writer is not None:
                    video_writer.release()

        output_path = exporter.write(self.output_path)
        logger.info(f"Benchmark results saved: {output_path}")
        if self.video_output_path is not None:
            logger.info(f"Benchmark verification video saved: {self.video_output_path}")

    def _write_verification_frame(self, record, video_writer, fps):
        frame = record.ctx.annotated
        if frame is None:
            return video_writer

        frame = draw_benchmark_overlay(frame, record)

        if video_writer is None:
            self.video_output_path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            output_fps = fps if fps is not None and fps > 0 else 30.0
            fourcc = cv.VideoWriter_fourcc(*"mp4v")
            video_writer = cv.VideoWriter(
                str(self.video_output_path),
                fourcc,
                output_fps,
                (width, height),
            )
            if not video_writer.isOpened():
                raise RuntimeError(
                    f"Failed to open benchmark video writer: {self.video_output_path}"
                )

        video_writer.write(frame)
        return video_writer
