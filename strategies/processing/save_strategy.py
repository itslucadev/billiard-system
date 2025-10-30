import logging
from pathlib import Path

import cv2 as cv
import supervision as sv
from tqdm import tqdm

from .base import FrameProcessingStrategy

logger = logging.getLogger("video-save")


class SaveVideoStrategy(FrameProcessingStrategy):
    def __init__(
        self,
        video_path: Path,
        video_info: sv.VideoInfo,
        start_frame: int = 0,
        output_name: str = "video",
    ):
        self.video_path = video_path
        self.start_frame = start_frame
        self.video_info = video_info
        self.output_dir = Path("video_results")
        self.output_name = output_name
        self.output_path = self.output_dir / f"{self.output_name}.mp4"

    def run(self, system, frame_generator):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        with sv.VideoSink(
            target_path=str(self.output_path), video_info=self.video_info, codec="avc1"
        ) as sink:
            with tqdm(total=self.video_info.total_frames - self.start_frame) as pbar:
                for index, frame in enumerate(frame_generator):
                    processed = system.process_frame(frame, index)

                    if processed.shape[:2] != (
                        self.video_info.height,
                        self.video_info.width,
                    ):
                        processed = cv.resize(
                            processed, (self.video_info.width, self.video_info.height)
                        )

                    sink.write_frame(processed)
                    pbar.update(1)

        logger.info(f"✅ Video saved successfully: {self.output_path}")
