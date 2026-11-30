import logging
from datetime import datetime
from pathlib import Path

import cv2 as cv
import supervision as sv
from tqdm import tqdm

from .base import FrameProcessingStrategy
from .threaded_io import BackgroundWriter, PrefetchingReader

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

        if output_name and output_name != "video":
            timestamp = datetime.now().strftime("%d.%m-%H:%M")
            output_path = Path(output_name)
            if output_path.suffix:
                self.output_name = f"{output_path.stem}_{timestamp}{output_path.suffix}"
            else:
                self.output_name = f"{output_path.stem}_{timestamp}.mp4"
        else:
            self.output_name = output_name or "video"
            if not self.output_name.endswith(".mp4"):
                self.output_name = f"{self.output_name}.mp4"

        self.output_path = self.output_dir / self.output_name

    def run(self, system, frame_generator):
        self.output_dir.mkdir(parents=True, exist_ok=True)

        size = (self.video_info.width, self.video_info.height)

        with sv.VideoSink(
            target_path=str(self.output_path), video_info=self.video_info, codec="avc1"
        ) as sink:

            def write(frame):
                if frame.shape[1::-1] != size:
                    frame = cv.resize(frame, size)
                sink.write_frame(frame)

            with BackgroundWriter(write) as writer:
                with tqdm(total=self.video_info.total_frames - self.start_frame) as pbar:
                    for index, frame in enumerate(PrefetchingReader(frame_generator)):
                        writer.put(system.process_frame(frame, index))
                        pbar.update(1)

        logger.info(f"✅ Video saved successfully: {self.output_path}")
