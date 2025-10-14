import logging
from pathlib import Path

import cv2 as cv
import supervision as sv

from modules import HitDetection, Table, TrackerState
from pipeline import BilliardSystem, GlobalContext
from pipeline.stages import (
    AnnotationStage,
    BallDetectionStage,
    HitDetectionStage,
    TableDetectionStage,
    TrackingStage,
    UndistortStage,
)
from strategies.annotation import (
    CircleAnnotatorStrategy,
    LabelAnnotatorStrategy,
    MotionAnnotatorStrategy,
)
from strategies.ball_detection import (
    DownsamplingStrategy,
    OpenCVBallDetectionStrategy,
)
from strategies.processing import (
    DisplayStrategy,
    SaveVideoStrategy,
    VideoProcessingRunner,
)
from strategies.tracking import SortTrackingStrategy

# -------------------------------------------------------------------
# Setup Logging
# -------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("billiard-system")

SAVE_VIDEO = True
START_FRAME = 0
OUTPUT_DIR = Path("video_results")
VIDEO_PATH = Path("assets/!exercises/0002/success_2.mp4")


# -------------------------------------------------------------------
# Main Entry
# -------------------------------------------------------------------
def main():
    empty_frame = cv.imread("assets/table_gray.png")

    downsampling = DownsamplingStrategy(enabled=False)
    ball_detector = OpenCVBallDetectionStrategy(downsampling=downsampling)

    table = Table(empty_frame)
    tracker_state = TrackerState()
    hit_detector = HitDetection()

    context = GlobalContext(
        table=table,
        tracker_state=tracker_state,
        hit_detector=hit_detector,
    )

    stages = [
        UndistortStage(),
        TableDetectionStage(),
        BallDetectionStage(strategy=ball_detector),
        TrackingStage(
            strategy=SortTrackingStrategy(
                max_age=6000,
                min_hits=10,
                iou_threshold=0.05,
                use_distance_matching=True,
                distance_weight=0.5,
                max_match_distance=250,
            )
        ),
        HitDetectionStage(),
        AnnotationStage(
            annotators=[
                CircleAnnotatorStrategy(),
                LabelAnnotatorStrategy(),
                MotionAnnotatorStrategy(color=(0, 255, 255), thickness=2, scale=1.0),
            ]
        ),
    ]

    # Pipeline aufbauen
    system = BilliardSystem(context, stages)
    logger.info("Billiard system initialized.")

    video_info = sv.VideoInfo.from_video_path(video_path=VIDEO_PATH)
    frame_generator = sv.get_video_frames_generator(
        source_path=VIDEO_PATH, start=START_FRAME
    )

    if SAVE_VIDEO:
        strategy = SaveVideoStrategy(
            video_path=VIDEO_PATH, video_info=video_info, output_dir=OUTPUT_DIR
        )
    else:
        strategy = DisplayStrategy()

    processor = VideoProcessingRunner(strategy)
    processor.run(system, frame_generator)

    logger.info("Processing complete.")


# -------------------------------------------------------------------
# Entry Point
# -------------------------------------------------------------------
if __name__ == "__main__":
    main()
