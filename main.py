import argparse
import logging
from pathlib import Path

import coloredlogs
import cv2 as cv
import supervision as sv

from modules import (
    EpisodeManager,
    ExerciseSetupError,
    ExerciseValidator,
    Table,
    TrackerState,
)
from modules.motion_manager import MotionManager
from pipeline import BilliardSystem, GlobalContext
from pipeline.stages import (
    AnnotationStage,
    BallDetectionStage,
    EpisodeTrackingStage,
    MovementStage,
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
    YOLOBallDetectionStrategy,
)
from strategies.processing import (
    BenchmarkVideoStrategy,
    DisplayStrategy,
    SaveVideoStrategy,
    VideoProcessingRunner,
)
from strategies.tracking import SortTrackingStrategy

logger = logging.getLogger("billiard-system")
coloredlogs.DEFAULT_DATE_FORMAT = "%H:%M:%S"

DEFAULT_VIDEO_PATH = Path("assets/!exercises/0002/success_2.mp4")
DEFAULT_EMPTY_FRAME_PATH = Path("assets/table_gray.png")
DEFAULT_YOLO_MODEL_PATH = Path("strategies/ball_detection/yolo11-billiard-balls.pt")

def parse_args():
    parser = argparse.ArgumentParser(description="Billiard System Video Processing")
    parser.add_argument(
        "--save", action="store_true", help="Save processed video to output directory"
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=DEFAULT_VIDEO_PATH,
        help="Input video path",
    )
    parser.add_argument(
        "--empty-frame-path",
        type=Path,
        default=DEFAULT_EMPTY_FRAME_PATH,
        help="Reference empty-table image path",
    )
    parser.add_argument(
        "--detector",
        choices=["yolo", "opencv"],
        default="yolo",
        help="Ball detection strategy to use",
    )
    parser.add_argument(
        "--yolo-model-path",
        type=Path,
        default=DEFAULT_YOLO_MODEL_PATH,
        help="YOLO ball detection model path",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="Minimum ball detector confidence",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run video without display/save and export benchmark telemetry JSON",
    )
    parser.add_argument(
        "--benchmark-output",
        type=Path,
        default=Path("benchmark_results/current-baseline.json"),
        help="Output path for benchmark telemetry JSON",
    )
    parser.add_argument(
        "--benchmark-max-frames",
        type=int,
        help="Maximum number of frames to process in benchmark mode",
    )
    parser.add_argument(
        "--benchmark-video-output",
        type=Path,
        help="Optional annotated video output for manual benchmark verification",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="Frame number to start processing from (default: 60)",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        help="Output filename for saved video (only valid when --save is used)",
    )
    parser.add_argument(
        "--log-file",
        action="store_true",
        help="Log to file instead of terminal (saves to billiard-system.log)",
    )
    parser.add_argument(
        "--exercise",
        type=str,
        help="Path to exercise JSON file for automatic validation",
    )

    args = parser.parse_args()

    if args.output_name and not args.save:
        parser.error("--output-name can only be used when --save is specified")
    if args.save and args.benchmark:
        parser.error("--save and --benchmark cannot be used together")
    if args.benchmark_max_frames is not None and args.benchmark_max_frames <= 0:
        parser.error("--benchmark-max-frames must be greater than 0")
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between 0.0 and 1.0")
    if not args.video_path.exists():
        parser.error(f"--video-path does not exist: {args.video_path}")
    if not args.empty_frame_path.exists():
        parser.error(f"--empty-frame-path does not exist: {args.empty_frame_path}")
    if args.detector == "yolo" and not args.yolo_model_path.exists():
        parser.error(f"--yolo-model-path does not exist: {args.yolo_model_path}")

    return args


def main():
    args = parse_args()

    if args.log_file:
        logging.basicConfig(
            filename="billiard-system.log",
            filemode="w",
            encoding="utf-8",
            level=logging.DEBUG,
        )
    else:
        coloredlogs.install(
            level="INFO",
            fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    

    if args.detector == "opencv":
        downsampling = DownsamplingStrategy(enabled=True)
        ball_detector = OpenCVBallDetectionStrategy(downsampling=downsampling)
    else:
        ball_detector = YOLOBallDetectionStrategy(
            model_path=str(args.yolo_model_path),
            min_confidence=args.min_confidence,
        )

    empty_frame = cv.imread(str(args.empty_frame_path))
    if empty_frame is None:
        logger.error(f"Failed to load empty frame: {args.empty_frame_path}")
        return

    table = Table(empty_frame)
    tracker_state = TrackerState()
    motion_manager = MotionManager()

    context = GlobalContext(
        table=table,
        tracker_state=tracker_state,
        motion_manager=motion_manager,
        episode_manager=None,
        exercise_validator=None,
    )

    episode_manager = EpisodeManager(table=table, global_context=context)
    context.episode_manager = episode_manager

    exercise_validator = None
    if args.exercise:
        try:
            exercise_validator = ExerciseValidator(
                args.exercise, table, episode_manager
            )
            context.exercise_validator = exercise_validator
            logger.info(f"Exercise validation enabled: {args.exercise}")
        except ExerciseSetupError as e:
            logger.error(f"Failed to load exercise: {e}")
            return

    episode_manager.start()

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
                prediction_max_age=8,
                prediction_min_hits=3,
            )
        ),
        MovementStage(),
        EpisodeTrackingStage(),
        AnnotationStage(
            annotators=[
                CircleAnnotatorStrategy(),
                LabelAnnotatorStrategy(),
                MotionAnnotatorStrategy(),
            ]
        ),
    ]

    system = BilliardSystem(context, stages)

    video_info = sv.VideoInfo.from_video_path(video_path=args.video_path)
    frame_generator = sv.get_video_frames_generator(
        source_path=args.video_path, start=args.start_frame
    )

    if args.benchmark:
        strategy = BenchmarkVideoStrategy(
            video_path=args.video_path,
            video_info=video_info,
            start_frame=args.start_frame,
            output_path=args.benchmark_output,
            max_frames=args.benchmark_max_frames,
            video_output_path=args.benchmark_video_output,
        )
    elif args.save:
        strategy = SaveVideoStrategy(
            video_path=args.video_path,
            video_info=video_info,
            start_frame=args.start_frame,
            output_name=args.output_name,
        )
    else:
        strategy = DisplayStrategy()

    processor = VideoProcessingRunner(strategy)
    processor.run(system, frame_generator)


if __name__ == "__main__":
    main()
