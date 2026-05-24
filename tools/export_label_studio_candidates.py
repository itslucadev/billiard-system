import argparse
import glob
import hashlib
import json
import logging
import math
import sys
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import coloredlogs
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules import Table, TrackerState
from modules.motion_manager import MotionManager
from pipeline import Ctx, GlobalContext
from pipeline.stages import BallDetectionStage, TableDetectionStage, UndistortStage
from strategies.ball_detection import YOLOBallDetectionStrategy

logger = logging.getLogger("label-studio-export")

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export billiard ball labeling candidates for Label Studio."
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        action="append",
        default=[],
        help="Specific video to sample. Can be passed multiple times.",
    )
    parser.add_argument(
        "--video-glob",
        action="append",
        default=[],
        help="Glob for videos to sample, for example 'assets/**/*.mp4'.",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        action="append",
        default=[],
        help="Benchmark JSON to mine hard-case frame indices from.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output dataset directory.",
    )
    parser.add_argument(
        "--empty-frame-path",
        type=Path,
        default=Path("assets/table.png"),
        help="Reference empty-table image path for saturated blue/green cloth videos.",
    )
    parser.add_argument(
        "--gray-empty-frame-path",
        type=Path,
        default=Path("assets/table_gray.png"),
        help="Reference empty-table image path for gray cloth videos.",
    )
    parser.add_argument(
        "--reference-selection",
        choices=["auto", "fixed"],
        default="auto",
        help=(
            "Select table reference per video from cloth color, or always use "
            "--empty-frame-path."
        ),
    )
    parser.add_argument(
        "--gray-saturation-threshold",
        type=float,
        default=50.0,
        help="Central-frame mean saturation below this value uses the gray reference.",
    )
    parser.add_argument(
        "--yolo-model-path",
        type=Path,
        default=Path("yolo_detection/detection-v1/weights/best.mlpackage"),
        help="YOLO model used to create prelabels.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.25,
        help="Minimum confidence for YOLO prelabels.",
    )
    parser.add_argument(
        "--frames-per-video",
        type=int,
        default=40,
        help="Uniform frames sampled from each video.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        help="Maximum number of videos to process.",
    )
    parser.add_argument(
        "--max-benchmark-frames-per-video",
        type=int,
        default=80,
        help="Maximum benchmark-mined hard-case frames to add per video.",
    )
    parser.add_argument(
        "--start-percent",
        type=float,
        default=0.05,
        help="Skip this fraction at the beginning of each video.",
    )
    parser.add_argument(
        "--end-percent",
        type=float,
        default=0.95,
        help="Stop sampling at this fraction of each video.",
    )
    parser.add_argument(
        "--local-files-prefix",
        default="file://",
        help=(
            "Prefix for Label Studio image URLs. Use file:// for local imports or "
            "'/data/local-files/?d=' when Label Studio local file serving is configured."
        ),
    )
    parser.add_argument(
        "--image-format",
        choices=["jpg", "png"],
        default="jpg",
        help="Image format for exported frames.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=92,
        help="JPEG quality when --image-format jpg is used.",
    )
    parser.add_argument(
        "--include-calibration",
        action="store_true",
        help="Include camera calibration videos.",
    )
    parser.add_argument(
        "--allow-source-shape-mismatch",
        action="store_true",
        help=(
            "Export frames whose source video dimensions differ from the empty-table "
            "reference. Leave disabled when using a fixed table calibration."
        ),
    )
    parser.add_argument(
        "--min-warped-width",
        type=int,
        default=1000,
        help="Reject warped table frames narrower than this many pixels.",
    )
    parser.add_argument(
        "--min-warped-height",
        type=int,
        default=500,
        help="Reject warped table frames shorter than this many pixels.",
    )
    parser.add_argument(
        "--min-warped-aspect",
        type=float,
        default=1.6,
        help="Reject warped table frames below this width/height ratio.",
    )
    parser.add_argument(
        "--max-warped-aspect",
        type=float,
        default=2.4,
        help="Reject warped table frames above this width/height ratio.",
    )
    parser.add_argument(
        "--max-black-pixel-ratio",
        type=float,
        default=0.18,
        help="Reject warped table frames with too much near-black content.",
    )
    args = parser.parse_args()

    if args.frames_per_video < 0:
        parser.error("--frames-per-video must be >= 0")
    if args.max_benchmark_frames_per_video < 0:
        parser.error("--max-benchmark-frames-per-video must be >= 0")
    if not args.video_path and not args.video_glob and not args.benchmark_json:
        parser.error("Provide --video-path, --video-glob, or --benchmark-json")
    if not args.empty_frame_path.exists():
        parser.error(f"--empty-frame-path does not exist: {args.empty_frame_path}")
    if args.reference_selection == "auto" and not args.gray_empty_frame_path.exists():
        parser.error(
            f"--gray-empty-frame-path does not exist: {args.gray_empty_frame_path}"
        )
    if not args.yolo_model_path.exists():
        parser.error(f"--yolo-model-path does not exist: {args.yolo_model_path}")
    if not 0 <= args.start_percent <= 1:
        parser.error("--start-percent must be between 0 and 1")
    if not 0 <= args.end_percent <= 1:
        parser.error("--end-percent must be between 0 and 1")
    if args.start_percent >= args.end_percent:
        parser.error("--start-percent must be smaller than --end-percent")
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    if args.min_warped_width <= 0 or args.min_warped_height <= 0:
        parser.error("--min-warped-width and --min-warped-height must be > 0")
    if args.min_warped_aspect <= 0 or args.max_warped_aspect <= 0:
        parser.error("--min-warped-aspect and --max-warped-aspect must be > 0")
    if args.min_warped_aspect >= args.max_warped_aspect:
        parser.error("--min-warped-aspect must be smaller than --max-warped-aspect")
    if not 0 <= args.max_black_pixel_ratio <= 1:
        parser.error("--max-black-pixel-ratio must be between 0 and 1")
    if not 0 <= args.gray_saturation_threshold <= 255:
        parser.error("--gray-saturation-threshold must be between 0 and 255")

    return args


def main() -> None:
    coloredlogs.install(
        level="INFO",
        fmt="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()

    benchmark_candidates = load_benchmark_candidates(args.benchmark_json)
    videos = collect_videos(args, benchmark_candidates)
    if args.max_videos is not None:
        videos = videos[: args.max_videos]

    args.output.mkdir(parents=True, exist_ok=True)
    image_dir = args.output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    detector = YOLOBallDetectionStrategy(
        model_path=str(args.yolo_model_path),
        min_confidence=args.min_confidence,
    )
    stages = [
        UndistortStage(),
        TableDetectionStage(),
        BallDetectionStage(strategy=detector),
    ]

    tasks: List[Dict[str, Any]] = []
    metadata_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    reference_cache: Dict[Path, np.ndarray] = {}

    for video_path in videos:
        reference_path, reference_probe = choose_empty_frame_path(args, video_path)
        logger.info(
            f"Sampling video: {video_path} "
            f"reference={reference_path} "
            f"mean_s={reference_probe.get('center_mean_saturation')}"
        )
        empty_frame = load_empty_frame(reference_path, reference_cache)
        table = Table(empty_frame)
        context = GlobalContext(
            table=table,
            tracker_state=TrackerState(),
            motion_manager=MotionManager(),
            episode_manager=None,
            exercise_validator=None,
        )
        context.image_format = args.image_format
        context.jpeg_quality = args.jpeg_quality
        context.empty_frame_path = reference_path
        context.reference_probe = reference_probe

        frame_reasons = choose_frame_indices(
            video_path=video_path,
            args=args,
            benchmark_candidates=benchmark_candidates,
        )

        for frame_index in sorted(frame_reasons):
            try:
                export_frame(
                    args=args,
                    video_path=video_path,
                    frame_index=frame_index,
                    reasons=sorted(frame_reasons[frame_index]),
                    context=context,
                    stages=stages,
                    image_dir=image_dir,
                    tasks=tasks,
                    metadata_rows=metadata_rows,
                    rejected_rows=rejected_rows,
                    local_files_prefix=args.local_files_prefix,
                )
            except Exception as e:
                logger.warning(
                    f"Skipping {video_path} frame {frame_index}: {type(e).__name__}: {e}"
                )

    write_outputs(args.output, tasks, metadata_rows, rejected_rows)
    logger.info(f"Exported {len(tasks)} Label Studio tasks to {args.output}")
    logger.info(f"Rejected {len(rejected_rows)} candidate frames")


def collect_videos(
    args: argparse.Namespace,
    benchmark_candidates: Dict[Path, Dict[int, Set[str]]],
) -> List[Path]:
    videos: Set[Path] = set()

    for video_path in args.video_path:
        videos.add(video_path)

    for pattern in args.video_glob:
        for match in glob.glob(pattern, recursive=True):
            path = Path(match)
            if path.suffix.lower() in VIDEO_SUFFIXES:
                videos.add(path)

    videos.update(benchmark_candidates)

    filtered = []
    for video in videos:
        if not video.exists():
            logger.warning(f"Video does not exist, skipping: {video}")
            continue
        if not args.include_calibration and "camera-calibration" in video.parts:
            continue
        filtered.append(video)

    return sorted(filtered, key=lambda p: str(p).lower())


def choose_empty_frame_path(
    args: argparse.Namespace,
    video_path: Path,
) -> tuple[Path, Dict[str, Any]]:
    if args.reference_selection == "fixed":
        return args.empty_frame_path, {"selection": "fixed"}

    probe = probe_video_reference(video_path)
    if probe["center_mean_saturation"] < args.gray_saturation_threshold:
        probe["selection"] = "auto_gray"
        return args.gray_empty_frame_path, probe

    probe["selection"] = "auto_color"
    return args.empty_frame_path, probe


def probe_video_reference(video_path: Path) -> Dict[str, Any]:
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for reference probing: {video_path}")

    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read first frame for reference probing: {video_path}")
    finally:
        cap.release()

    height, width = frame.shape[:2]
    crop = frame[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)
    return {
        "center_mean_saturation": float(hsv[:, :, 1].mean()),
    }


def load_empty_frame(
    reference_path: Path,
    reference_cache: Dict[Path, np.ndarray],
) -> np.ndarray:
    resolved = reference_path.resolve()
    if resolved not in reference_cache:
        empty_frame = cv.imread(str(resolved))
        if empty_frame is None:
            raise RuntimeError(f"Failed to load empty frame: {reference_path}")
        reference_cache[resolved] = empty_frame

    return reference_cache[resolved]


def load_benchmark_candidates(
    benchmark_paths: Iterable[Path],
) -> Dict[Path, Dict[int, Set[str]]]:
    candidates: Dict[Path, Dict[int, Set[str]]] = defaultdict(lambda: defaultdict(set))

    for benchmark_path in benchmark_paths:
        with benchmark_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        source_path = Path(payload["run"]["source_path"])
        max_filtered_count = max(
            (
                frame.get("filtered_ball_count") or 0
                for frame in payload.get("frames", [])
                if not frame.get("error")
            ),
            default=0,
        )

        for frame in payload.get("frames", []):
            if frame.get("error"):
                continue
            frame_index = int(frame["frame_index"])

            if any(
                ball.get("evidence") == "prediction"
                for ball in frame.get("balls", [])
            ):
                candidates[source_path][frame_index].add("prediction_bridge")

            if (frame.get("raw_ball_count") or 0) > (
                frame.get("filtered_ball_count") or 0
            ):
                candidates[source_path][frame_index].add("duplicate_raw_detection")

            if (frame.get("filtered_ball_count") or 0) < max_filtered_count:
                candidates[source_path][frame_index].add("low_detector_count")

    return candidates


def choose_frame_indices(
    video_path: Path,
    args: argparse.Namespace,
    benchmark_candidates: Dict[Path, Dict[int, Set[str]]],
) -> Dict[int, Set[str]]:
    frame_count = get_frame_count(video_path)
    frame_reasons: Dict[int, Set[str]] = defaultdict(set)

    if args.frames_per_video > 0 and frame_count > 0:
        start = math.floor(frame_count * args.start_percent)
        end = max(start, math.floor(frame_count * args.end_percent) - 1)
        count = min(args.frames_per_video, max(1, end - start + 1))
        for frame_index in np.linspace(start, end, count, dtype=int):
            frame_reasons[int(frame_index)].add("uniform_sample")

    for path, candidates in benchmark_candidates.items():
        if path.resolve() == video_path.resolve():
            items = sorted(candidates.items())
            if args.max_benchmark_frames_per_video == 0:
                items = []
            elif len(items) > args.max_benchmark_frames_per_video:
                selected_indices = np.linspace(
                    0,
                    len(items) - 1,
                    args.max_benchmark_frames_per_video,
                    dtype=int,
                )
                items = [items[int(index)] for index in selected_indices]

            for frame_index, reasons in items:
                frame_reasons[frame_index].update(reasons)

    return frame_reasons


def export_frame(
    args: argparse.Namespace,
    video_path: Path,
    frame_index: int,
    reasons: List[str],
    context: GlobalContext,
    stages: List[Any],
    image_dir: Path,
    tasks: List[Dict[str, Any]],
    metadata_rows: List[Dict[str, Any]],
    rejected_rows: List[Dict[str, Any]],
    local_files_prefix: str,
) -> None:
    frame = read_frame(video_path, frame_index)
    ctx = Ctx(index=frame_index, original_frame=frame)
    for stage in stages:
        ctx = stage.process(ctx, context)
        if stage.name == "undistort":
            undistorted_shape = ctx.original_frame.shape[:2]
            reference_shape = context.table.empty_frame.shape[:2]
            if (
                not args.allow_source_shape_mismatch
                and undistorted_shape != reference_shape
            ):
                append_rejection(
                    rejected_rows,
                    video_path=video_path,
                    frame_index=frame_index,
                    reasons=reasons,
                    rejection_reasons=["source_shape_mismatch"],
                    metrics={
                        "source_shape": list(frame.shape[:2]),
                        "undistorted_shape": list(undistorted_shape),
                        "reference_shape": list(reference_shape),
                    },
                )
                return

    if ctx.warped_frame is None:
        raise RuntimeError("Pipeline did not produce a warped frame")

    quality = assess_warped_frame_quality(
        ctx.warped_frame,
        min_width=args.min_warped_width,
        min_height=args.min_warped_height,
        min_aspect=args.min_warped_aspect,
        max_aspect=args.max_warped_aspect,
        max_black_pixel_ratio=args.max_black_pixel_ratio,
    )
    if quality.rejection_reasons:
        append_rejection(
            rejected_rows,
            video_path=video_path,
            frame_index=frame_index,
            reasons=reasons,
            rejection_reasons=quality.rejection_reasons,
            metrics=quality.metrics,
        )
        return

    stem = safe_stem(video_path)
    image_name = f"{stem}_frame_{frame_index:06d}.png"
    if getattr(context, "image_format", None):
        image_name = f"{stem}_frame_{frame_index:06d}.{context.image_format}"
    image_path = image_dir / image_name
    write_image(image_path, ctx.warped_frame, context)

    task = {
        "data": {
            "image": f"{local_files_prefix}{image_path.resolve()}",
            "video_path": str(video_path),
            "frame_index": frame_index,
            "selection_reasons": reasons,
            "empty_frame_path": str(getattr(context, "empty_frame_path", "")),
            "reference_probe": getattr(context, "reference_probe", {}),
        },
        "predictions": [
            {
                "model_version": "current-yolo-prelabels",
                "score": average_confidence(ctx.filtered_balls),
                "result": label_studio_results(
                    balls=ctx.filtered_balls,
                    image_width=ctx.warped_frame.shape[1],
                    image_height=ctx.warped_frame.shape[0],
                ),
            }
        ],
    }
    tasks.append(task)

    metadata_rows.append(
        {
            "image": str(image_path),
            "video_path": str(video_path),
            "frame_index": frame_index,
            "selection_reasons": reasons,
            "empty_frame_path": str(getattr(context, "empty_frame_path", "")),
            "reference_probe": getattr(context, "reference_probe", {}),
            "raw_ball_count": len(ctx.raw_balls),
            "filtered_ball_count": len(ctx.filtered_balls),
            "prelabel_confidences": [
                ball.confidence for ball in ctx.filtered_balls
            ],
            "quality_metrics": quality.metrics,
        }
    )


class FrameQuality:
    def __init__(self, rejection_reasons: List[str], metrics: Dict[str, Any]):
        self.rejection_reasons = rejection_reasons
        self.metrics = metrics


def assess_warped_frame_quality(
    image: np.ndarray,
    min_width: int,
    min_height: int,
    min_aspect: float,
    max_aspect: float,
    max_black_pixel_ratio: float,
) -> FrameQuality:
    height, width = image.shape[:2]
    aspect = width / height if height else 0.0
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    black_pixel_ratio = float(np.mean(gray < 12))
    mean_luma = float(np.mean(gray))

    rejection_reasons = []
    if width < min_width:
        rejection_reasons.append("warped_width_too_small")
    if height < min_height:
        rejection_reasons.append("warped_height_too_small")
    if aspect < min_aspect:
        rejection_reasons.append("warped_aspect_too_narrow")
    if aspect > max_aspect:
        rejection_reasons.append("warped_aspect_too_wide")
    if black_pixel_ratio > max_black_pixel_ratio:
        rejection_reasons.append("too_much_black_content")

    return FrameQuality(
        rejection_reasons=rejection_reasons,
        metrics={
            "warped_width": width,
            "warped_height": height,
            "warped_aspect": aspect,
            "black_pixel_ratio": black_pixel_ratio,
            "mean_luma": mean_luma,
        },
    )


def append_rejection(
    rejected_rows: List[Dict[str, Any]],
    video_path: Path,
    frame_index: int,
    reasons: List[str],
    rejection_reasons: List[str],
    metrics: Dict[str, Any],
) -> None:
    rejected_rows.append(
        {
            "video_path": str(video_path),
            "frame_index": frame_index,
            "selection_reasons": reasons,
            "rejection_reasons": rejection_reasons,
            "metrics": metrics,
        }
    )


def label_studio_results(balls, image_width: int, image_height: int) -> List[Dict[str, Any]]:
    results = []
    for ball in balls:
        x1 = max(0.0, float(ball.x - ball.radius))
        y1 = max(0.0, float(ball.y - ball.radius))
        x2 = min(float(image_width), float(ball.x + ball.radius))
        y2 = min(float(image_height), float(ball.y + ball.radius))
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)

        results.append(
            {
                "id": uuid.uuid4().hex[:10],
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "score": ball.confidence,
                "value": {
                    "x": (x1 / image_width) * 100,
                    "y": (y1 / image_height) * 100,
                    "width": (width / image_width) * 100,
                    "height": (height / image_height) * 100,
                    "rotation": 0,
                    "rectanglelabels": ["ball"],
                },
            }
        )
    return results


def read_frame(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_index}")
        return frame
    finally:
        cap.release()


def write_image(path: Path, image: np.ndarray, context: GlobalContext) -> None:
    image_format = getattr(context, "image_format", "png")
    if image_format == "jpg":
        quality = int(getattr(context, "jpeg_quality", 92))
        cv.imwrite(str(path), image, [cv.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv.imwrite(str(path), image)


def get_frame_count(video_path: Path) -> int:
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning(f"Could not open video for frame count: {video_path}")
        return 0
    try:
        return int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()


def average_confidence(balls) -> float:
    confidences = [ball.confidence for ball in balls if ball.confidence is not None]
    if not confidences:
        return 0.0
    return float(sum(confidences) / len(confidences))


def write_outputs(
    output: Path,
    tasks: List[Dict[str, Any]],
    metadata_rows: List[Dict[str, Any]],
    rejected_rows: List[Dict[str, Any]],
) -> None:
    with (output / "tasks.json").open("w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2)
        f.write("\n")

    with (output / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for row in metadata_rows:
            f.write(json.dumps(row) + "\n")

    with (output / "rejected.jsonl").open("w", encoding="utf-8") as f:
        for row in rejected_rows:
            f.write(json.dumps(row) + "\n")

    rejection_counts: Dict[str, int] = defaultdict(int)
    for row in rejected_rows:
        for reason in row["rejection_reasons"]:
            rejection_counts[reason] += 1

    with (output / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "task_count": len(tasks),
                "rejected_count": len(rejected_rows),
                "rejection_counts": dict(sorted(rejection_counts.items())),
            },
            f,
            indent=2,
        )
        f.write("\n")

    with (output / "label_config.xml").open("w", encoding="utf-8") as f:
        f.write(
            '<View>\n'
            '  <Image name="image" value="$image"/>\n'
            '  <RectangleLabels name="label" toName="image">\n'
            '    <Label value="ball" background="#00B8D4"/>\n'
            '  </RectangleLabels>\n'
            '</View>\n'
        )


def safe_stem(video_path: Path) -> str:
    readable_stem = "_".join(video_path.with_suffix("").parts[-4:]).replace(
        "!", "exercise"
    )
    path_hash = hashlib.sha1(str(video_path).encode("utf-8")).hexdigest()[:8]
    return f"{readable_stem}_{path_hash}"


if __name__ == "__main__":
    main()
