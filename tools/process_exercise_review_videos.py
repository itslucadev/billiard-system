import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2 as cv


VIDEO_SUFFIXES = {".mp4", ".mov"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Process exercise videos into annotated H.264 review videos."
    )
    parser.add_argument(
        "--exercise-root",
        type=Path,
        default=Path("assets/!exercises"),
        help="Root containing exercise video folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results/exercise_review"),
        help="Directory for benchmark JSON and review videos.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("runs/detect/billiards-reviewed-v1-cpu/weights/best.pt"),
        help="YOLO detector model to use.",
    )
    parser.add_argument(
        "--color-reference",
        type=Path,
        default=Path("assets/table.png"),
        help="Empty-table reference for saturated blue/green cloth videos.",
    )
    parser.add_argument(
        "--gray-reference",
        type=Path,
        default=Path("assets/table_gray.png"),
        help="Empty-table reference for gray cloth videos.",
    )
    parser.add_argument(
        "--gray-saturation-threshold",
        type=float,
        default=50.0,
        help="Central-frame mean saturation below this value uses the gray reference.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.35,
        help="Detector confidence threshold passed to main.py.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional frame cap per video for smoke tests.",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Keep mp4v intermediate videos before H.264 transcoding.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_paths(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, Any]] = []
    videos = collect_videos(args.exercise_root)

    for index, video_path in enumerate(videos, start=1):
        probe = probe_video(video_path)
        reference = choose_reference(args, probe)
        stem = safe_output_stem(video_path, args.exercise_root)

        json_output = args.output_dir / f"{stem}.json"
        intermediate_video = args.output_dir / f"{stem}.mp4v.mp4"
        h264_video = args.output_dir / f"{stem}.h264.mp4"

        print(
            f"[{index}/{len(videos)}] {video_path} "
            f"reference={reference} mean_s={probe['center_mean_saturation']:.1f}"
        )

        run_benchmark(
            video_path=video_path,
            reference=reference,
            model_path=args.model_path,
            min_confidence=args.min_confidence,
            max_frames=args.max_frames,
            json_output=json_output,
            video_output=intermediate_video,
        )
        transcode_h264(intermediate_video, h264_video)

        if not args.keep_intermediate and intermediate_video.exists():
            intermediate_video.unlink()

        manifest.append(
            {
                "video_path": str(video_path),
                "reference_path": str(reference),
                "center_mean_saturation": probe["center_mean_saturation"],
                "fps": probe["fps"],
                "frame_count": probe["frame_count"],
                "benchmark_json": str(json_output),
                "review_video": str(h264_video),
            }
        )
        write_manifest(args.output_dir, manifest)

    write_manifest(args.output_dir, manifest)
    print(f"Manifest written: {args.output_dir / 'manifest.json'}")


def validate_paths(args: argparse.Namespace) -> None:
    for path_name in ("exercise_root", "model_path", "color_reference", "gray_reference"):
        path = getattr(args, path_name)
        if not path.exists():
            raise SystemExit(f"{path_name} does not exist: {path}")


def collect_videos(root: Path) -> List[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )


def probe_video(video_path: Path) -> Dict[str, Any]:
    cap = cv.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    ok, frame = cap.read()
    fps = float(cap.get(cv.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    if not ok:
        raise RuntimeError(f"Could not read first frame: {video_path}")

    height, width = frame.shape[:2]
    crop = frame[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4]
    hsv = cv.cvtColor(crop, cv.COLOR_BGR2HSV)
    center_mean_saturation = float(hsv[:, :, 1].mean())

    return {
        "fps": fps,
        "frame_count": frame_count,
        "center_mean_saturation": center_mean_saturation,
    }


def choose_reference(args: argparse.Namespace, probe: Dict[str, Any]) -> Path:
    if probe["center_mean_saturation"] < args.gray_saturation_threshold:
        return args.gray_reference
    return args.color_reference


def run_benchmark(
    video_path: Path,
    reference: Path,
    model_path: Path,
    min_confidence: float,
    max_frames: Optional[int],
    json_output: Path,
    video_output: Path,
) -> None:
    command = [
        ".venv/bin/python",
        "main.py",
        "--benchmark",
        "--video-path",
        str(video_path),
        "--empty-frame-path",
        str(reference),
        "--yolo-model-path",
        str(model_path),
        "--min-confidence",
        str(min_confidence),
        "--benchmark-output",
        str(json_output),
        "--benchmark-video-output",
        str(video_output),
    ]
    if max_frames is not None:
        command.extend(["--benchmark-max-frames", str(max_frames)])

    subprocess.run(command, check=True)


def transcode_h264(source: Path, destination: Path) -> None:
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-crf",
        "23",
        "-preset",
        "veryfast",
        str(destination),
    ]
    subprocess.run(command, check=True)


def safe_output_stem(video_path: Path, root: Path) -> str:
    relative = video_path.relative_to(root).with_suffix("")
    return "__".join(relative.parts).replace(" ", "_")


def write_manifest(output_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
