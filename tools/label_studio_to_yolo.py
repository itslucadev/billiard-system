import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


LABELS = ["ball"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Label Studio object-detection JSON to YOLO format."
    )
    parser.add_argument(
        "--label-studio-json",
        type=Path,
        required=True,
        help="Label Studio JSON export after manual review.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output Ultralytics dataset directory.",
    )
    parser.add_argument(
        "--use-predictions",
        action="store_true",
        help="Use prediction prelabels when annotations are absent. For smoke tests only.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Video-level validation split ratio.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.10,
        help="Video-level test split ratio.",
    )
    parser.add_argument(
        "--force-test-video",
        action="append",
        default=[],
        help="Substring of video path that must be assigned to the test split.",
    )
    args = parser.parse_args()

    if not args.label_studio_json.exists():
        parser.error(f"--label-studio-json does not exist: {args.label_studio_json}")
    if args.val_ratio < 0 or args.test_ratio < 0:
        parser.error("--val-ratio and --test-ratio must be >= 0")
    if args.val_ratio + args.test_ratio >= 1:
        parser.error("--val-ratio + --test-ratio must be < 1")

    return args


def main() -> None:
    args = parse_args()
    tasks = load_tasks(args.label_studio_json)
    split_by_video = assign_splits(
        tasks=tasks,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        force_test_videos=args.force_test_video,
    )

    stats = Counter()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for task in tasks:
        video_key = video_identity(task)
        split = split_by_video[video_key]
        image_path = resolve_image_path(task)
        if image_path is None or not image_path.exists():
            stats["missing_image"] += 1
            continue

        results = task_results(task, use_predictions=args.use_predictions)
        if results is None:
            stats["unannotated"] += 1
            continue

        output_name = unique_image_name(task, image_path)
        output_image = args.output / "images" / split / output_name
        output_label = args.output / "labels" / split / f"{output_image.stem}.txt"

        shutil.copy2(image_path, output_image)
        write_yolo_label(output_label, results)

        stats[f"{split}_images"] += 1
        stats[f"{split}_boxes"] += len(results)

    write_data_yaml(args.output)
    write_stats(args.output, stats, split_by_video)
    print(f"Converted dataset written to {args.output}")
    print(dict(stats))


def load_tasks(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError("Expected a Label Studio JSON list export")
    return payload


def assign_splits(
    tasks: Iterable[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    force_test_videos: List[str],
) -> Dict[str, str]:
    video_keys = sorted({video_identity(task) for task in tasks})
    assignments = {}
    for key in video_keys:
        if any(marker in key for marker in force_test_videos):
            split = "test"
        else:
            bucket = stable_bucket(key)
            if bucket < test_ratio:
                split = "test"
            elif bucket < test_ratio + val_ratio:
                split = "val"
            else:
                split = "train"
        assignments[key] = split
    return assignments


def task_results(
    task: Dict[str, Any],
    use_predictions: bool,
) -> List[Dict[str, Any]] | None:
    annotations = task.get("annotations") or []
    completed = [
        annotation
        for annotation in annotations
        if not annotation.get("was_cancelled") and annotation.get("result") is not None
    ]
    if completed:
        return rectangle_results(completed[-1].get("result", []))

    if use_predictions:
        predictions = task.get("predictions") or []
        if predictions:
            return rectangle_results(predictions[0].get("result", []))

    return None


def rectangle_results(results: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rectangles = []
    for result in results:
        value = result.get("value") or {}
        labels = value.get("rectanglelabels") or []
        if result.get("type") != "rectanglelabels":
            continue
        if "ball" not in labels:
            continue
        rectangles.append(value)
    return rectangles


def write_yolo_label(path: Path, rectangles: List[Dict[str, Any]]) -> None:
    lines = []
    for value in rectangles:
        x = float(value["x"]) / 100.0
        y = float(value["y"]) / 100.0
        width = float(value["width"]) / 100.0
        height = float(value["height"]) / 100.0
        x_center = min(1.0, max(0.0, x + width / 2.0))
        y_center = min(1.0, max(0.0, y + height / 2.0))
        width = min(1.0, max(0.0, width))
        height = min(1.0, max(0.0, height))
        lines.append(f"0 {x_center:.8f} {y_center:.8f} {width:.8f} {height:.8f}")

    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def resolve_image_path(task: Dict[str, Any]) -> Path | None:
    image = task.get("data", {}).get("image")
    if not image:
        return None
    if image.startswith("file://"):
        return Path(image.removeprefix("file://"))
    if image.startswith("/data/local-files/?d="):
        return Path(image.removeprefix("/data/local-files/?d="))
    return Path(image)


def unique_image_name(task: Dict[str, Any], image_path: Path) -> str:
    source = f"{task.get('data', {}).get('video_path')}:{task.get('data', {}).get('frame_index')}:{image_path}"
    suffix = hashlib.sha1(source.encode("utf-8")).hexdigest()[:8]
    return f"{image_path.stem}_{suffix}{image_path.suffix.lower()}"


def video_identity(task: Dict[str, Any]) -> str:
    data = task.get("data", {})
    return str(data.get("video_path") or data.get("image") or "unknown")


def stable_bucket(value: str) -> float:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
    return int(digest, 16) / 0xFFFFFFFF


def write_data_yaml(output: Path) -> None:
    content = (
        f"path: {output.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: ball\n"
    )
    (output / "data.yaml").write_text(content, encoding="utf-8")


def write_stats(output: Path, stats: Counter, split_by_video: Dict[str, str]) -> None:
    split_counts = Counter(split_by_video.values())
    payload = {
        "stats": dict(stats),
        "videos_by_split": dict(split_counts),
        "split_assignments": split_by_video,
        "labels": LABELS,
    }
    with (output / "conversion_stats.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
