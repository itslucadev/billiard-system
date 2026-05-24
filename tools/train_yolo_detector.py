import argparse
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a billiard-ball YOLO detector from a YOLO dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Ultralytics data.yaml path.",
    )
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="Base YOLO model or existing weights.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/detect"),
        help="Training output project directory.",
    )
    parser.add_argument(
        "--name",
        default="billiards-hardcases-v1",
        help="Training run name.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument(
        "--exist-ok",
        action="store_true",
        help="Allow writing into an existing run directory.",
    )
    args = parser.parse_args()

    if not args.data.exists():
        parser.error(f"--data does not exist: {args.data}")
    if args.epochs <= 0:
        parser.error("--epochs must be > 0")
    if args.imgsz <= 0:
        parser.error("--imgsz must be > 0")
    if args.batch <= 0:
        parser.error("--batch must be > 0")

    return args


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        patience=args.patience,
        exist_ok=args.exist_ok,
        single_cls=True,
        close_mosaic=10,
        plots=True,
    )


if __name__ == "__main__":
    main()
