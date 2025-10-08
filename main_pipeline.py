from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Optional

import coloredlogs
import cv2 as cv
import supervision as sv

from settings.loader import load_config
from pipeline.factory import build_pipeline
from pipeline.types import FrameBatch, TableData, TrackingData
from utils import get_undistorted_remapped_frame
from table import Table


logger = logging.getLogger("PIPELINE_MAIN")
coloredlogs.install(level="INFO", logger=logger, fmt="%(name)s %(levelname)s %(message)s")


def run(video_path: Optional[str] = None, cfg_overrides: Optional[dict] = None):
    cfg = load_config()
    if cfg_overrides:
        from settings.loader import _deep_update
        cfg = _deep_update(cfg, cfg_overrides)

    video_path = video_path or cfg.get("video", {}).get("source_path")

    ctx, pipe, table, annotators, hooks = build_pipeline(cfg)

    empty_frame = cv.imread("assets/table_gray.png")
    empty_frame = get_undistorted_remapped_frame(empty_frame)
    table.set_reference_frame(empty_frame)
    assert table.is_ready_for_detection()

    video_info = sv.VideoInfo.from_video_path(video_path=video_path)
    frame_generator = sv.get_video_frames_generator(source_path=video_path, start=cfg.get("video", {}).get("start_frame", 0))

    save_video = bool(cfg.get("video", {}).get("save_video", False))
    if save_video:
        ts = datetime.now().strftime("%d-%H-%M")
        out_path = cfg.get("video", {}).get("output_path", f"video_results/out_{ts}.mp4")
        with sv.VideoSink(target_path=out_path, video_info=video_info, codec=cfg.get("video", {}).get("codec", "avc1")) as sink:
            for index, frame in enumerate(frame_generator):
                batch = FrameBatch(frame_bgr=frame, frame_index=index)
                track_out = pipe.run_step(ctx, batch)
                display = table.crop_to_table(get_undistorted_remapped_frame(frame))
                if annotators:
                    tb = TableData(cropped_frame_bgr=display)
                    tr = TrackingData(tracked=getattr(track_out, 'tracked', None))
                    for ann in annotators:
                        display = ann.annotate(ctx, tb, tr).annotated_frame_bgr
                processed = display
                if processed.shape[:2] != (video_info.height, video_info.width):
                    processed = cv.resize(processed, (video_info.width, video_info.height))
                sink.write_frame(processed)
    else:
        prev_time = time.time()
        for index, frame in enumerate(frame_generator):
            batch = FrameBatch(frame_bgr=frame, frame_index=index)
            out = pipe.run_step(ctx, batch)
            cropped = table.crop_to_table(get_undistorted_remapped_frame(frame))
            display = cropped
            if annotators:
                tb = TableData(cropped_frame_bgr=display)
                tr = TrackingData(tracked=getattr(out, 'tracked', None))
                for ann in annotators:
                    display = ann.annotate(ctx, tb, tr).annotated_frame_bgr
            if hooks:
                for h in hooks:
                    try:
                        h.on_tracked(ctx, getattr(out, 'tracked', None), index + 1, cropped)
                    except Exception:
                        pass

            now = time.time()
            fps = 1.0 / max(1e-6, (now - prev_time))
            prev_time = now
            cv.putText(display, f"FPS: {fps:.1f}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv.LINE_AA)
            cv.imshow("Video", display)
            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                cv.destroyAllWindows()
                break


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--config", type=str, default="settings/config.yaml")
    parser.add_argument("--detector", type=str, choices=["manual", "yolo"], default=None)
    parser.add_argument("--tracker", type=str, choices=["sort", "deepsort"], default=None)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--start", type=int, default=None)
    args = parser.parse_args()

    overrides = {}
    if args.detector:
        overrides.setdefault("stages", {}).setdefault("detector", {})["type"] = args.detector
    if args.tracker:
        overrides.setdefault("stages", {}).setdefault("tracker", {})["type"] = args.tracker
    if args.save_video:
        overrides.setdefault("video", {})["save_video"] = True
    if args.start is not None:
        overrides.setdefault("video", {})["start_frame"] = int(args.start)
    if args.config and args.config != "settings/config.yaml":
        from settings.loader import load_config as _load
        cfg = _load(args.config)
        from settings.loader import _deep_update
        cfg = _deep_update(cfg, overrides)
        run(video_path=args.video or cfg.get("video", {}).get("source_path"), cfg_overrides=cfg)
    else:
        run(video_path=args.video, cfg_overrides=overrides)
