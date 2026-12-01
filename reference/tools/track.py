"""Run table + ball detection + tracking over a video and dump every frame.

Usage (repo root):
  PYTHONPATH=. .venv/bin/python reference/tools/track.py <video> <empty_table.png> <out.json>

Writes per frame the raw detections and the tracks (ID = ball number, 0 = cue
ball), all in warped top-view pixels, plus the play area. Input for
candidates.py and frames.py.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import supervision as sv

from modules import Table, TrackerState
from modules.motion_manager import MotionManager
from pipeline import GlobalContext
from pipeline.base import Ctx
from pipeline.stages import BallDetectionStage, TableDetectionStage, TrackingStage
from strategies.ball_detection import YOLOBallDetectionStrategy
from strategies.processing import read_frames
from strategies.tracking import SortTrackingStrategy

video_path, empty_path, out_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])

table = Table(cv.imread(empty_path))
context = GlobalContext(
    table=table,
    tracker_state=TrackerState(),
    motion_manager=MotionManager(),
    episode_manager=None,
)
SORT_PARAMS = dict(
    max_age=30,
    min_hits=10,
    iou_threshold=0.05,
    use_distance_matching=True,
    distance_weight=0.5,
    max_match_distance=150,
)
stages = [
    TableDetectionStage(),
    BallDetectionStage(strategy=YOLOBallDetectionStrategy(min_confidence=0.15)),
]
tracking = TrackingStage(strategy=SortTrackingStrategy(**SORT_PARAMS))

frames = []
for index, frame in enumerate(read_frames(video_path)):
    ctx = Ctx(original_frame=frame, index=index)
    for stage in stages:
        ctx = stage.process(ctx, context)
    dets = [
        [round(b.x, 1), round(b.y, 1), round(b.radius, 1), round(b.confidence or 0, 3), b.class_id]
        for b in ctx.balls
    ]
    ctx = tracking.process(ctx, context)
    tracks = [
        [int(b.tracker_id), round(b.x, 1), round(b.y, 1), round(b.radius, 1)]
        for b in ctx.balls
    ]
    frames.append({"i": index, "dets": dets, "tracks": tracks})
    if index % 500 == 0:
        print(f"{video_path.name}: frame {index}", flush=True)

info = sv.VideoInfo.from_video_path(video_path=str(video_path))
out_path.write_text(
    json.dumps(
        {
            "video": str(video_path),
            "empty_table": empty_path,
            "commit": subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
            ).stdout.strip(),
            "fps": info.fps,
            "play_area": table.play_area,
            "warp_matrix": table.warp_matrix.tolist(),
            "frame_size": table.frame_size,
            "frames": frames,
        }
    )
)
