# Benchmark Run 2026-05-20

Status: exploratory baseline

## Environment

- Branch: `codex/benchmark-harness-core`
- Runner: local Codex worktree at `/Users/lucabecker/.codex/worktrees/b31d/billiard-system`
- Python environment: `uv` project environment
- Detector: Ultralytics using CoreML model package
- Extra local package installed for this run: `coremltools`

The default ignored `assets/` symlink was not available in this worktree. The original repository has an iCloud symlink at `/Users/lucabecker/Documents/University/billiard-system/assets`, but this process could not access the iCloud target because macOS returned `Operation not permitted`.

The expected `.pt` model was not present. A CoreML export was available at `yolo_detection/detection-v1/weights/best.mlpackage`.

## Accessible Test Video

The accessible local videos were generated outputs, not full source reels:

- `/Users/lucabecker/Documents/University/billiard-system/video_results/success_2_23-11-36.mp4`: 1 frame
- `/Users/lucabecker/Documents/University/billiard-system/video_results/success_2_23-11-35.mp4`: 7 frames

The 7-frame video was used for the benchmark run.

Because the empty-table image was not accessible, the first frame of the 7-frame video was written to `/tmp/billiard-empty-frame-from-video-7frame.png` and used as the temporary reference frame. This is not a valid long-term calibration setup, but it allowed the benchmark harness to exercise the current pipeline.

## Commands

Create temporary reference frame:

```bash
uv run python - <<'PY'
from pathlib import Path
import cv2 as cv
video_path = Path('/Users/lucabecker/Documents/University/billiard-system/video_results/success_2_23-11-35.mp4')
output_path = Path('/tmp/billiard-empty-frame-from-video-7frame.png')
cap = cv.VideoCapture(str(video_path))
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f'failed to read first frame from {video_path}')
cv.imwrite(str(output_path), frame)
print(output_path)
PY
```

Initial run at `--min-confidence 0.5` failed on frame 0 because no balls were detected and the current SORT tracker requires at least one first-frame detection.

Completed run:

```bash
uv run python main.py --benchmark \
  --detector yolo \
  --min-confidence 0.25 \
  --yolo-model-path yolo_detection/detection-v1/weights/best.mlpackage \
  --video-path /Users/lucabecker/Documents/University/billiard-system/video_results/success_2_23-11-35.mp4 \
  --empty-frame-path /tmp/billiard-empty-frame-from-video-7frame.png \
  --benchmark-output benchmark_results/yolo-coreml-local-video-7-conf025.json
```

## Results

Summary from `benchmark_results/yolo-coreml-local-video-7-conf025.json`:

- Frames processed: 7
- Successful frames: 7
- Error count: 0
- Effective processing FPS: 1.51
- Average frame duration: 663.6 ms
- p50 frame duration: 424.9 ms
- p95 frame duration: 2216.0 ms
- Balls tracked per frame: 2
- Tracker IDs per frame: `[2, 1]`

Average stage timings:

| Stage | Avg | p95 | Total |
| --- | ---: | ---: | ---: |
| `undistort` | 101.7 ms | 158.1 ms | 711.9 ms |
| `table_detection` | 97.9 ms | 118.9 ms | 685.4 ms |
| `ball_detection` | 411.4 ms | 2079.3 ms | 2880.0 ms |
| `tracking` | 51.4 ms | 351.3 ms | 359.6 ms |
| `movement` | 0.4 ms | 1.1 ms | 2.9 ms |
| `episode_tracking` | 0.01 ms | 0.02 ms | 0.09 ms |
| `annotation` | 0.7 ms | 1.5 ms | 5.0 ms |

## Findings

- The benchmark harness exposed useful failure modes immediately.
- Detector confidence is material: `0.5` failed on frame 0, while `0.25` completed the 7-frame sample.
- Benchmark mode now captures pipeline errors in JSON instead of losing the run.
- `ball_detection` dominates this sample, with the first CoreML inference/load path producing the p95 spike.
- `undistort` and `table_detection` are each roughly 100 ms per frame on this sample, which is already too slow for real-time work and confirms the need to cache/remap table transforms.
- The current tracker lifecycle is brittle because it raises if the first processed frame has no detections.
- The sample is too short and not a source reel, so it is useful only as a smoke baseline for the harness, not as an algorithm-quality benchmark.

## Next Fixes

1. Cache undistortion maps instead of rebuilding them per frame.
2. Cache the empty warped frame instead of recalculating it in `TableDetectionStage`.
3. Change SORT initialization so benchmark runs can start before the first usable ball detection.
4. Add a proper asset/model setup path for benchmark runs on fresh systems.
5. Run the same benchmark on a real source video once the iCloud asset permissions or symlink setup are available.
