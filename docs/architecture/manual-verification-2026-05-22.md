# Manual Verification 2026-05-22

Status: verified tracking failures

## Clip

- Source: `assets/!exercises/0002/success_2.mp4`
- Window: frames `640-879`
- Benchmark JSON: `benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025.json`
- Verification video: `benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025.mp4`
- Detector: `yolo_detection/detection-v1/weights/best.mlpackage`
- Detector confidence threshold: `0.25`

The first stationary benchmark looked acceptable, but this moving window exposes multiple tracking failures.

## Observed Failures

### Tracker ID switch on the cue ball

At the beginning of the verification clip, tracker ID `3` appears to track the white cue ball. After about one second, the apparent cue-ball identity switches to tracker ID `4`.

This is an identity-stability failure. The user-facing overlay would imply that the physical ball changed identity, and downstream motion/hit logic will attach motion history to the wrong tracker ID.

### Early duplicate or false detection

Frame `640` includes tracker IDs `(4, 3, 2, 1)`, with IDs `4` and `3` both located around the same area near `(2963, 454)`.

This suggests duplicate detections or tracker initialization from overlapping detections. Duplicate initialization makes later ID switches more likely.

### Missing tracker IDs around contact and rail interaction

When tracker IDs `4` and `2` meet, contact each other, and interact with the rail, both tracker IDs disappear. Tracker ID `4` reappears earlier, while tracker ID `2` reappears much later.

This is a lost-track recovery failure around the most important event window. It directly undermines ball-to-ball and ball-to-cushion hit detection.

### Late detection of moving balls

The moving ball represented by tracker ID `4` is detected too late around the cue-ball/contact sequence.

This means the live overlay and hit detection will lag the physical event, even if later frames recover.

### Repeated loss of tracker ID 4

After reappearing, tracker ID `4` repeatedly loses detection/tracking through the motion sequence.

This suggests detector recall and tracker lifecycle are not robust enough during fast movement.

### Repeated loss and incorrect recovery of tracker ID 2

Tracker ID `2` disappears, returns late, and later appears about a quarter of the table away from the actual ball.

This is worse than a simple missed detection: it is likely a wrong association or stale prediction being matched to the wrong physical location.

## Diagnostic Interpretation

These failures are not primarily caused by the SORT update cost. Tracking is fast in the benchmark. The failures are more likely caused by the interaction of:

- duplicate detections before tracking initialization
- low-confidence detections around motion blur/contact
- tracker initialization from unstable detections
- association thresholds that are too permissive or not physics-aware
- missing explicit occlusion and ball-region visibility states
- no tracklet reconciliation after contact/rail interactions
- no duplicate/ghost filtering before tracker update

## Duplicate Filtering Experiment

After the first manual review, the benchmark harness was extended to export and render three separate evidence layers:

- raw detector output before filtering
- filtered detector output after conservative duplicate removal
- tracked ball output after SORT association

Experiment artifact:

- Benchmark JSON: `benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025-dedup.json`
- Verification video: `benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025-dedup.mp4`

Result summary:

- 240 frames processed successfully.
- Effective processing FPS: `5.60`.
- Raw detector output still had near-duplicate detections in 29 frames.
- Filtered detector output had 0 near-duplicate frames under the same overlap rule.
- The obvious initial duplicate tracker was removed: the first frames now contain 3 tracked balls instead of 4.
- Tracker continuity is still poor around motion/contact/rail interaction.
- Tracker ID `2` still has repeated gaps, including a 6-frame gap around frames `823-830` and a 5-frame gap around frames `870-876`.
- Tracker ID `3` still disappears early, with gaps around `645-647`, `649-656`, and `681-686`.

Conclusion: conservative duplicate filtering fixes one startup failure mode but does not fix the core moving-ball problem. The remaining failures need a tracker lifecycle and association redesign: explicit missing/occluded states, predicted positions, velocity-aware gating, and delayed reconciliation after contact/rail events.

## Short-Miss Prediction Experiment

The tracker was then changed to emit short-lived Kalman predictions for warmed tracks instead of dropping an ID immediately when detector association is missing or temporarily suppressed.

Experiment artifact:

- Benchmark JSON: `benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025-predictions.json`
- Verification video: `benchmark_results/icloud-success-2-yolo-coreml-moving-640-879-conf025-predictions-h264.mp4`
- Verification frames: `benchmark_results/tracker_prediction_frames/`

Runtime behavior:

- Predicted tracker positions are emitted with `evidence: prediction`.
- Detected tracker positions are emitted with `evidence: detection`.
- Prediction labels include the missed-frame count, for example `P3`.
- Predicted positions are drawn in magenta in verification overlays.
- Episode tracking ignores prediction-only balls so exercise evaluation does not treat predicted positions as confirmed evidence.

Result summary:

- 240 frames processed successfully.
- Effective processing FPS: `5.88`.
- Previous tracked-count distribution: `{3: 78, 2: 128, 1: 34}`.
- New tracked-count distribution: `{3: 107, 2: 133}`.
- Previous tracker presence gaps: tracker ID `2` had repeated gaps; tracker ID `3` had early and mid-window gaps.
- New tracker presence gaps: none within the emitted tracker lifetimes.
- Frames where `filtered_ball_count > ball_count`: reduced from `6` to `0`.
- Prediction evidence count: `57` predicted ball states across `56` frames.

Conclusion: short-miss prediction fixes visible ID flicker for this clip. It does not prove identity correctness after longer occlusions or contacts; the next benchmark step still needs manual identity review and track-level annotation.

## Reviewed YOLO V1 Moving-Clip Check

After manual Label Studio review, a YOLO11n detector was trained from `datasets/billiards-yolo-reviewed-v1` and checked on the beginning of `assets/!exercises/0002/success_2.mp4`.

Experiment artifact:

- Detector: `runs/detect/billiards-reviewed-v1-cpu/weights/best.pt`
- Benchmark JSON: `benchmark_results/reviewed-yolo-success-2-360.json`
- Verification video: `benchmark_results/reviewed-yolo-success-2-360.mp4`
- Verification frames: `benchmark_results/reviewed-yolo-success-2-360-frames/`

Result summary:

- 360 frames processed successfully.
- Raw detector count distribution: `{3: 358, 2: 1, 1: 1}`.
- Filtered detector count distribution: `{3: 358, 2: 1, 1: 1}`.
- Tracked count distribution: `{3: 360}`.
- Tracker ID set stayed stable as `(3, 2, 1)` for all 360 frames.
- Prediction-only frames occurred only at frames `262-263`.
- Episode detection saw one cue-to-ball hit and exported `episodes/episode-frame-261-273.json`.

Runtime summary:

- Full pipeline effective FPS: `8.56`.
- Average full-frame duration: `116.85 ms`.
- Slow stages were `undistort` at `45.16 ms` average and `table_detection` at `42.78 ms` average.
- `ball_detection` averaged `27.80 ms`, while tracking, movement, episode tracking, and annotation were below `1 ms` each.

Conclusion: the reviewed detector strongly reduces detector flicker on this window, and prediction bridges are now rare. The full current pipeline is still not close to the 30 FPS target because undistortion and table detection are recomputed synchronously per frame. The next runtime work should cache or asynchronously update table geometry, keep the real-time path focused on detection/tracking, and move exercise evaluation into a delayed analysis lane.

## Cached Geometry Follow-Up

The first runtime fix caches undistortion remap matrices by frame shape and caches the empty-table perspective warp after table initialization.

Experiment artifact:

- Benchmark JSON: `benchmark_results/reviewed-yolo-success-2-360-cached-geometry.json`
- Verification video: `benchmark_results/reviewed-yolo-success-2-360-cached-geometry.mp4`

Result summary:

- Tracking behavior stayed identical: raw detector count distribution `{3: 358, 2: 1, 1: 1}`, tracked count distribution `{3: 360}`, tracker ID set `(3, 2, 1)` for all frames, and prediction-only frames only at `262-263`.
- Full pipeline effective FPS improved from `8.56` to `14.60`.
- Average full-frame duration improved from `116.85 ms` to `68.49 ms`.
- `undistort` average improved from `45.16 ms` to `25.49 ms`.
- `table_detection` average improved from `42.78 ms` to `21.27 ms`.
- `ball_detection` average improved from `27.80 ms` to `20.74 ms`.

Conclusion: geometry caching is a useful low-risk improvement, but the synchronous pipeline is still below the 30 FPS target. The next design step is to separate the real-time lane from verification/analysis work: process only undistort, warp, detect, track, and publish on the live lane; move episode assembly, exercise evaluation, full overlays, and benchmark export off the critical path.

## Next Implementation Targets

1. Add duplicate/ghost detection filtering before tracker initialization and update.
2. Delay tracker initialization until detections are stable across several frames.
3. Preserve missing active balls instead of dropping them purely from current detections.
4. Add per-frame detector evidence to benchmark JSON: raw detections before tracking, filtered detections, and tracker outputs.
5. Add a visual mode that draws raw detections and tracker states separately.
6. Benchmark ByteTrack or OC-SORT against the same moving window.
7. Add identity-switch checks against manual annotations for this clip.

## Manual Labels Needed

This clip is a good first annotation candidate. Label:

- cue ball identity across frames `640-760`
- tracker ID switch around the first second
- contact window between tracker IDs `4` and `2`
- rail-contact window
- frames where tracker ID `2` appears far from the physical ball
- frames where tracker ID `4` disappears/reappears

The first goal is not full dataset coverage. The goal is to turn these observed failures into measurable benchmark assertions.
