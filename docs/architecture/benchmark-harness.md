# Benchmark Harness

The benchmark harness should be built before replacing core algorithms. Its job is to replay the same clips through different detectors, trackers, prediction strategies, and event detectors so improvements are measured rather than guessed.

## First Implementation Slice

1. Add timestamped frame records for video assets.
2. Add per-stage timing around the existing pipeline.
3. Export current results in a benchmark result JSON.
4. Define the annotation schema in a checked-in example file: `docs/architecture/annotation-schema.example.json`.
5. Manually annotate one tiny but difficult clip: cue strike, one collision or occlusion, and episode end.
6. Report current baseline metrics before changing algorithms.

This first slice is intentionally small. Its purpose is to prove the benchmark loop, not to train a model or claim broad accuracy.

## Evaluation Modes

### Offline Accuracy Replay

Process every frame in timestamp order. This mode may be slower than real time and is used to evaluate detection, tracking, occlusion recovery, hit detection, and exercise evaluation.

### Real-Time Replay

Replay frames according to their original capture timestamps. This mode measures whether the system can keep up with live constraints. It should report late frames, skipped frames, queue depth, and stale output.

### Stress Sweep

Run the same clip under controlled changes:

- lower/higher resolution
- lower/higher FPS
- compression artifacts
- synthetic blur
- lighting changes
- occluder-heavy segments
- different hardware profiles

## Minimum Dataset Units

- short clips around cue strikes
- ball-ball contact clips
- cushion contact clips
- pocketing clips
- near misses
- body/hand/cue occlusion clips
- long sessions for tracker ID drift
- clips where all balls are stationary but occluded

Splits should be by session/table/camera/lighting, not random frames, to avoid training and evaluating on nearly identical frames.

## First Benchmark Case

The first manually verified benchmark case is:

- Source: `assets/!exercises/0002/success_2.mp4`
- Window: frames `640-879`
- Verification note: `docs/architecture/manual-verification-2026-05-22.md`

This case covers:

- cue-ball tracker ID switch
- duplicate or false detection at the beginning of the window
- moving-ball detection delay
- ball-ball contact
- rail interaction
- tracker loss and late recovery
- wrong-location tracker recovery

It should be used as the first regression clip for tracking changes. A future tracker improvement should not be considered better unless it improves this clip without regressing timing or detection stability.

The benchmark JSON for new runs should keep detector and tracker evidence separate:

- `raw_balls`: detector output before filtering
- `filtered_balls`: detector output after conservative duplicate removal
- `balls`: tracked output after association and motion processing

The verification video overlays the same distinction so manual review can tell whether a failure starts in detection or in tracker association.

## Annotation Schema

Use one internal schema and export to standard formats when useful.

```json
{
  "video": {
    "video_id": "session_001_clip_004",
    "fps_nominal": 120,
    "frame_timestamps_ns": [],
    "camera": {
      "intrinsics": {},
      "extrinsics": {},
      "table_homography": []
    }
  },
  "frames": [
    {
      "frame_id": 1234,
      "timestamp_ns": 178233445566,
      "objects": [
        {
          "track_id": "ball_08",
          "class": "ball",
          "subclass": "8",
          "bbox_xywh": [421.2, 188.4, 22.1, 22.0],
          "center_px": [432.3, 199.4],
          "radius_px": 11.0,
          "table_xy": [933.1, 421.7],
          "visibility": 0.65,
          "occlusion_state": "partial",
          "occluder_ids": ["cue_01"],
          "motion_state": "moving"
        }
      ],
      "events": [
        {
          "event_id": "evt_17",
          "type": "ball_ball_contact",
          "timestamp_ns": 178233447000,
          "time_uncertainty_ns": 4166667,
          "participants": ["cue_ball", "ball_08"],
          "evidence_frame_ids": [1234, 1235],
          "visibility": "observed"
        }
      ]
    }
  ]
}
```

Minimum labels:

- ball identity across frames
- ball center and radius
- optional bounding box or mask
- table coordinate position
- visibility fraction
- occlusion state
- point events with timestamp uncertainty
- event participants
- ignore regions
- known-present-but-not-visible state

## Labeling Cost and Quality

Track-level metrics are expensive. HOTA, IDF1, ID switches, occlusion recovery, and exercise correctness require object identity labels across time, not just boxes on isolated frames.

The first annotation plan should be explicit:

- **Who labels**: one primary annotator is acceptable for the first benchmark loop, but the labeler must also record uncertainty and ignored regions.
- **What gets labeled first**: only selected hard clips, not full sessions.
- **Frame density**: label every frame around collisions, shot starts, disappearances, and reappearances; label every N frames during easy stationary/rolling sections.
- **Quality pass**: a second review pass should inspect identity continuity, event timestamps, and occlusion states before metrics are trusted.
- **Agreement check**: once more than one person labels, measure disagreement on centers, IDs, visibility, and event timestamps for a small overlapping clip.
- **Tooling decision**: choose an annotation tool before broad labeling. Required features are frame-level object identity, point/box labels, visibility/occlusion fields, event timestamp labels, export to JSON, and fast video navigation.

One annotated clip is enough to verify the harness, but not enough to compare algorithms seriously. Algorithm comparison should wait for a small suite that covers at least cue strike, collision, cushion contact, pocketing, short occlusion, long occlusion, and a stationary occlusion between episodes.

## Metrics

### Detection

- ball recall
- small-object AP/AP50/AP75 when annotations support it
- center error in pixels and table units
- radius error
- cue/cue-tip AP when cue detection is enabled

### Tracking

- HOTA
- IDF1
- ID switches
- fragmentation
- mostly tracked / mostly lost
- ID switches per episode
- track continuity until rest or pocket

### Occlusion Recovery

- post-occlusion ID retention
- recovery latency after reappearance
- lost-track rate by occlusion duration
- false pocketed-ball decisions
- ghost predictions when region visibility says the ball is absent

### Events

- precision/recall/F1 for each hit type
- timestamp error at tolerances of 1 frame, 2 frames, 10 ms, 25 ms, and 50 ms
- mean and p95 timestamp error
- exercise evaluation correctness

### Runtime

- processed FPS
- effective live FPS
- per-stage p50/p95/p99 latency
- end-to-end p50/p95/p99 latency
- deadline miss rate
- dropped/skipped frame count
- queue depth
- event emission latency

## Telemetry Per Frame

- `capture_ts_ns`
- `ingest_ts_ns`
- `decode_start_ns`
- `decode_end_ns`
- `preprocess_start_ns`
- `preprocess_end_ns`
- `ball_detection_start_ns`
- `ball_detection_end_ns`
- `cue_detection_start_ns`
- `cue_detection_end_ns`
- `tracking_update_ns`
- `prediction_update_ns`
- `event_emit_ns`
- `overlay_publish_ns`
- `queue_depth`
- `dropped_or_late_reason`

## Candidate Strategy Matrix

| Role | Baseline | Candidates |
| --- | --- | --- |
| Ball detection | current YOLO model | YOLO-seg, smaller YOLO, detector at lower resolution, OpenCV fallback |
| Cue detection | disabled | separate cue model, combined object model for experiments |
| Tracking | current SORT | ByteTrack, OC-SORT/custom OC-SORT, BoT-SORT with domain appearance |
| Prediction | current Kalman | phase-aware Kalman, physics-aware Kalman, particle filter, optical-flow-assisted |
| Event detection | current episode manager | timestamp-based hit detector, offline tracklet reconciliation |

## Sources

- [MOTChallenge benchmark](https://link.springer.com/article/10.1007/s11263-020-01393-0)
- [MOTChallenge metric table](https://motchallenge.net/results/MOT15/)
- [HOTA](https://arxiv.org/abs/2009.07736)
- [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- [COCO dataset paper](https://arxiv.org/abs/1405.0312)
- [ASAM OpenLABEL](https://www.asam.net/standards/detail/openlabel/)
- [MLPerf Inference](https://arxiv.org/abs/1911.02549)
- [PyAV frame timestamp docs](https://pyav.org/docs/develop/api/frame.html)
