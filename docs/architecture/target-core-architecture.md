# Target Core Architecture

This project should move from a sequential video-processing prototype toward a timestamped streaming core. The existing code is useful as a reference implementation for table calibration, ball detection experiments, tracking experiments, episode inference, and exercise validation, but it should not constrain the new runtime shape.

## Goals

- Keep **real-time live tracking** close to the current table state.
- Keep **video asset sessions** synchronized: a displayed frame waits for its corresponding tracking result.
- Anchor live tracking, hits, episode boundaries, episode feedback, and exercise evaluation to **frame timestamps**.
- Support multiple ball detection, cue detection, tracking, and prediction strategies.
- Preserve enough timestamped data to evaluate episodes and repair tracking decisions after the fact.
- Make performance and accuracy measurable before replacing algorithms.

## Runtime Shape

```text
                         +--------------------+
                         | BenchmarkTelemetry |
                         +---------^----------+
                                   |
FrameSource -> FrameScheduler -> FrameNormalizer -> TableProjector
                    |                    |                |
                    |                    |                v
                    |                    |        VisibilityAnalyzer
                    |                    |                |
                    |                    v                v
                    |             SessionRecorder <- DetectorRouter
                    |                                |            |
                    |                                v            v
                    |                        BallDetection    optional
                    |                                            CueDetection
                    |                                |            |
                    v                                v            v
             PlaybackClock <--- LiveTrackingPublisher <- BallLifecycleTracker
                                                       |       |       |
                                                       |       |       v
                                                       |       |  IdentityStrategy
                                                       |       v
                                                       |  PredictionStrategy
                                                       v
                                                EpisodeAssembler
                                                       |
                                                       v
                                                  HitDetector
                                                       |
                                                       v
                                                ExerciseEvaluator
                                                       |
                                                       v
                                                FeedbackPublisher
```

The core should be built around timestamped messages, not direct function calls on a mutable frame context. Each stage receives immutable input data and returns explicit outputs so the same stage can run in video replay, live streaming, tests, and benchmarks.

Edges are not all equivalent:

- **Synchronous edges** block display when required by synchronized video playback.
- **Latest-frame edges** may drop older live frames to preserve real-time live tracking.
- **Ordered async edges** preserve every processed frame for episode feedback and benchmarks.
- **Telemetry edges** never affect runtime behavior and only observe stage timing/results.

## Session Types

### Video Asset Session

A recorded video is decoded with presentation timestamps. Playback is synchronized: each displayed frame waits for its live tracking result. Background episode feedback and exercise evaluation may run after the tracking result is available, but the displayed overlay must match the frame being shown.

Recommended source implementation:

- Prefer PyAV/FFmpeg-style decoding where each frame exposes presentation timestamp/time base.
- Avoid deriving motion from frame index or assumed FPS.
- Keep an option to process every frame deterministically for benchmarks.

### Live Session

A mobile device streams video to the desktop. The live display prioritizes current table state. If processing cannot keep up, old live frames may be skipped for live tracking, while telemetry records the dropped/late frames.

Recommended source implementation:

- Use WebRTC peer-to-peer media for mobile-to-desktop live video.
- Send capture timestamps and frame metadata from the phone.
- Use a latest-frame queue for the live tracking path.
- Keep metadata/control/results on a WebRTC DataChannel or a small side channel.

## Scheduling and Backpressure

Backpressure policy belongs to the runtime edges, not hidden inside models.

### FrameScheduler

The `FrameScheduler` owns the first queue after a frame source.

- **Video asset session**: ordered, lossless queue. Playback waits for the tracking result for the displayed frame.
- **Live session**: bounded latest-frame queue, normally size 1-2. When full, the scheduler replaces the oldest unprocessed frame and records `dropped_or_late_reason`.

### DetectorRouter

The `DetectorRouter` owns detector invocation and detector-rate policy.

- Ball detection is mandatory and gets the highest priority.
- Cue detection is optional and may be skipped, throttled, or run on cropped regions.
- If ball detection falls behind in live sessions, the scheduler drops input frames before detection rather than building an inference backlog.

### BallLifecycleTracker

The `BallLifecycleTracker` should not maintain an unbounded queue. It consumes the newest available detection set in timestamp order and may publish predicted states for missing balls when no new detection is available.

If detection latency exceeds the live display budget, the tracker publishes the latest defensible tracked state with an `observation_state` that makes prediction/uncertainty explicit.

### Episode Pipeline

`EpisodeAssembler`, `HitDetector`, and `ExerciseEvaluator` run on ordered timestamped tracked states. They may lag behind live tracking, but they must not block the live overlay.

### Measurement

Every dropped frame, late frame, queue overwrite, detector skip, and stale published state must be emitted to telemetry. Runtime reports should include queue depth, deadline misses, and p95/p99 latency per stage.

## Core Data Messages

### TimestampedFrame

- `frame_id`
- `capture_timestamp_ns`
- `presentation_timestamp_ns`
- `source_type`
- `image`
- `camera_profile_id`
- `calibration_profile_id`
- `dropped_or_late_reason`

### ProjectedFrame

- `timestamped_frame`
- `original_frame`
- `undistorted_frame`
- `warped_frame`
- `table_transform`
- `table_bounds`

### VisibilityState

- `table_visibility`
- `table_boundary_visibility`
- `ball_region_visibility_by_track_id`
- `occluder_regions`
- `confidence`

### DetectionSet

- `frame_id`
- `capture_timestamp_ns`
- `ball_detections`
- `cue_detections`
- `model_id`
- `latency_ns`

### TrackedBallState

- `track_id`
- `timestamp_ns`
- `position_table`
- `position_frame`
- `radius`
- `velocity`
- `acceleration`
- `motion_state`
- `observation_state`: `detected`, `predicted_occluded`, `interpolated_offline`, `missing_visible_region`, `pocketed`, `manual_correction`
- `identity_confidence`
- `position_confidence`

`observation_state` is the primary state. UI lifecycle, marker style, and active-ball behavior should be derived from it rather than encoded again in overlapping fields.

### EpisodeEvent

- `event_id`
- `type`
- `timestamp_ns`
- `time_uncertainty_ns`
- `participants`
- `evidence_frame_ids`
- `confidence`

## Strategy Boundaries

### Ball Detection

Ball detection is mandatory. The architecture should support:

- YOLO detector
- YOLO segmentation model
- lower-resolution live detector
- OpenCV/background-difference detector for experiments
- future models trained specifically on billiard balls

The detector should output center/radius or masks when possible. Bounding boxes are acceptable as transport geometry, but the tracker should reason in table coordinates around ball centers and radii.

### Cue Detection

Cue and cue-tip detection are optional. The architecture must allow them to be disabled, throttled, cropped, or run at a lower rate without affecting baseline ball tracking.

### Association and Tracking

The first serious candidates should be:

- ByteTrack-style association to retain low-confidence detections during blur or occlusion.
- OC-SORT-style tracking because it addresses SORT/Kalman weaknesses around occlusion and nonlinear motion.
- BoT-SORT-style appearance cues only after domain-specific ball identity crops exist.

The tracker should expose thresholds and buffers as configuration, not hardcoded constants.

### Prediction

Prediction should be phase-aware and timestamp-based:

- stationary: conservative, velocity near zero
- shot start: temporarily more responsive
- rolling: smoother prediction
- collision or high prediction error: temporarily more responsive
- occlusion: predict with decaying confidence and table-geometry constraints

Prediction should be a replaceable strategy so Kalman, physics-aware Kalman, optical-flow-assisted prediction, particle filters, and future learned predictors can be benchmarked.

### Identity

Stable tracker IDs are core system state. Identity should use:

- motion continuity
- table-coordinate gating
- ball radius/geometry
- color/class/number evidence when available
- post-episode reconciliation when live evidence was ambiguous

If two balls are visually identical or fully occluded through a collision, the system should represent uncertainty rather than pretending the ID is certain.

## Event and Exercise Pipeline

Hit detection and exercise evaluation should consume timestamped tracked states, not raw frames directly.

The live path may emit provisional events. The background path may refine those events using future frames, tracklet reconciliation, and exercise-specific expectations.

Episode feedback should include:

- result status
- involved balls
- hit/event timeline
- confidence/uncertainty
- evidence frame range

## Failure Modes

### Detector Lags Live Input

The live frame scheduler drops old unprocessed frames before detector invocation. Telemetry records dropped frames and detector queue depth. Video asset sessions do not drop frames; playback slows or waits.

### Detector Misses a Ball

The tracker marks the ball as `predicted_occluded` while ball-region visibility is not sufficient to decide absence. If the ball's region becomes visible and the ball is still absent, the state becomes `missing_visible_region` or `pocketed` depending on table/pocket evidence.

### Tracker Cannot Resolve Identity

The tracker publishes the best current assignment with reduced `identity_confidence`, or emits an ambiguous identity state. Background analysis may reconcile the tracklet after future evidence appears.

### Episode Feedback Lags

Live tracking continues. Feedback is published when the ordered episode pipeline catches up. UI should distinguish provisional live states from finalized episode feedback.

### Telemetry Path Fails

Telemetry failure must not affect live tracking or playback. The runtime should surface the telemetry failure separately because benchmark results are invalid without it.

## Benchmark-First Migration

Before replacing algorithms, build a replay benchmark that can run the current pipeline and future strategies over the same clips. Report:

- per-stage latency
- processed FPS
- late/dropped frame counts
- ball detection misses
- tracker ID switches
- occlusion recovery
- hit timestamp error
- exercise evaluation correctness

This benchmark is the first migration layer because it lets each new strategy prove whether it improves the system.

## Useful Current Code

- `modules/table.py`: table geometry and perspective transform ideas.
- `strategies/ball_detection/yolo_strategy.py`: YOLO integration reference.
- `strategies/tracking/sort_strategy.py`: existing SORT/Kalman baseline.
- `modules/motion_manager.py`: early motion-state and Kalman experiments.
- `modules/episode_manager.py`: episode and hit-classification prototype.
- `modules/exercise_validator.py`: exercise mapping and validation prototype.

## Prototype Code To Replace

- Fixed-frame-rate motion based on `MovementConfig.DT`.
- Sequential `BilliardSystem.process_frame` as the only runtime shape.
- Rebuilding undistortion maps per frame.
- Re-warping the empty table reference per frame.
- Tracker lifecycle rules based on simple max age rather than visibility and ball-region evidence.
- One detector call owning all object detection responsibilities.

## Research Notes

- ByteTrack is relevant because it associates low-confidence detections instead of discarding them, which helps with blur and partial occlusion.
- OC-SORT is relevant because it targets SORT weaknesses around occlusion and nonlinear motion.
- BoT-SORT/ReID is useful only if the appearance model is trained for billiard balls; generic person ReID is not enough.
- WebRTC is the preferred live transport because it provides real-time media transport, timing, congestion handling, and mobile support.
- HOTA/IDF1/ID switches should be used for tracking evaluation; runtime metrics should include p50/p95/p99 latency and missed-deadline rate.

## Formula One Tracking Lessons

Formula One is a useful reference because it shows how high-speed tracking systems are designed in practice: they do not depend on video tracking alone. F1 timing and broadcast systems combine car sensors, timing loops/transponders, high-speed cameras, calibrated track geometry, telemetry, and downstream event/story processing.

Relevant lessons for this project:

- Use sensor fusion where possible. For billiards, the analog is fusing camera detections, table geometry, frame timestamps, ball physics, optional cue evidence, and visibility analysis.
- Treat computer vision as evidence, not absolute truth. FIA computer-vision work for track limits is designed to reduce review load and flag candidates, while final decisions can still use layered checks.
- Preserve the raw event stream. F1 Track Pulse processes timing, sensor, radio, and race-control data through decoupled ingest, queueing, processing, storage, and real-time delivery layers. The billiard system should do the same with frames, detections, tracked states, hits, and exercise feedback.
- Keep geometry calibrated. F1 camera-based insights such as wall-distance estimation rely on known track/camera context. Billiard tracking should keep table calibration, table boundary visibility, and table-coordinate positions as first-class state.
- Use redundant evidence for critical decisions. A ball should only become pocketed/inactive after detection absence is supported by ball-region visibility and table/pocket evidence, not by tracker timeout alone.
- Separate live presentation from decision confidence. Real-time live tracking can show provisional states, while background episode feedback can refine events and expose uncertainty.

### F1_AI_team_detection Reference

The `VforVitorio/F1_AI_team_detection` project is useful as a lightweight Ultralytics YOLO training, annotation, and visualization reference, but not as a tracking architecture to copy. It fine-tunes YOLO models for F1 team detection, keeps trained weights, uses Roboflow data, applies dataset augmentation, filters overlapping ghost detections, and visualizes car gaps in annotated video.

Transferable lessons:

- Keep detector strategy separate from downstream tracking.
- Preserve low-confidence detections as evidence for association experiments instead of discarding them too early.
- Use model-specific confidence thresholds and document them with the model.
- Add duplicate/ghost detection checks for overlapping detections.
- Keep annotated video and tabular exports for benchmark and debugging loops.
- Document every trained model with dataset source, classes, thresholds, export target, expected FPS, and known failure modes.

Non-transferable parts:

- Its distance estimate is a monocular bounding-box-width heuristic. Billiards should derive distance and velocity from warped table coordinates plus frame timestamps.
- Its time-gap estimate uses a fixed F1 speed assumption. Billiards needs measured timestamp-based velocity.
- Its tracking is simple previous-frame nearest-center matching, not robust enough for collisions, occlusions, or visually similar balls.
- Its vertical ordering logic is F1-camera-specific and does not apply to a top-down billiards table.

## Sources

- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- [OC-SORT: Observation-Centric SORT](https://arxiv.org/abs/2203.14360)
- [BoT-SORT: Robust Associations Multi-Pedestrian Tracking](https://arxiv.org/abs/2206.14651)
- [Ultralytics tracking docs](https://docs.ultralytics.com/modes/track)
- [WebRTC project](https://webrtc.org/)
- [W3C WebRTC specification](https://www.w3.org/TR/webrtc/)
- [WebRTC native APIs](https://webrtc.github.io/webrtc-org/native-code/native-apis/)
- [RFC 3550: RTP](https://www.rfc-editor.org/rfc/rfc3550)
- [PyAV frame timestamps](https://pyav.org/docs/develop/api/frame.html)
- [MOTChallenge metrics](https://motchallenge.net/results/MOT15/)
- [HOTA metric paper](https://arxiv.org/abs/2009.07736)
- [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- [F1 Insights powered by AWS](https://aws.amazon.com/sports/f1/)
- [AWS Track Pulse architecture](https://aws.amazon.com/blogs/media/real-time-storytelling-the-aws-architecture-behind-formula-1-track-pulse/)
- [FIA Insights: Computer Vision](https://www.fia.com/news/fia-insights-computer-vision)
- [FIA Timing System Guidelines](https://www.fia.com/sites/default/files/fia_timing_system_guidelines_v2.pdf)
- [VforVitorio/F1_AI_team_detection](https://github.com/VforVitorio/F1_AI_team_detection)
