# Billiard System Context

## Project Summary

This repository is a Python computer-vision prototype for an automatic billiards training system, originally built for a bachelor's thesis.

The system processes recorded billiards-table video, corrects the camera view, detects and tracks balls, estimates ball motion, segments play into shot episodes, classifies billiards events, and optionally validates a predefined training exercise.

The project is currently a research/prototype codebase rather than a packaged application. Runtime inputs such as videos, table images, and some trained model assets may live outside the repository.

## Domain Vocabulary

### Frame

A single image from the input video. Each frame is passed through the pipeline and enriched with detected balls, motion state, event data, and annotations.

### Frame Timestamp

The capture time associated with a frame, used to calculate motion independent of the video or stream frame rate.

### Original Frame

The raw video frame before perspective correction. The undistortion stage first removes camera distortion from this image.

### Warped Frame

The top-down table view produced by applying the table perspective transform to an original frame. Ball detection, tracking, motion estimation, and annotations operate primarily on this warped coordinate system.

### Empty Frame

A reference image of the empty billiards table. It is used to detect the table geometry and can also support background-difference detection.

### Table

The calibrated representation of the billiards table. It owns the detected table contour, corner points, perspective transform, warped reference frame, and edge-distance calculations.

### Ball

The per-frame representation of a billiard ball. A ball has a center position, radius, optional detector confidence, optional class id, tracker id, motion data, and extra metadata.

### Cue

The billiards stick used by the player to strike the cue ball.

### Cue Tip

The end of the cue that contacts the cue ball during a shot.

### Occlusion

A temporary period where a ball cannot be detected because another object blocks the camera view, but the ball is still expected to exist on the table.

### Table Visibility

The state where the camera view of the table is clear enough to decide whether active balls are still present.

### Ball Region Visibility

The state where the area around a missing ball's expected position is clear enough to decide whether that ball is still present.

### Table Boundary

The visible outer border of the billiards table used to determine the table geometry and whether the full table is observable.

### Pocketed Ball

A ball that has permanently left the table through a pocket and should no longer be tracked as an active ball.

### Ball Detection

The step that finds candidate balls in a warped frame. The current default strategy uses a YOLO model. An older OpenCV background-difference strategy also exists.

### Ball Detection Model

An object detection model responsible for finding balls in a frame.

### Cue Detection Model

An optional object detection model responsible for finding cues or cue tips in a frame.

### Object Detection Model

A model that detects table objects such as balls, cues, or cue tips in a frame.

### Tracking

The step that assigns stable tracker IDs to detected balls across frames. The current strategy is SORT-style tracking with Kalman filtering and distance-aware association.

### Live Tracking

The continuous display of ball positions, identities, and motion while a shot is still unfolding.

### Real-Time Live Tracking

Live tracking that stays close enough to the current table state that delayed or stale overlays are not acceptable.

### Tracker ID

The stable identity assigned to a physical ball by the tracker. Exercise validation maps exercise JSON ball IDs to tracker IDs after the first usable detection frame.

### Active Ball

A ball that is expected to remain on the table and should continue to receive a tracker ID, even through short occlusions.

### Missing Ball

An active ball that is not currently detected but has not yet been confirmed as a pocketed ball.

### Predicted Ball Position

The estimated position shown or analyzed for a missing ball during an occlusion.

### Prediction Strategy

A replaceable approach for estimating predicted ball positions while active balls are missing.

### Tracker State

The recent history of tracked balls. Motion estimation reads this history to compare current and previous ball states.

### Motion

The velocity, acceleration, prediction, and movement state associated with a ball. Motion includes raw frame-to-frame values and smoothed values from a Kalman filter.

### Motion State

The coarse state of a ball: `stationary` or `moving`. A velocity threshold and confirmation-frame count prevent rapid state flicker.

### Episode

A contiguous shot segment. An episode starts when any ball begins moving and ends after all balls have remained stationary for the configured number of frames.

### Shot Start

The beginning of an episode, when the first active ball transitions from stationary to moving.

### Episode Feedback

The success, failure, rule, or training assessment produced after an episode has ended.

### Video Asset Session

An analysis session driven by a recorded video asset, where live tracking is shown during playback and episode feedback may be produced in the background.

### Synchronized Playback

Recorded video playback where each displayed frame waits for its corresponding live tracking result before it is shown.

### Live Session

An analysis session driven by a live video stream, where live tracking is shown while the stream is active and episode feedback may be produced after each episode.

### Live Frame Skipping

Discarding older unprocessed live-stream frames so real-time live tracking stays close to the current table state.

### Exercise Evaluation

The comparison of an episode against an exercise schema to determine whether the training task was completed successfully.

### Hit

An event inferred inside an episode. Supported hit types are:

- `CUE_TO_BALL`
- `BALL_TO_BALL`
- `BALL_TO_CUSHION`
- `BALL_TO_POCKET`

Hits are inferred from first movement, trajectory proximity, velocity changes, table-edge distance, and ball disappearance.

### Exercise

A JSON-defined training task containing an initial ball setup and ordered goals. Exercises use normalized table coordinates that are scaled into the warped table coordinate system.

### Goal

A validation condition for an exercise episode. Implemented goal checks include pocketing a ball, avoiding contact with target balls, and ending with a ball inside a target area.

### Annotation

The visual overlay drawn on processed frames. Current annotations include ball circles, tracker labels, and motion vectors.

## Runtime Flow

The default entry point is `main.py`.

1. Load configuration and CLI arguments.
2. Create the ball detector, table, tracker state, motion manager, episode manager, and optional exercise validator.
3. Build the pipeline stages.
4. Read frames from the configured input video.
5. Process each frame through the pipeline.
6. Display annotated output or save it to `video_results/`.
7. Export completed episode JSON files to `episodes/`.

## Relationships

- A **Video Asset Session** and a **Live Session** both produce timestamped **Frames**.
- A **Video Asset Session** uses **Synchronized Playback** so displayed frames and **Live Tracking** stay aligned.
- A **Live Session** may use **Live Frame Skipping** to preserve **Real-Time Live Tracking**.
- **Live Tracking**, **Hit** detection, **Episode** boundaries, **Episode Feedback**, and **Exercise Evaluation** are anchored to **Frame Timestamps**.
- **Table Visibility** is determined from whether the **Table Boundary** is sufficiently visible.
- A **Missing Ball** remains an **Active Ball** until its **Ball Region Visibility** is restored and the ball is still absent.
- A **Cue Tip** can provide direct evidence for a **Hit**, but ball lifecycle reliability remains the foundation for exercise evaluation.
- A **Ball Detection Model** and a **Cue Detection Model** are separate detector roles, even when experiments use one combined **Object Detection Model**.

## Pipeline Boundaries

Pipeline stages should stay thin. Their job is to pass `Ctx` and `GlobalContext` through the relevant domain module or strategy.

Domain state belongs in `modules/`.

Data structures belong in `models/`.

Replaceable algorithms belong in `strategies/`.

Configuration constants belong in `config.py`.

## Known Gaps

- Runtime asset paths are hardcoded in `main.py`.
- Some required assets are expected outside the Git repository.
- The YOLO model path currently assumes a local `.pt` file.
- Exercise JSON files are not fully schema-consistent with the validator implementation.
- There are no automated tests.
- The code is optimized for experimentation and thesis evaluation, not production deployment.

## Issue And Decision Conventions

When writing issues, PRDs, diagnoses, or test names, prefer the vocabulary in this file: video asset session, live session, frame, frame timestamp, warped frame, table, ball, live tracking, tracker ID, motion state, episode, episode feedback, exercise evaluation, hit, exercise, and goal.

Architectural decisions should be recorded under `docs/adr/` when a decision changes these boundaries or adds a durable convention.
