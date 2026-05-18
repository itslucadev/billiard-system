# Billiard System Context

## Project Summary

This repository is a Python computer-vision prototype for an automatic billiards training system, originally built for a bachelor's thesis.

The system processes recorded billiards-table video, corrects the camera view, detects and tracks balls, estimates ball motion, segments play into shot episodes, classifies billiards events, and optionally validates a predefined training exercise.

The project is currently a research/prototype codebase rather than a packaged application. Runtime inputs such as videos, table images, and some trained model assets may live outside the repository.

## Domain Vocabulary

### Frame

A single image from the input video. Each frame is passed through the pipeline and enriched with detected balls, motion state, event data, and annotations.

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

### Ball Detection

The step that finds candidate balls in a warped frame. The current default strategy uses a YOLO model. An older OpenCV background-difference strategy also exists.

### Tracking

The step that assigns stable tracker IDs to detected balls across frames. The current strategy is SORT-style tracking with Kalman filtering and distance-aware association.

### Tracker ID

The stable identity assigned to a physical ball by the tracker. Exercise validation maps exercise JSON ball IDs to tracker IDs after the first usable detection frame.

### Tracker State

The recent history of tracked balls. Motion estimation reads this history to compare current and previous ball states.

### Motion

The velocity, acceleration, prediction, and movement state associated with a ball. Motion includes raw frame-to-frame values and smoothed values from a Kalman filter.

### Motion State

The coarse state of a ball: `stationary` or `moving`. A velocity threshold and confirmation-frame count prevent rapid state flicker.

### Episode

A contiguous shot segment. An episode starts when any ball begins moving and ends after all balls have remained stationary for the configured number of frames.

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

When writing issues, PRDs, diagnoses, or test names, prefer the vocabulary in this file: frame, warped frame, table, ball, tracker ID, motion state, episode, hit, exercise, and goal.

Architectural decisions should be recorded under `docs/adr/` when a decision changes these boundaries or adds a durable convention.
