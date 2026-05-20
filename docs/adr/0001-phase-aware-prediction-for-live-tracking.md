# Phase-aware prediction for live tracking

Status: Accepted

## Context

Real-time live tracking must keep active balls stable through shot starts, collisions, and occlusions. A billiard ball can be stationary for a long time, accelerate abruptly at shot start, change direction after a collision, roll smoothly, or disappear behind a cue/body while still being active. A single fixed-parameter smoother is unlikely to handle all of those phases well.

The current prototype has a Kalman-based motion manager and even a temporary process-noise boost hook, but that hook is not wired into a clear tracking policy.

## Decision

Prediction will be timestamp-based, replaceable, and phase-aware.

The baseline prediction strategy should:

- use conservative parameters while a ball is stationary
- increase responsiveness around shot start
- smooth normally while a ball is rolling
- increase responsiveness after collision-like prediction errors
- predict through occlusions with decaying confidence
- constrain predicted positions by table geometry

## Alternatives Rejected

- **Static Kalman parameters for all phases**: too slow to react to shot starts and collisions, or too jittery when tuned aggressively.
- **Detector-only tracking**: cannot maintain useful live tracking during short occlusions.
- **Learned trajectory prediction as the first baseline**: may become useful later, but it adds dataset and training complexity before the simpler physics-aware baseline is measured.

## Consequences

Prediction strategies need access to frame timestamps, table geometry, motion phase, and recent prediction error. Benchmarks must slice results by phase and occlusion state, not only by aggregate tracking score.
