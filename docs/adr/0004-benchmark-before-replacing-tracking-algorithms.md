# Benchmark before replacing tracking algorithms

Status: Accepted

## Context

The system has multiple plausible paths: YOLO variants, YOLO segmentation, ByteTrack, OC-SORT, BoT-SORT with domain appearance, physics-aware Kalman prediction, cue detection, and offline tracklet repair. The current prototype is slow and not reliable enough, but the dominant failure mode is not yet measured.

## Decision

Build a replay benchmark before replacing core tracking algorithms.

The benchmark must run the current prototype and future strategies on the same clips, with timestamped frames, stage telemetry, lightweight annotations, tracking metrics, occlusion recovery metrics, event timestamp accuracy, and exercise evaluation correctness.

## Alternatives Rejected

- **Swap in a new tracker first**: likely to move the failure around without proving the improvement.
- **Optimize YOLO first**: detector latency may be the bottleneck, but ID stability, occlusion recovery, or timestamp handling may be more important.
- **Build a full training dataset before benchmarking**: too expensive before the evaluation loop itself exists.

## Consequences

The first implementation work should produce baseline measurements, not a new tracker. Track-level annotation cost is now explicit: HOTA/IDF1 and ID-switch metrics require object identity labels across frames, so the first dataset must be small but carefully selected.
