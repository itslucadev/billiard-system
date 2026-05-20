# Keep cue detection separate from core ball tracking

Status: Accepted

## Context

Cue and cue-tip detection could improve hit classification, especially for first-contact evidence, no-contact cases, double hits, and wrong-ball contacts. However, cue detection is not required to keep balls tracked, and it may be too slow or unreliable to run on every live frame.

## Decision

Cue detection will be a separate optional detector role, not part of the mandatory real-time ball-tracking path.

The core system must work with balls alone. Cue detections may be used as additional evidence for hit detection and episode feedback when available. They may be disabled, throttled, cropped, or run at a different rate than ball detection.

## Alternatives Rejected

- **Single mandatory combined ball+cue model**: simpler to train experimentally, but it makes cue latency and cue false negatives a hard dependency for live tracking.
- **No cue model boundary at all**: would bury cue logic inside hit detection and make it hard to benchmark or disable.
- **Cue detection only in offline mode**: too restrictive; live cue evidence may be useful near shot start if it is fast enough.

## Consequences

Detector outputs need to be role-based. A combined experimental model can still exist, but its outputs must be split into ball detections and cue detections before downstream processing.
