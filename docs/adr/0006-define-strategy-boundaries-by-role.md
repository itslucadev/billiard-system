# Define strategy boundaries by role

Status: Accepted

## Context

The project needs to compare multiple detectors, trackers, predictors, cue models, and event detectors. The prototype already has strategy classes, but the boundaries are still tied to the linear frame pipeline and a single ball-detection stage.

## Decision

Strategies will be defined by domain role:

- ball detection
- optional cue detection
- duplicate/ghost detection filtering
- association/tracking
- prediction
- identity resolution
- table and ball-region visibility
- hit detection
- exercise evaluation

Combined experimental models are allowed, but their outputs must be normalized into role-specific messages before downstream stages consume them.

## Alternatives Rejected

- **One model owns all object logic**: convenient for demos, but hard to throttle, disable, benchmark, or replace per role.
- **One tracker owns detection, prediction, and identity**: hides failure modes and makes benchmark attribution harder.
- **Strategy boundaries by library name**: locks architecture to current tools rather than domain responsibilities.

## Consequences

Every strategy needs a stable input/output contract and model/config metadata. Benchmark results should attribute latency and errors to strategy roles, not only to the whole pipeline.
