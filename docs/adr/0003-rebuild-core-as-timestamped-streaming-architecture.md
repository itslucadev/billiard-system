# Use a message-passing streaming runtime

Status: Accepted

## Context

The current prototype processes each frame through a sequential `process_frame` loop. That is useful for experimentation, but the target system has different timing requirements:

- video asset sessions need synchronized playback
- live sessions need bounded latency and latest-frame behavior
- episode feedback may use future frames and run after live tracking
- telemetry and benchmarking need stage-level timing

Those requirements create fanout and asynchronous work. A linear mutable context makes those boundaries hard to reason about.

## Decision

The new core runtime will use timestamped messages passed between bounded stages instead of one mutable frame context flowing through one blocking loop.

Stages should communicate through explicit data messages such as timestamped frames, projected frames, detection sets, tracked states, episode events, and feedback results. Each edge must declare whether it is synchronous, asynchronous, ordered, latest-frame, lossy, or lossless.

## Alternatives Rejected

- **Keep the sequential `process_frame` loop and optimize it**: useful as a short-term baseline, but it cannot represent live fanout, background feedback, and explicit backpressure cleanly.
- **Fully independent services immediately**: too much operational overhead for the current prototype; in-process message passing is enough first.
- **Threading hidden inside individual stages**: makes timing and backpressure invisible to benchmarks.

## Consequences

Every stage needs a clear input/output contract and telemetry. Queue bounds and drop policies become part of architecture, not incidental implementation details. The prototype pipeline can be adapted behind compatibility wrappers while the new core is introduced.
