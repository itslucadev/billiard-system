# Use frame timestamps as the system clock

Status: Accepted

## Context

The prototype assumes a fixed `1 / 60` frame delta. The target system must support video assets, live mobile streams, skipped live frames, variable processing rates, and possibly high-FPS capture. Frame index and assumed FPS are not reliable enough for velocity, acceleration, hit timing, episode boundaries, or synchronized feedback.

## Decision

Frame timestamps are the system clock for motion, tracking, events, episode feedback, exercise evaluation, and UI synchronization.

Every processed frame must carry a capture or presentation timestamp. Motion and event logic must use elapsed time between timestamps, not a fixed global frame delta.

## Alternatives Rejected

- **Fixed FPS configuration**: simple but physically wrong when processing at 30 FPS, 60 FPS, high FPS, or variable live-stream rates.
- **Receive-time timestamps for live streams**: easier on the desktop, but network jitter and decoding delay would corrupt motion estimates.
- **Frame index only**: useful as an ordering key, but not a physical timebase.

## Consequences

Video decoding and live streaming adapters must preserve timestamps. Benchmark annotations and result files must use timestamps, with frame numbers as secondary references.
