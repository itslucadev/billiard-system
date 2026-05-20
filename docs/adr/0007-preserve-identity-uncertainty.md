# Preserve identity uncertainty

Status: Accepted

## Context

Billiard ball identity can become genuinely ambiguous during occlusion, overlap, collision, motion blur, or when two visually similar balls separate after being hidden. A live system still needs to display the best current estimate, but exercise evaluation should not silently convert uncertainty into false confidence.

## Decision

Tracked ball identity must carry uncertainty when the evidence is insufficient.

The system should keep stable tracker IDs where possible, but it must represent ambiguous identity states explicitly. Background episode analysis may reconcile tracklets using future evidence, table geometry, ball appearance, physics, and exercise expectations.

## Alternatives Rejected

- **Always assign the most likely ID as truth**: makes the UI simple but corrupts hit and exercise feedback when IDs swap.
- **Drop ambiguous tracks immediately**: avoids false certainty but breaks live tracking and loses useful evidence.
- **Require ball appearance classification before tracking**: helpful later, but not reliable enough to be a prerequisite.

## Consequences

Tracked states and episode feedback need confidence or ambiguity fields. The UI should be able to show provisional IDs, and benchmark results must count identity uncertainty separately from hard ID switches when possible.
