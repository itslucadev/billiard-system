import logging

from models.motion import MotionState
from pipeline.base import Ctx, GlobalContext, Stage

logger = logging.getLogger("HIT_DETECTION")


class HitDetectionStage(Stage):
    name = "hit_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not ctx.balls or not g.tracker_state.get_history():
            logger.info("Skipping hit detection — no balls or history.")
            return ctx

        hits = g.hit_detector.detect_hits(
            ctx.balls,
            g.tracker_state.get_history_by_id(),
            ctx.index,
            g.motion_manager.reset_kalman,
        )

        ctx.hits = hits

        if hits:
            for h in hits:
                logger.info(h)

        self._log_global_motion_transition(ctx, g)

        return ctx

    def _log_global_motion_transition(self, ctx: Ctx, g: GlobalContext):
        prev_frames = g.tracker_state.get_history()
        prev_balls = prev_frames[-1] if prev_frames else []
        prev_any_moving = any(
            getattr(b.motion, "state", MotionState.STATIONARY) == MotionState.MOVING
            for b in prev_balls
        )
        curr_any_moving = any(
            getattr(b.motion, "state", MotionState.STATIONARY) == MotionState.MOVING
            for b in ctx.balls
        )
        if not prev_any_moving and curr_any_moving:
            moving_ids = [
                b.tracker_id
                for b in ctx.balls
                if getattr(b.motion, "state", MotionState.STATIONARY)
                == MotionState.MOVING
            ]
            logger.info(f"-> SOME_MOVING | frame={ctx.index} | moving_ids={moving_ids}")
        elif prev_any_moving and not curr_any_moving:
            logger.info(f"-> ALL_STATIONARY | frame={ctx.index}")
