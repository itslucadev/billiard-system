import logging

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

        return ctx
