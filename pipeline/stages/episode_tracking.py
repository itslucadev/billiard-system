import logging

from pipeline.base import Ctx, GlobalContext, Stage

logger = logging.getLogger("EPISODE_TRACKING")


class EpisodeTrackingStage(Stage):
    name = "episode_tracking"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not ctx.balls:
            return ctx

        detected_balls = [
            ball for ball in ctx.balls if ball.extra.get("evidence") != "prediction"
        ]
        if not detected_balls:
            return ctx

        g.episode_manager.update(ctx.index, detected_balls)

        return ctx
