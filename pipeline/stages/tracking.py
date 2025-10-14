import logging

from pipeline import Ctx, GlobalContext, Stage
from strategies.tracking import TrackingStrategy

logger = logging.getLogger("TRACKING")


class TrackingStage(Stage):
    name = "tracking"

    def __init__(self, strategy: TrackingStrategy):
        self.strategy = strategy

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.balls = self.strategy.update(ctx.balls, ctx.cropped_frame, g.tracker_state)

        logger.debug(f"Tracks: {ctx.balls}")

        return ctx
