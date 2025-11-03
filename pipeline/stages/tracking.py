import logging

from pipeline import Ctx, GlobalContext, Stage
from strategies.tracking import TrackingStrategy

logger = logging.getLogger("TRACKING")


class TrackingStage(Stage):
    name = "tracking"

    def __init__(self, strategy: TrackingStrategy):
        self.strategy = strategy
        self.first_frame_processed = False

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.balls = self.strategy.update(ctx.balls, ctx.warped_frame, g.tracker_state)

        logger.debug(f"Tracks: {ctx.balls}")

        if (
            not self.first_frame_processed
            and ctx.balls
            and g.exercise_validator is not None
        ):
            logger.info(
                "First frame with balls detected, initializing exercise mapping"
            )
            g.exercise_validator.initialize_ball_mapping(ctx.balls)
            self.first_frame_processed = True

        return ctx
