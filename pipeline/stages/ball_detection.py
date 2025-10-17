import logging

from models import Ball
from pipeline import Ctx, GlobalContext, Stage
from strategies.ball_detection import BallDetectionStrategy

logger = logging.getLogger("BALL_DETECTION")


class BallDetectionStage(Stage):
    name = "ball_detection"

    def __init__(self, strategy: BallDetectionStrategy):
        self.strategy = strategy

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        balls = self.strategy.detect(
            ctx.warped_frame, g.table.empty_warped_frame, g.table.last_warped_frame
        )
        logger.debug(f"Balls: {balls}")
        ctx.balls = balls

        if not ctx.balls:
            logging.warning("No balls detected")
            ctx.balls = Ball.empty()

        g.table.last_warped_frame = ctx.warped_frame
        return ctx
