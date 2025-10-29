import logging

import cv2 as cv

from models import Ball
from pipeline import Ctx, GlobalContext, Stage
from strategies.ball_detection import BallDetectionStrategy

logger = logging.getLogger("BALL_DETECTION")


class BallDetectionStage(Stage):
    name = "ball_detection"

    def __init__(self, strategy: BallDetectionStrategy):
        self.strategy = strategy

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.balls = self.strategy.detect(ctx.warped_frame, g.table.empty_warped_frame)
        # logger.debug(f"Balls: {ctx.balls}")

        if not ctx.balls:
            logging.warning("No balls detected")
            ctx.balls = Ball.empty()

        if ctx.index == 747:
            cv.waitKey(1)

        return ctx
