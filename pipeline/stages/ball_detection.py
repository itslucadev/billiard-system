import logging
from typing import List

from models import Ball
from pipeline import Ctx, GlobalContext, Stage
from strategies.ball_detection import BallDetectionStrategy

logger = logging.getLogger("BALL_DETECTION")


class BallDetectionStage(Stage):
    name = "ball_detection"

    def __init__(self, strategy: BallDetectionStrategy):
        self.strategy = strategy

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.raw_balls = self.strategy.detect(
            ctx.warped_frame, g.table.empty_warped_frame
        )
        ctx.filtered_balls = filter_duplicate_balls(ctx.raw_balls)
        ctx.balls = ctx.filtered_balls

        if not ctx.balls:
            logging.warning("No balls detected")
            ctx.balls = Ball.empty()

        return ctx


def filter_duplicate_balls(
    balls: List[Ball],
    center_distance_factor: float = 0.75,
) -> List[Ball]:
    """Remove near-identical detections while preserving touching balls."""
    filtered: List[Ball] = []

    for ball in sorted(balls, key=_confidence, reverse=True):
        duplicate = False
        for kept in filtered:
            center_distance = float(
                ((ball.x - kept.x) ** 2 + (ball.y - kept.y) ** 2) ** 0.5
            )
            duplicate_threshold = center_distance_factor * max(ball.radius, kept.radius)
            if center_distance <= duplicate_threshold:
                duplicate = True
                break

        if not duplicate:
            filtered.append(ball)

    return sorted(filtered, key=lambda b: (b.x, b.y))


def _confidence(ball: Ball) -> float:
    return float(ball.confidence) if ball.confidence is not None else 1.0
