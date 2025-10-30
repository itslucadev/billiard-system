import logging
from typing import List

from models.ball import Ball
from pipeline.base import Ctx, GlobalContext, Stage

logger = logging.getLogger("MOVEMENT")


class MovementStage(Stage):
    """
    Computes movement for all balls using MotionManager.
    NEEDS TO BE AFTER TRACKING STAGE
    """

    name = "movement"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not g.tracker_state.get_history():
            logger.info("No history provided — skipping movement computation.")
            return ctx

        current_balls_by_id = {ball.tracker_id: ball for ball in ctx.balls}
        prev_balls_by_id = g.tracker_state.get_history_by_id()

        for tracker_id, ball in current_balls_by_id.items():
            if tracker_id is None:
                continue

            prev_balls: List[Ball] = prev_balls_by_id.get(tracker_id, [])
            if prev_balls is None or len(prev_balls) == 0:
                continue

            # Use MotionManager to compute motion
            ball.motion = g.motion_manager.compute_motion_for_ball(ball, prev_balls)

        ctx.balls = [ball for ball in current_balls_by_id.values()]

        return ctx
