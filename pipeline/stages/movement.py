from modules import Movement
from pipeline.base import Ctx, GlobalContext, Stage


class MovementStage(Stage):
    name = "movement"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.balls = Movement.compute_movement(ctx.balls, g.tracker_state.get_history())
        return ctx
