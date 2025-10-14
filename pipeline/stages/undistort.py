from pipeline.base import Ctx, GlobalContext, Stage
from utils import get_undistorted_remapped_frame


class UndistortStage(Stage):
    name = "undistort"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.original_frame = get_undistorted_remapped_frame(ctx.original_frame)
        return ctx
