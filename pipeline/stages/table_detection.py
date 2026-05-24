from pipeline.base import Ctx, GlobalContext, Stage


class TableDetectionStage(Stage):
    name = "table_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not g.table.is_ready():
            raise ValueError("Table is not ready")

        ctx.warped_frame = g.table.warp_perspective(ctx.original_frame)
        if g.table.empty_warped_frame is None:
            g.table.empty_warped_frame = g.table.warp_perspective(g.table.empty_frame)

        # cv.imwrite("warped_frame.png", ctx.warped_frame)

        return ctx
