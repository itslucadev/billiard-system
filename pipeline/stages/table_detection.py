from pipeline.base import Ctx, GlobalContext, Stage


class TableDetectionStage(Stage):
    name = "table_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not g.table.is_ready():
            raise ValueError("Table is not ready")

        ctx.warped_frame = g.table.warp_perspective(ctx.original_frame)

        return ctx
