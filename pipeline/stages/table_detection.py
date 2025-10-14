from pipeline.base import Ctx, GlobalContext, Stage


class TableDetectionStage(Stage):
    name = "table_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not g.table.is_ready():
            raise ValueError("Table is not ready")

        # Crop current and empty frame to table
        ctx.cropped_frame = g.table.crop_to_table(ctx.original_frame)
        g.table.empty_cropped_frame = g.table.crop_to_table(g.table.empty_frame)

        if not g.table.is_ready():
            raise RuntimeError("Table could not be initialized.")

        return ctx
