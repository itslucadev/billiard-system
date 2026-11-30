from pipeline.base import Ctx, GlobalContext, Stage


class TableDetectionStage(Stage):
    """Warps each frame to the top view of the table.

    With the current near top-down camera the raw frame is already within ~18 px
    of an axis-aligned rectangle, so the warp adds little here (~2 ms per 4K
    frame). It stays for setups where the camera is less well aligned.
    """

    name = "table_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if not g.table.is_ready():
            raise ValueError("Table is not ready")

        ctx.warped_frame = g.table.warp_perspective(ctx.original_frame)

        return ctx
