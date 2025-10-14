from pipeline.base import Ctx, GlobalContext, Stage


class HitDetectionStage(Stage):
    name = "hit_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.hits = g.hit_detector.detect_hits(
            balls=ctx.balls,
            tracker_state=g.tracker_state,
            table_points=g.table.table_points,
            frame_idx=ctx.index,
        )
        return ctx
