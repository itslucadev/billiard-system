from pipeline.base import Ctx, GlobalContext, Stage


class HitDetectionStage(Stage):
    name = "hit_detection"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        g.hit_detector.update_motion(ctx.balls)
        return ctx