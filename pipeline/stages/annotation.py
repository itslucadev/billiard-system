from models.ball import Ball
from pipeline.base import Ctx, GlobalContext, Stage
from strategies.annotation.base import AnnotatorStrategy


class AnnotationStage(Stage):
    name = "annotation"

    def __init__(self, annotators: list[AnnotatorStrategy] | None = None):
        self.annotators = annotators

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if self.annotators is None or ctx.balls is None:
            ctx.annotated = ctx.cropped_frame
            return ctx

        frame = ctx.cropped_frame
        detections = Ball.to_supervision_detections(ctx.balls)

        for annotator in self.annotators:
            frame = annotator.annotate(frame, detections)

        ctx.annotated = frame
        return ctx
