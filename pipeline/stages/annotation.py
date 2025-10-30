import cv2 as cv

from models.ball import Ball
from pipeline.base import Ctx, GlobalContext, Stage
from strategies.annotation.base import AnnotatorStrategy


class AnnotationStage(Stage):
    name = "annotation"

    def __init__(self, annotators: list[AnnotatorStrategy] | None = None):
        self.annotators = annotators

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        if self.annotators is None or ctx.balls is None:
            ctx.annotated = ctx.warped_frame
            return ctx

        frame = ctx.warped_frame
        detections = Ball.to_supervision_detections(ctx.balls)

        for annotator in self.annotators:
            frame = annotator.annotate(frame, detections)

        ctx.annotated = frame

        # Save annotated frames, when there are hits
        if ctx.hits:
            for hit in ctx.hits:
                cv.imwrite(f"hit_detections/{hit.frame}-{hit.ball_id}.png", frame)

        return ctx
