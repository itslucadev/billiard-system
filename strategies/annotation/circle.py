# pipeline/stages/annotation/circle_annotator_strategy.py
import numpy as np
import supervision as sv

from config import STABLE_BALL_COLOR
from strategies.annotation.base import AnnotatorStrategy


class CircleAnnotatorStrategy(AnnotatorStrategy):
    """Draws circle overlays for each detected ball."""

    def __init__(self, color=STABLE_BALL_COLOR, thickness=5):
        self.circle_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(color),
            color_lookup=sv.ColorLookup.TRACK,
            thickness=thickness,
        )

    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        if detections is None or len(detections) == 0:
            return frame
        return self.circle_annotator.annotate(scene=frame, detections=detections)
