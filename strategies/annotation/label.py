# pipeline/stages/annotation/label_annotator_strategy.py
import numpy as np
import supervision as sv

from strategies.annotation.base import AnnotatorStrategy
from utils import generate_labels


class LabelAnnotatorStrategy(AnnotatorStrategy):
    """Adds text labels to tracked balls."""

    def __init__(self):
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.TOP_CENTER,
            color=sv.Color.BLUE,
            color_lookup=sv.ColorLookup.TRACK,
        )

    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        if detections is None or len(detections) == 0:
            return frame

        labels = generate_labels(detections)
        return self.label_annotator.annotate(
            scene=frame, detections=detections, labels=labels
        )
