# pipeline/stages/annotation/circle_annotator_strategy.py
import numpy as np
import supervision as sv

from strategies.annotation.base import AnnotatorStrategy


class CircleAnnotatorStrategy(AnnotatorStrategy):
    """Draws circle overlays for each detected ball with different colors based on motion state."""

    def __init__(
        self,
        stationary_color=(0, 0, 255),
        moving_color=(0, 255, 0),
        prediction_color=(255, 0, 255),
        thickness=5,
    ):
        self.stationary_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(stationary_color),
            color_lookup=sv.ColorLookup.TRACK,
            thickness=thickness,
        )
        self.moving_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(moving_color),
            color_lookup=sv.ColorLookup.TRACK,
            thickness=thickness,
        )
        self.prediction_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(prediction_color),
            color_lookup=sv.ColorLookup.TRACK,
            thickness=max(2, thickness - 2),
        )

    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        if detections is None or len(detections) == 0:
            return frame

        stationary_indices = []
        moving_indices = []
        prediction_indices = []

        for i, (xyxy, mask, confidence, class_id, tracker_id, data) in enumerate(
            detections
        ):
            evidence = None
            if data.get("evidence") is not None:
                evidence = str(data.get("evidence")).lower()

            state = None
            if data.get("state") is not None:
                state = str(data.get("state")).lower()

            if evidence == "prediction":
                prediction_indices.append(i)
            elif state == "stationary":
                stationary_indices.append(i)
            else:
                moving_indices.append(i)

        if stationary_indices:
            stationary_detections = detections[stationary_indices]
            frame = self.stationary_annotator.annotate(
                scene=frame, detections=stationary_detections
            )

        if moving_indices:
            moving_detections = detections[moving_indices]
            frame = self.moving_annotator.annotate(
                scene=frame, detections=moving_detections
            )

        if prediction_indices:
            prediction_detections = detections[prediction_indices]
            frame = self.prediction_annotator.annotate(
                scene=frame, detections=prediction_detections
            )

        return frame
