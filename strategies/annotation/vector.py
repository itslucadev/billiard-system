from typing import Optional

import cv2 as cv
import numpy as np
import supervision as sv

from strategies.annotation.base import AnnotatorStrategy


class MotionAnnotatorStrategy(AnnotatorStrategy):
    def __init__(
        self,
        color: tuple[int, int, int] = (255, 0, 0),
        thickness: int = 5,
        scale: float = 50.0,
    ):
        self.color = color
        self.thickness = thickness
        self.scale = scale
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.BOTTOM_CENTER,
            color=sv.Color.BLUE,
            color_lookup=sv.ColorLookup.TRACK,
        )

    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        if detections is None or len(detections) == 0:
            return frame

        for xyxy, _mask, _confidence, _class_id, _tracker_id, data in detections:
            cx = int((xyxy[0] + xyxy[2]) / 2)
            cy = int((xyxy[1] + xyxy[3]) / 2)

            direction: Optional[np.ndarray] = None
            state: Optional[str] = None

            if data.get("direction") is not None:
                direction = data.get("direction").astype(float)
            if data.get("state") is not None:
                state = str(data.get("state")).lower()

            if direction is not None and not np.all(direction == 0):
                dx, dy = direction * self.scale
                p1 = (cx, cy)
                p2 = (int(cx + dx), int(cy + dy))
                draw_color = (
                    (0, 255, 0)
                    if (state is not None and state != "stationary")
                    else (0, 0, 255)
                )
                cv.arrowedLine(frame, p1, p2, draw_color, self.thickness, tipLength=0.1)

        return frame
