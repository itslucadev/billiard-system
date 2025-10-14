from typing import Optional

import cv2 as cv
import numpy as np
import supervision as sv

from strategies.annotation.base import AnnotatorStrategy


class MotionAnnotatorStrategy(AnnotatorStrategy):
    def __init__(
        self,
        color: tuple[int, int, int] = (0, 255, 255),
        thickness: int = 2,
        scale: float = 1.0,
    ):
        self.color = color
        self.thickness = thickness
        self.scale = scale
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.BOTTOM_CENTER,
            color=sv.Color.YELLOW,
            color_lookup=sv.ColorLookup.TRACK,
        )

    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        if detections is None or len(detections) == 0:
            return frame

        labels: list[str] = []
        for i in range(len(detections)):
            cx = int((detections.xyxy[i][0] + detections.xyxy[i][2]) / 2)
            cy = int((detections.xyxy[i][1] + detections.xyxy[i][3]) / 2)

            direction: Optional[np.ndarray] = None
            velocity: Optional[float] = None
            acceleration: Optional[float] = None

            if "direction" in detections.data:
                d = detections.data["direction"][i]
                if d is not None and not np.any(np.isnan(d)):
                    direction = d.astype(float)
            if "velocity" in detections.data:
                v = detections.data["velocity"][i]
                if v is not None and not np.isnan(v):
                    velocity = float(v)
            if "acceleration" in detections.data:
                a = detections.data["acceleration"][i]
                if a is not None and not np.isnan(a):
                    acceleration = float(a)

            if direction is not None:
                dx, dy = direction * self.scale
                p1 = (cx, cy)
                p2 = (int(cx + dx), int(cy + dy))
                cv.arrowedLine(frame, p1, p2, self.color, self.thickness, tipLength=0.3)

            parts = []
            if velocity is not None:
                parts.append(f"v={velocity:.1f}")
            if acceleration is not None:
                parts.append(f"a={acceleration:.1f}")
            labels.append(" ".join(parts) if parts else "")

        if any(label for label in labels):
            frame = self.label_annotator.annotate(
                scene=frame, detections=detections, labels=labels
            )
        return frame
