import logging
from typing import List

import numpy as np
import torch
from ultralytics import YOLO

from models import Ball

from .base import BallDetectionStrategy

logger = logging.getLogger("BALL_DETECTION")


class YOLOBallDetectionStrategy(BallDetectionStrategy):
    """
    YOLO-based ball detection strategy using YOLOv11.
    Loads the custom trained model for billiard ball detection.
    """

    def __init__(
        self,
        model_path: str = "strategies/ball_detection/yolo11-billiard-balls.pt",
        min_confidence: float = 0.3,
    ):
        self.model_path = model_path
        self.min_confidence = min_confidence
        self.model = None
        self.device = self._get_device()
        self._load_model()

    def _get_device(self) -> str:
        """Determine the best available device for inference."""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"

    def _load_model(self):
        """Load the YOLO model on the specified device."""
        try:
            self.model = YOLO(self.model_path)
            logger.info(f"YOLO model loaded on device: {self.device}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise

    def detect(
        self,
        current_frame: np.ndarray,
        reference_frame: np.ndarray,
    ) -> List[Ball]:
        """
        Detect balls using YOLO model.
        Note: YOLO doesn't use reference_frame, but we keep the interface consistent.
        """
        if self.model is None:
            logger.error("YOLO model not loaded")
            return []

        try:
            # Run YOLO inference
            results = self.model(current_frame, device=self.device, verbose=False)

            balls: List[Ball] = []

            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy()

                    for i, (box, conf, class_id) in enumerate(
                        zip(boxes, confidences, class_ids)
                    ):
                        x1, y1, x2, y2 = box

                        # Calculate center and radius
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        width = x2 - x1
                        height = y2 - y1
                        radius = int(
                            (width + height) / 4
                        )  # Average of half-width and half-height

                        # Filter by confidence only
                        if conf > self.min_confidence:
                            balls.append(
                                Ball(
                                    x=center_x,
                                    y=center_y,
                                    radius=radius,
                                    confidence=float(conf),
                                    class_id=int(class_id),
                                )
                            )

            return balls

        except Exception as e:
            logger.error(f"YOLO detection failed: {e}")
            return []
