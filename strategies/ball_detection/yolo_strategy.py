import logging
from typing import List

import numpy as np
import torch
from ultralytics import YOLO

from models import Ball

from .base import BallDetectionStrategy

logger = logging.getLogger("BALL_DETECTION")


class YOLOBallDetectionStrategy(BallDetectionStrategy):
    def __init__(
        self,
        model_path: str = "strategies/ball_detection/poolvision-yolo26n-detect.mlpackage",
        min_confidence: float = 0.5,
        imgsz: int = 960,
    ):
        r"""imgsz is the long side the warped frame is resized to before inference.
        It sets the ball size the network sees (~88 px ball * imgsz / 3486 px frame)
        and was chosen by measuring detection errors on real video per size.

        The default is a CoreML export (Apple Neural Engine/GPU, ~2x faster than
        PyTorch on MPS). A .pt path runs through PyTorch instead. coremltools 9
        cannot convert with numpy >= 2.4, so export once in a separate env, from
        strategies/ball_detection/:

            uv run --isolated --no-project --python 3.11 \
              --with ultralytics==8.4.223 --with coremltools==9.0 \
              --with "numpy<2.3" --with torch==2.8.0 python -I -c \
              "from ultralytics import YOLO; YOLO('poolvision-yolo26n-detect.pt')\
              .export(format='coreml', imgsz=[512, 960], half=True)"

        Do not pass nms=False: it switches YOLO26 to its NMS-free head, which
        duplicates and drops balls here. The export input size is fixed, so
        imgsz must stay 960 for it.
        """
        self.model_path = model_path
        self.min_confidence = min_confidence
        self.imgsz = imgsz
        self.model = None
        self.device = self._get_device()
        self._load_model()

    def _get_device(self) -> str:
        if self.model_path.endswith(".mlpackage"):
            return "cpu"  # CoreML picks Neural Engine/GPU itself
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            raise ValueError("No device available")

    def _load_model(self):
        try:
            self.model = YOLO(self.model_path, task="detect")
            logger.info(f"YOLO model loaded on device: {self.device}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise

    def detect(
        self,
        current_frame: np.ndarray,
        reference_frame: np.ndarray,
    ) -> List[Ball]:
        if self.model is None:
            logger.error("YOLO model not loaded")
            return []

        try:
            results = self.model(
                current_frame, imgsz=self.imgsz, device=self.device, verbose=False
            )

            balls: List[Ball] = []

            for result in results:
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy()

                    for i, (box, conf, class_id) in enumerate(
                        zip(boxes, confidences, class_ids)
                    ):
                        x1, y1, x2, y2 = box

                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        width = x2 - x1
                        height = y2 - y1
                        radius = int((width + height) / 4)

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
