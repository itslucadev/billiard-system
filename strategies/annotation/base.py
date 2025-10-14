# pipeline/stages/annotation/base_annotator_strategy.py
from abc import ABC, abstractmethod

import numpy as np
import supervision as sv


class AnnotatorStrategy(ABC):
    """Base interface for all frame annotation strategies."""

    @abstractmethod
    def annotate(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """Apply annotations on the frame."""
        pass
