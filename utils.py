import logging
from typing import List

import cv2 as cv
import numpy as np
import supervision as sv

logger = logging.getLogger("UTILS")


def generate_labels(detections: sv.Detections) -> List[str]:
    labels = []
    for i in range(len(detections)):
        labels.append(
            f"#{detections.tracker_id[i] if detections.tracker_id is not None else 'NO ID'}"
        )
    return labels


def find_dominant_lab(lab: np.ndarray) -> np.ndarray:
    """Median Lab colour of the most common coarse colour bin (the cloth on an empty table)."""
    small = cv.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
    pixels = small.reshape(-1, 3).astype(np.int32)
    # L in 8 bins, a/b in 64 bins each
    keys = (pixels[:, 0] // 32) * 4096 + (pixels[:, 1] // 4) * 64 + pixels[:, 2] // 4
    dominant = np.bincount(keys).argmax()
    return np.median(pixels[keys == dominant], axis=0)


def cloth_mask(frame: np.ndarray, lightness_weight: float = 0.5) -> np.ndarray:
    """Binary mask of pixels close in colour to the dominant (cloth) colour.

    Distance is measured in Lab with lightness down-weighted, so lighting falloff
    across the table matters less than an actual change of material. The cut-off
    is chosen per image with Otsu instead of fixed HSV margins.
    """
    lab = cv.cvtColor(frame, cv.COLOR_BGR2LAB).astype(np.float32)
    ref = find_dominant_lab(lab)
    diff = lab - ref
    diff[..., 0] *= lightness_weight
    distance = np.sqrt((diff**2).sum(axis=2))

    distance8 = cv.GaussianBlur(
        np.clip(distance * 2, 0, 255).astype(np.uint8), (9, 9), 0
    )
    threshold, _ = cv.threshold(distance8, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return (distance8 < threshold).astype(np.uint8) * 255
