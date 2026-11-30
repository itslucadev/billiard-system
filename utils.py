import logging
from typing import List

import numpy as np
import supervision as sv
from sklearn.cluster import KMeans

logger = logging.getLogger("UTILS")


def generate_labels(detections: sv.Detections) -> List[str]:
    labels = []
    for i in range(len(detections)):
        labels.append(
            f"#{detections.tracker_id[i] if detections.tracker_id is not None else 'NO ID'}"
        )
    return labels


def find_dominant_hsv(image):
    pixels = image.copy().reshape(-1, 3)

    if len(pixels) > 100000:
        step = len(pixels) // 100000
        pixels = pixels[::step]

    # 3 Clusters for H, S, V
    kmeans = KMeans(n_clusters=3, n_init="auto", random_state=42).fit(pixels)

    # Find cluster with most pixels
    counts = np.bincount(kmeans.labels_)
    dominant_idx = np.argmax(counts)
    dominant_hsv = kmeans.cluster_centers_[dominant_idx]

    return dominant_hsv
