"""
Utility functions for pool table and ball detection
"""

import numpy as np
from sklearn.cluster import KMeans


def format_ball_label(class_name):
    if class_name.startswith("ball_"):
        ball_type = class_name[5:]  # Remove "ball_" prefix
        if ball_type == "white":
            return "White Ball"
        else:
            # Convert "01", "02", etc. to "1", "2", etc.
            ball_number = str(int(ball_type))
            return f"{ball_number} Ball"
    return class_name


def find_dominant_color(image, n_clusters=3):
    """
    Find the dominant color in an image using KMeans clustering

    Args:
        image (numpy.ndarray): Image in any color format
        n_clusters (int): Number of color clusters to find

    Returns:
        int: dominant_hue
    """
    pixels = image.copy().reshape(-1, 3)

    # Sample pixels to speed up computation (use every 10th pixel)
    if len(pixels) > 100000:
        step = len(pixels) // 100000
        pixels = pixels[::step]

    kmeans = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42).fit(pixels)

    # Find cluster with most pixels
    counts = np.bincount(kmeans.labels_)
    dominant_idx = np.argmax(counts)
    dominant_hue = kmeans.cluster_centers_[dominant_idx][0]

    return dominant_hue


def gradient(line):
    x1, y1, x2, y2 = line
    return float("inf") if x2 - x1 == 0 else (y2 - y1) / (x2 - x1)
