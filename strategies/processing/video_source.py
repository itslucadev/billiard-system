import logging
from pathlib import Path
from typing import Iterator

import cv2 as cv
import numpy as np

logger = logging.getLogger("video-source")


def read_frames(path: Path, start: int = 0) -> Iterator[np.ndarray]:
    """Yield BGR frames from `start` on, decoded in hardware where possible.

    OpenCV's FFmpeg backend decodes 4K HEVC in software: ~13 ms per frame but
    ~100 ms of CPU time, i.e. about eight busy cores that the pipeline then
    lacks. The AVFoundation backend uses the Mac's media engine: ~3 ms and
    ~7 ms CPU per frame, frame-accurate seeking, pixels within ~0.7/255 of
    FFmpeg. FFmpeg stays as the fallback where AVFoundation is unavailable.
    """
    cap = cv.VideoCapture(str(path), cv.CAP_AVFOUNDATION)
    if not cap.isOpened():
        logger.warning("AVFoundation cannot open %s, decoding with FFmpeg", path)
        cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")

    try:
        if start:
            cap.set(cv.CAP_PROP_POS_FRAMES, start)
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame
    finally:
        cap.release()
