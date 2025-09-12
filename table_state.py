import logging
from typing import List, Optional

import numpy as np
import supervision as sv

from config import (
    STABLE_BALL_COLOR,
)
from trajectory_annotator import TrajectoryAnnotator

logger = logging.getLogger(__name__)


class TableState:
    def __init__(self):
        self.current_frame: int = 0
        self.tracker = sv.ByteTrack(lost_track_buffer=500, minimum_consecutive_frames=5)
        self.smoother = sv.DetectionsSmoother()
        self.trajectory_annotator = TrajectoryAnnotator()
        self.circle_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(STABLE_BALL_COLOR),
            thickness=5,
        )
        self.label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER)
        self.current_detections: Optional[sv.Detections] = None
        self.detections_history: List[Optional[sv.Detections]] = []
        self.frame_data_history: List[Optional[np.ndarray]] = []

    def update_detections(
        self, detections: sv.Detections, frame_num: int, frame_data: np.ndarray = None
    ):
        """Update detections using ByteTrack and supervision."""
        self.current_frame = frame_num

        # Store current state in history before updating
        if self.current_detections is not None:
            self.detections_history.append(self.current_detections)
            # Keep only last 5 detections
            if len(self.detections_history) > 5:
                self.detections_history.pop(0)

        if frame_data is not None:
            self.frame_data_history.append(frame_data)
            # Keep only last 5 frame data
            if len(self.frame_data_history) > 5:
                self.frame_data_history.pop(0)

        if detections is None or len(detections) == 0:
            self.current_detections = sv.Detections.empty()
            return

        detections = self.tracker.update_with_detections(detections)
        logger.debug(f"Detections after tracker: {detections}, {len(detections)}")
        # detections = self.smoother.update_with_detections(detections)
        logger.debug(f"Detections after smoother: {detections}, {len(detections)}")

        self.current_detections = detections

    def get_current_detections(self) -> Optional[sv.Detections]:
        """Get current tracked and smoothed detections."""
        return self.current_detections

    def get_detections_history(self) -> List[Optional[sv.Detections]]:
        """Get history of detections (last 5 frames)."""
        return self.detections_history

    def get_frame_data_history(self) -> List[Optional[np.ndarray]]:
        """Get history of frame data (last 5 frames)."""
        return self.frame_data_history

    def get_previous_detections(self) -> Optional[sv.Detections]:
        """Get the most recent previous detections."""
        return self.detections_history[-1] if self.detections_history else None

    def get_previous_frame_data(self) -> Optional[np.ndarray]:
        """Get the most recent previous frame data."""
        return self.frame_data_history[-1] if self.frame_data_history else None

    def annotate(self, frame):
        """Draw detections and trajectories on the frame."""
        if self.current_detections is None or len(self.current_detections) == 0:
            return frame

        # Draw trajectories
        frame = self.trajectory_annotator.annotate(
            scene=frame,
            detections=self.current_detections,
            frame_count=self.current_frame,
        )

        # Draw circles using supervision's CircleAnnotator
        frame = self.circle_annotator.annotate(
            scene=frame, detections=self.current_detections
        )

        # Create labels for each detection
        labels = []
        for i in range(len(self.current_detections)):
            tracker_id = (
                self.current_detections.tracker_id[i]
                if self.current_detections.tracker_id is not None
                else i
            )
            labels.append(f"#{tracker_id}")

        frame = self.label_annotator.annotate(
            scene=frame, detections=self.current_detections, labels=labels
        )

        return frame

    def clear_trajectories(self):
        """Clear all trajectories."""
        self.trajectory_annotator._clear_trajectories()

    def get_detection_count(self) -> int:
        """Get the number of current detections."""
        if self.current_detections is None:
            return 0
        return len(self.current_detections)
