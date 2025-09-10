from typing import Optional

import supervision as sv

from config import (
    STABLE_BALL_COLOR,
)
from trajectory_annotator import TrajectoryAnnotator


class TableState:
    def __init__(self):
        self.current_frame: int = 0
        self.tracker = sv.ByteTrack()
        self.smoother = sv.DetectionsSmoother()
        self.trajectory_annotator = TrajectoryAnnotator()
        self.circle_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(STABLE_BALL_COLOR),
            thickness=5,
        )
        self.label_annotator = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER)
        self.current_detections: Optional[sv.Detections] = None

    def update_detections(self, detections: sv.Detections, frame_num: int):
        """Update detections using ByteTrack and supervision."""
        self.current_frame = frame_num

        if detections is None or len(detections) == 0:
            self.current_detections = sv.Detections.empty()
            return

        detections = self.tracker.update_with_detections(detections)
        detections = self.smoother.update_with_detections(detections)

        self.current_detections = detections

    def get_current_detections(self) -> Optional[sv.Detections]:
        """Get current tracked and smoothed detections."""
        return self.current_detections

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

        # Draw labels using supervision's LabelAnnotator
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
