import logging
from pprint import pformat
from typing import List, Optional

import numpy as np
import supervision as sv

from config import (
    STABLE_BALL_COLOR,
)
from sort import Sort
from trajectory_annotator import TrajectoryAnnotator
from utils import generate_labels

logger = logging.getLogger("TABLE_STATE")


class TableState:
    def __init__(self):
        self.current_frame: int = 0
        self.tracker = Sort(
            max_age=6000,
            min_hits=10,
            iou_threshold=0.05,
            use_distance_matching=True,
            distance_weight=0.5,
            max_match_distance=250,
        )
        self.trajectory_annotator = TrajectoryAnnotator()
        self.circle_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(STABLE_BALL_COLOR),
            color_lookup=sv.ColorLookup.TRACK,
            thickness=5,
        )
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.TOP_CENTER,
            color=sv.Color.BLUE,
            color_lookup=sv.ColorLookup.TRACK,
        )
        self.current_detections: Optional[sv.Detections] = None
        self.detections_history: List[Optional[sv.Detections]] = []
        self.max_untracked_frames = 60
        self.frame_data_history: List[Optional[np.ndarray]] = []

    def update_detections(
        self, detections: sv.Detections, frame_num: int, frame_data: np.ndarray = None
    ):
        self.current_frame = frame_num

        self._update_detections_history(detections)
        self._update_frame_data_history(frame_data)

        detections = self.tracker.update(detections)

        logger.debug(f"Detections after Tracker: {pformat(detections)}")

        self.current_detections = detections

    def _update_detections_history(self, detections: sv.Detections):
        if self.current_detections is not None:
            self.detections_history.append(detections)
            if len(self.detections_history) > self.max_untracked_frames:
                self.detections_history.pop(0)

    def get_current_detections(self) -> Optional[sv.Detections]:
        return self.current_detections

    def get_detections_history(self) -> List[Optional[sv.Detections]]:
        return self.detections_history

    def _update_frame_data_history(self, frame_data: np.ndarray):
        if frame_data is not None:
            self.frame_data_history.append(frame_data)
            if len(self.frame_data_history) > self.max_untracked_frames:
                self.frame_data_history.pop(0)

    def get_frame_data_history(self) -> List[Optional[np.ndarray]]:
        return self.frame_data_history

    def get_previous_detections(self) -> Optional[sv.Detections]:
        return self.detections_history[-1] if self.detections_history else None

    def get_previous_frame_data(self) -> Optional[np.ndarray]:
        return self.frame_data_history[-1] if self.frame_data_history else None

    def annotate(self, frame):
        """Draw detections and trajectories on the frame."""
        if self.current_detections is None or len(self.current_detections) == 0:
            return frame

        # Draw trajectories
        # frame = self.trajectory_annotator.annotate(
        #     scene=frame,
        #     detections=self.current_detections,
        #     frame_count=self.current_frame,
        # )

        # Draw circles using supervision's CircleAnnotator
        frame = self.circle_annotator.annotate(
            scene=frame, detections=self.current_detections
        )

        labels = generate_labels(self.current_detections)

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
