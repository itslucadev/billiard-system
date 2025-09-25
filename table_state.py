import logging
from typing import List, Optional

import numpy as np
import supervision as sv

from config import (
    STABLE_BALL_COLOR,
)
from sort import Sort
from trajectory_annotator import TrajectoryAnnotator
from utils import (
    recover_unmatched_detections,
    sort_tracks_to_supervision,
    supervision_to_sort_input,
)

logger = logging.getLogger(__name__)


class TableState:
    def __init__(self):
        self.current_frame: int = 0
        self.tracker = Sort(
            max_age=6000,
            min_hits=10,
            iou_threshold=0.05,
            use_distance_matching=True,
            distance_weight=0.5,
            max_match_distance=500,
        )
        self.smoother = sv.DetectionsSmoother()
        self.trajectory_annotator = TrajectoryAnnotator()
        self.circle_annotator = sv.CircleAnnotator(
            color=sv.Color.from_bgr_tuple(STABLE_BALL_COLOR),
            thickness=5,
        )
        self.label_annotator = sv.LabelAnnotator(
            text_position=sv.Position.TOP_CENTER, color=sv.Color.BLUE
        )
        self.current_detections: Optional[sv.Detections] = None
        self.detections_history: List[Optional[sv.Detections]] = []
        self.max_untracked_frames = 60
        self.frame_data_history: List[Optional[np.ndarray]] = []

    def update_detections(
        self, detections: sv.Detections, frame_num: int, frame_data: np.ndarray = None
    ):
        """Update detections using ByteTrack and supervision."""
        self.current_frame = frame_num

        # Store current state in history before updating
        if self.current_detections is not None:
            self.detections_history.append(self.current_detections)
            if len(self.detections_history) > self.max_untracked_frames:
                self.detections_history.pop(0)

        if frame_data is not None:
            self.frame_data_history.append(frame_data)
            if len(self.frame_data_history) > self.max_untracked_frames:
                self.frame_data_history.pop(0)

        if detections is None or len(detections) == 0:
            tracks = self.tracker.update(np.empty((0, 5)))
            self.current_detections = sort_tracks_to_supervision(
                tracks, {"xyxy": np.empty((0, 4)), "per_index": []}
            )
            return

        dets_array, dets_meta = supervision_to_sort_input(detections)
        tracks, unmatched = self.tracker.update(dets_array)
        detections = sort_tracks_to_supervision(tracks, dets_meta)

        # Current unmatched detections (e.g. occluded ball)
        unmatched_detections = recover_unmatched_detections(
            unmatched_tracks=unmatched,
            detections_history=self.detections_history,
            max_untracked_frames=self.max_untracked_frames,
        )

        detections = sv.Detections.merge([detections, unmatched_detections])

        logger.debug(
            f"Unmatched detections: {unmatched_detections}, {len(unmatched_detections) if unmatched_detections is not None else 0}"
        )

        logger.debug(
            f"Detections after Tracker: {detections}, {len(detections) if detections is not None else 0}"
        )

        # detections = self.smoother.update_with_detections(detections)
        # logger.debug(f"Detections after smoother: {detections}, {len(detections)}")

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
        # frame = self.trajectory_annotator.annotate(
        #     scene=frame,
        #     detections=self.current_detections,
        #     frame_count=self.current_frame,
        # )

        # Draw circles using supervision's CircleAnnotator
        frame = self.circle_annotator.annotate(
            scene=frame, detections=self.current_detections
        )

        labels = []
        for i in range(len(self.current_detections)):
            tracker_id = (
                self.current_detections.tracker_id[i]
                if self.current_detections.tracker_id is not None
                else i
            )
            class_name = self.current_detections.class_id[i]
            labels.append(f"#{tracker_id} {class_name}")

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
