import math
from collections import defaultdict
from typing import TypeVar

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import splev, splprep
from supervision.detection.core import Detections
from supervision.draw.color import Color

ImageType = TypeVar("ImageType", np.ndarray, Image.Image)


class TrajectoryAnnotator:
    def __init__(
        self,
        still_thresh: float = 3.0,
        still_frames: int = 60,
        base_color: Color = Color.RED,
        thickness: int = 5,
    ):
        """
        A trajectory annotator that draws curvature-colored traces while tracked objects are moving.

        Args:
            still_thresh (float): Max distance in px to count as "still".
            still_frames (int): Number of still frames before clearing trajectory.
            base_color (Color): Base color used for curvature-based coloring.
            thickness (int): Thickness of the drawn lines.
        """
        self.trajectories = defaultdict(list)  # tracker_id -> [(x, y)]
        self.last_moving_frame = defaultdict(int)
        self.still_thresh = still_thresh
        self.still_frames = still_frames
        self.base_color = base_color
        self.thickness = thickness

    def annotate(
        self,
        scene: ImageType,
        detections: Detections,
        frame_count: int,
    ) -> ImageType:
        """
        Annotates the image with trajectories of tracked objects.

        Args:
            scene (np.ndarray): The image to annotate.
            detections (Detections): Supervision Detections object with tracker_id.
            frame_count (int): Current frame number.

        Returns:
            Annotated image.
        """
        if not isinstance(scene, np.ndarray):
            raise ValueError(
                "Only np.ndarray (OpenCV images) are supported in this annotator."
            )

        if detections.tracker_id is None:
            raise ValueError(
                "Detections must include `tracker_id` for trajectory tracking."
            )

        self._update_trajectories(detections, frame_count)

        if not self._any_moving(frame_count):
            self._clear_trajectories()
            return scene

        return self._draw(scene)

    def _update_trajectories(self, detections: Detections, frame_count: int):
        for i, tracker_id in enumerate(detections.tracker_id):
            xyxy = detections.xyxy[i]
            cx = int((xyxy[0] + xyxy[2]) / 2)
            cy = int((xyxy[1] + xyxy[3]) / 2)

            traj = self.trajectories[tracker_id]

            if traj and self._dist(traj[-1], (cx, cy)) < self.still_thresh:
                pass
            else:
                self.last_moving_frame[tracker_id] = frame_count

            traj.append((cx, cy))

    def _draw(self, scene: np.ndarray) -> np.ndarray:
        for traj in self.trajectories.values():
            if len(traj) < 4:
                continue

            traj_np = np.array(traj, dtype=np.float32)

            diffs = np.linalg.norm(np.diff(traj_np, axis=0), axis=1)
            keep = np.insert(diffs > 1.0, 0, True)
            traj_np = traj_np[keep]

            if traj_np.shape[0] < 4:
                continue

            x = traj_np[:, 0]
            y = traj_np[:, 1]

            try:
                tck, _ = splprep([x, y], s=20.0)
                u_fine = np.linspace(0, 1, len(traj_np) * 8)
                x_smooth, y_smooth = splev(u_fine, tck)
                smoothed_traj = np.stack([x_smooth, y_smooth], axis=1)

            except Exception:
                continue

            color = (
                self.base_color.b,
                self.base_color.g,
                self.base_color.r,
            )

            for i in range(1, len(smoothed_traj)):
                p1 = tuple(smoothed_traj[i - 1].astype(int))
                p2 = tuple(smoothed_traj[i].astype(int))
                cv2.line(scene, p1, p2, color, self.thickness)

        return scene

    def _dist(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _any_moving(self, frame_count: int) -> bool:
        return any(
            (frame_count - self.last_moving_frame[tid]) <= self.still_frames
            for tid in self.trajectories
        )

    def _clear_trajectories(self):
        self.trajectories.clear()
        self.last_moving_frame.clear()
