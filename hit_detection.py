import json
import logging
import math
import os
from pprint import pformat
from typing import Dict, List, Tuple

import cv2 as cv
import numpy as np
import supervision as sv

logger = logging.getLogger(__name__)


class HitDetection:
    def __init__(self, table=None, DEBUG=False):
        self.table = table
        self.DEBUG = DEBUG

        # Position + Velocity
        self.ball_positions_history: Dict[int, List[Tuple[float, float]]] = {}
        self.max_history_len = 10

        # Parameters
        self.velocity_threshold = 0.3  # px/frame
        self.distance_tolerance = 1.0
        self.cushion_margin = 10.0

        # State Flags
        self._pair_touching = set()  # {(id1,id2)}
        self._cushion_state: Dict[int, Dict[str, bool]] = {}

        logger.info("Hit detection system initialized")
        logger.info(f"Parameters: {pformat(self.__dict__)}")

    def _serialize_detections(self, detections: sv.Detections):
        if detections is None or len(detections) == 0:
            return []
        result = []
        ids = (
            detections.tracker_id
            if detections.tracker_id is not None
            else [None] * len(detections)
        )
        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i]
            cx, cy = self.get_ball_center(i, detections)
            r = self.get_ball_radius(i, detections)
            result.append(
                {
                    "tracker_id": None
                    if ids is None
                    else (int(ids[i]) if ids[i] is not None else None),
                    "xyxy": [float(x1), float(y1), float(x2), float(y2)],
                    "center": [float(cx), float(cy)],
                    "radius": float(r),
                }
            )
        return result

    # -----------------------------
    # History + velocity
    # -----------------------------
    def update_position_history(self, detections: sv.Detections):
        if detections is None or len(detections) == 0:
            return
        if detections.tracker_id is None:
            return

        for i in range(len(detections)):
            tid = int(detections.tracker_id[i])
            cx, cy = self.get_ball_center(i, detections)

            if tid not in self.ball_positions_history:
                self.ball_positions_history[tid] = []
            self.ball_positions_history[tid].append((cx, cy))

            if len(self.ball_positions_history[tid]) > self.max_history_len:
                self.ball_positions_history[tid].pop(0)

    def get_ball_velocity(self, tid: int) -> Tuple[float, float]:
        pts = self.ball_positions_history.get(tid)
        if not pts or len(pts) < 2:
            return (0.0, 0.0)
        # Mittelgeschwindigkeit über letzte N
        N = min(5, len(pts))
        x0, y0 = pts[-N]
        x1, y1 = pts[-1]
        return ((x1 - x0) / (N - 1), (y1 - y0) / (N - 1))

    # -----------------------------
    # Geometry helpers
    # -----------------------------
    def get_ball_center(
        self, idx: int, detections: sv.Detections
    ) -> Tuple[float, float]:
        x1, y1, x2, y2 = detections.xyxy[idx]
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def get_ball_radius(self, idx: int, detections: sv.Detections) -> float:
        if hasattr(detections, "data") and "radius" in detections.data:
            return float(detections.data["radius"][idx])
        x1, y1, x2, y2 = detections.xyxy[idx]
        return min(x2 - x1, y2 - y1) / 2.0

    # -----------------------------
    # Main API
    # -----------------------------
    def detect_hits(
        self,
        current_detections: sv.Detections,
        detections_history: List[sv.Detections],
        frame_num: int,
        frame: np.ndarray,
    ) -> List[Dict]:
        hits: List[Dict] = []
        if current_detections is None or len(current_detections) == 0:
            return hits

        hits.extend(self._detect_ball_to_ball(current_detections, frame_num))
        hits.extend(self._detect_ball_to_cushion(current_detections, frame_num))

        if self.DEBUG:
            self._draw_debug_overlay(frame, current_detections)

        if hits:
            logger.info(f"Hits detected: {hits}")
            self.simulate_hit(current_detections, detections_history, frame_num, hits)

        return hits

    # -----------------------------
    # Collision checks
    # -----------------------------
    def _detect_ball_to_ball(
        self, detections: sv.Detections, frame_num: int
    ) -> List[Dict]:
        hits = []
        ids = detections.tracker_id
        if ids is None or len(detections) < 2:
            return hits

        centers = [self.get_ball_center(i, detections) for i in range(len(detections))]
        radii = [self.get_ball_radius(i, detections) for i in range(len(detections))]

        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                id1, id2 = int(ids[i]), int(ids[j])
                key = (id1, id2) if id1 < id2 else (id2, id1)

                p1, p2 = centers[i], centers[j]
                r1, r2 = radii[i], radii[j]

                dx, dy = p1[0] - p2[0], p1[1] - p2[1]
                dist = math.hypot(dx, dy)
                contact_thresh = r1 + r2 + self.distance_tolerance

                v1 = self.get_ball_velocity(id1)
                v2 = self.get_ball_velocity(id2)
                rvx, rvy = v1[0] - v2[0], v1[1] - v2[1]
                rel_speed = math.hypot(rvx, rvy)

                touching_now = dist <= contact_thresh

                if touching_now:
                    hits.append(
                        {
                            "type": "ball_to_ball",
                            "ball1_id": id1,
                            "ball2_id": id2,
                            "position": ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2),
                            "distance": dist,
                            "rel_speed": rel_speed,
                            "frame": frame_num,
                        }
                    )

                # update state
                if touching_now:
                    self._pair_touching.add(key)
                else:
                    self._pair_touching.discard(key)

        return hits

    def _detect_ball_to_cushion(
        self, detections: sv.Detections, frame_num: int
    ) -> List[Dict]:
        hits = []
        if self.table is None:
            return hits

        bounds = self.table.get_table_bounds()
        if bounds is None:
            return hits

        # bounds should be (x_min, y_min, x_max, y_max)
        if len(bounds) == 2:
            # fallback: (width,height)
            x_min, y_min = 0, 0
            x_max, y_max = bounds
        else:
            x_min, y_min, x_max, y_max = bounds

        for i in range(len(detections)):
            if detections.tracker_id is None:
                continue
            tid = int(detections.tracker_id[i])
            pos = self.get_ball_center(i, detections)
            r = self.get_ball_radius(i, detections)

            d_left = (pos[0] - r) - x_min
            d_right = x_max - (pos[0] + r)
            d_top = (pos[1] - r) - y_min
            d_bottom = y_max - (pos[1] + r)

            # init state if missing
            if tid not in self._cushion_state:
                self._cushion_state[tid] = {
                    "left": False,
                    "right": False,
                    "top": False,
                    "bottom": False,
                }
            st = self._cushion_state[tid]

            checks = {
                "left": d_left <= self.cushion_margin,
                "right": d_right <= self.cushion_margin,
                "top": d_top <= self.cushion_margin,
                "bottom": d_bottom <= self.cushion_margin,
            }

            for side, near_now in checks.items():
                near_before = st[side]
                if near_now and not near_before:
                    hits.append(
                        {
                            "type": "ball_to_cushion",
                            "ball_id": tid,
                            "cushion": side,
                            "position": pos,
                            "frame": frame_num,
                        }
                    )
                st[side] = near_now

        return hits

    # -----------------------------
    # Simulation
    # -----------------------------
    def simulate_hit(
        self,
        current_detections: sv.Detections,
        detections_history: List[sv.Detections],
        frame_num: int,
        hits: List[Dict],
    ):
        if self.table is None:
            return

        bounds = self.table.get_table_bounds()
        if bounds is None:
            return
        if len(bounds) == 2:
            w, h = bounds
            x_min, y_min, x_max, y_max = 0, 0, w, h
        else:
            x_min, y_min, x_max, y_max = bounds
        width, height = int(x_max - x_min), int(y_max - y_min)

        sim_frame = np.zeros((height, width, 3), dtype=np.uint8)

        # draw history
        for detections in detections_history[-self.max_history_len :]:
            if detections is None or len(detections) == 0:
                continue
            for i in range(len(detections)):
                pos = self.get_ball_center(i, detections)
                r = self.get_ball_radius(i, detections)
                cv.circle(
                    sim_frame, (int(pos[0]), int(pos[1])), int(r), (200, 200, 200), 1
                )

        # draw current in green
        for i in range(len(current_detections)):
            pos = self.get_ball_center(i, current_detections)
            r = self.get_ball_radius(i, current_detections)
            cv.circle(sim_frame, (int(pos[0]), int(pos[1])), int(r), (0, 255, 0), 2)

        filename = f"hit_detections/frame_{frame_num:06d}.png"
        cv.imwrite(filename, sim_frame)

        # Write simulation data to file
        try:
            os.makedirs("hit_detections", exist_ok=True)
            history_serialized = [
                self._serialize_detections(d)
                for d in detections_history[-self.max_history_len :]
            ]
            current_serialized = self._serialize_detections(current_detections)
            hits_serialized = []
            for h in hits:
                if h.get("type") == "ball_to_ball":
                    hits_serialized.append(
                        {
                            "type": "ball_to_ball",
                            "balls": [int(h.get("ball1_id")), int(h.get("ball2_id"))],
                        }
                    )
                elif h.get("type") == "ball_to_cushion":
                    hits_serialized.append(
                        {
                            "type": "ball_to_cushion",
                            "balls": [int(h.get("ball_id"))],
                            "cushion": h.get("cushion"),
                        }
                    )
            payload = {
                "frame": int(frame_num),
                "current": current_serialized,
                "history": history_serialized,
                "bounds": [int(x_min), int(y_min), int(x_max), int(y_max)],
                "hits": hits_serialized,
            }
            with open(f"hit_detections/sim_{frame_num:06d}.json", "w") as f:
                json.dump(payload, f)
        except Exception as e:
            logger.warning(f"Failed to write simulation data: {e}")

    def _draw_debug_overlay(
        self,
        frame: np.ndarray,
        current_detections: sv.Detections,
    ):
        if frame is None:
            return
        if self.table is not None:
            bounds = self.table.get_table_bounds()
            if bounds is not None:
                if len(bounds) == 2:
                    w, h = bounds
                    x_min, y_min, x_max, y_max = 0, 0, w, h
                else:
                    x_min, y_min, x_max, y_max = bounds
                inset = int(self.cushion_margin)
                x0, y0 = int(x_min + inset), int(y_min + inset)
                x1, y1 = int(x_max - inset), int(y_max - inset)
                cv.rectangle(frame, (x0, y0), (x1, y1), (0, 0, 255), 2)
        if current_detections is None or len(current_detections) == 0:
            return
        base_r = 45.0
        tol_r = int(round(base_r + self.distance_tolerance))
        base_r_i = int(round(base_r))
        for i in range(len(current_detections)):
            cx, cy = self.get_ball_center(i, current_detections)
            center = (int(round(cx)), int(round(cy)))
            cv.circle(frame, center, base_r_i, (0, 255, 255), 1)
            cv.circle(frame, center, tol_r, (0, 165, 255), 3)
