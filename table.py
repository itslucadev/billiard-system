import cv2 as cv
import numpy as np

from utils import find_dominant_hsv


import logging

logger = logging.getLogger(__name__)

class Table:
    def __init__(self):
        self.reference_frame = None
        self.mask = None
        self.table_contour = None
        self.table_hull = None
        self.warped_frame = None
        self.table_points = None

    def set_reference_frame(self, frame):
        self.update_frame(frame)

        assert self.mask is not None

        # Detect Table
        mask = cv.erode(self.mask, np.ones((5, 5), np.uint8), iterations=1)
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (101, 101))
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)

        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        logger.debug(f"Contours: {len(contours)}")

        self.table_contour = max(contours, key=cv.contourArea) if contours else None

        if self.table_contour is not None:
            peri = cv.arcLength(self.table_contour, True)
            approx = cv.approxPolyDP(self.table_contour, 0.0055 * peri, True)
            self.table_hull = cv.convexHull(approx)

        # cv.drawContours(frame, [self.table_contour], -1, (0, 255, 0), 3)

        # cv.imshow("contours", frame)

        self.calculate_warp_matrix()

        assert self.is_ready()

        # Crop reference frame
        self.warped_frame = self.crop_to_table(self.reference_frame)

        # cv.imshow("warped_table_mask", self.warped_frame)

    def is_ready(self):
        """Check if the table detector is ready to warp frames"""
        return self.table_points is not None

    def is_ready_for_detection(self):
        return self.is_ready() and self.warped_frame is not None

    def crop_to_table(self, frame):
        """Crop frame to table region using table_points"""
        assert self.is_ready(), "Table points not set"

        x_coords = [pt[0] for pt in self.table_points]
        y_coords = [pt[1] for pt in self.table_points]

        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))

        return frame[y_min:y_max, x_min:x_max]

    def get_table_bounds(self):
        """Get table bounds as (width, height) after cropping"""
        if not self.is_ready():
            return None

        x_coords = [pt[0] for pt in self.table_points]
        y_coords = [pt[1] for pt in self.table_points]

        x_min, x_max = int(min(x_coords)), int(max(x_coords))
        y_min, y_max = int(min(y_coords)), int(max(y_coords))

        width = x_max - x_min
        height = y_max - y_min

        return (width, height)

    def update_frame(self, frame):
        self.reference_frame = frame
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        h, s, v = find_dominant_hsv(hsv)
        h, s, v = int(h), int(s), int(v)

        if s < 40:  
            # Gray cloth → ignore hue, rely on saturation + brightness
            lower_threshold = np.array([0, 0, max(v - 40, 0)])
            upper_threshold = np.array([179, 60, min(v + 40, 255)])
        else:  
            # Colored cloth → use all three channels
            lower_threshold = np.array([
                max(h - 15, 0),
                max(s - 60, 0),
                max(v - 60, 0)
            ])
            upper_threshold = np.array([
                min(h + 15, 179),
                min(s + 60, 255),
                min(v + 60, 255)
            ])

        self.mask = cv.inRange(hsv, lower_threshold, upper_threshold)

        # cv.imshow("mask", self.mask)

    def calculate_warp_matrix(self):
        if not self.table_hull.any():
            return

        hull_points = self.table_hull.squeeze()

        # Get the 4 shortest edges
        edge_lengths = [
            (
                i,
                np.linalg.norm(
                    np.array(hull_points[(i + 1) % len(hull_points)])
                    - np.array(hull_points[i])
                ),
            )
            for i in range(len(hull_points))
        ]
        edge_lengths.sort(key=lambda x: float(x[1]))
        corner_indices = [index for index, _ in edge_lengths[:4]]

        # Get the midpoints
        corner_midpoints = []
        for idx in corner_indices:
            pt1 = np.array(hull_points[idx])
            pt2 = np.array(hull_points[(idx + 1) % len(hull_points)])
            midpoint = (pt1 + pt2) / 2
            corner_midpoints.append(midpoint)

        # Sort the points in clockwise order
        corner_midpoints = np.array(corner_midpoints)
        centroid = np.mean(corner_midpoints, axis=0)

        def angle_from_centroid(point):
            return np.arctan2(point[1] - centroid[1], point[0] - centroid[0])

        corner_midpoints = sorted(corner_midpoints, key=angle_from_centroid)

        if len(corner_midpoints) == 4:
            pts = np.array(corner_midpoints, dtype="float32")

            # Order points
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1)

            ordered = np.zeros((4, 2), dtype="float32")
            ordered[0] = pts[np.argmin(s)]  # top-left
            ordered[2] = pts[np.argmax(s)]  # bottom-right
            ordered[1] = pts[np.argmin(diff)]  # top-right
            ordered[3] = pts[np.argmax(diff)]  # bottom-left
            self.table_points = ordered

    def detect_balls(self, current_warped_frame) -> list[tuple[float, float, float, str]]:
        assert self.is_ready_for_detection()

        # cv.imshow("current_warped_frame", current_warped_frame)
        # cv.imshow("warped_frame", self.warped_frame)

        DOWNSAMPLE = False

        min_dist = 25 if DOWNSAMPLE else 50
        min_radius = 15 if DOWNSAMPLE else 35
        max_radius = 30 if DOWNSAMPLE else 45

        if DOWNSAMPLE:
            warped = cv.pyrDown(self.warped_frame)
            current = cv.pyrDown(current_warped_frame)
            scale_factor = 2
        else:
            warped = self.warped_frame
            current = current_warped_frame
            scale_factor = 1

        copy_frame = current.copy()

        diff = cv.absdiff(warped, current)

        # cv.imshow("diff", diff)
        gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)

        # cv.imshow("gray", gray)
        _, thresh = cv.threshold(gray, 35, 255, cv.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)
        # thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=2)
        # thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
        # thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)

        # cv.imshow("thresh", thresh)

        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)

        circles = []

        # Reference Hue values for ball colors
        ball_colors = {
            "yellow": 30,
            "blue": 110,
            "red": 0,
            "purple": 150,
            "orange": 20,
            "green": 60,
            "brown": 20  # Value-based
        }

        def classify_ball_color(frame, cx, cy, r):
            x1, y1 = int(cx - r), int(cy - r)
            x2, y2 = int(cx + r), int(cy + r)
            roi = frame[y1:y2, x1:x2].copy()
            if roi.size == 0:
                return "unknown"

            mask = np.zeros(roi.shape[:2], dtype=np.uint8)
            cv.circle(mask, (roi.shape[1]//2, roi.shape[0]//2), int(min(roi.shape[:2])//2), 255, -1)
            ball_only = cv.bitwise_and(roi, roi, mask=mask)
            hsv = cv.cvtColor(ball_only, cv.COLOR_BGR2HSV)

            hue_values = hsv[:, :, 0][mask == 255]
            sat_values = hsv[:, :, 1][mask == 255]
            val_values = hsv[:, :, 2][mask == 255]

            mean_hue = np.mean(hue_values)
            mean_sat = np.mean(sat_values)
            mean_val = np.mean(val_values)

            if mean_sat < 40 and mean_val > 200:
                return "white"
            elif mean_val < 50:
                return "black"
            else:
                distances = {c: abs(mean_hue - h) for c, h in ball_colors.items()}
                return min(distances, key=distances.get)

        for contour in contours:
            area = cv.contourArea(contour)
            min_area = 750 if DOWNSAMPLE else 3000
            if area < min_area:
                continue

            x, y, w, h = cv.boundingRect(contour)
            height, width = current.shape[:2]
            if x <= 0 or y <= 0 or (x + w) >= width or (y + h) >= height:
                continue

            # --- minEnclosingCircle ---
            (cx, cy), radius = cv.minEnclosingCircle(contour)
            circle_area = np.pi * radius**2
            if abs(area - circle_area) / circle_area < 0.3 and radius >= min_radius and radius <= max_radius:
                label = classify_ball_color(current, cx, cy, radius)
                circles.append((cx * scale_factor, cy * scale_factor, radius * scale_factor, label))
                cv.circle(copy_frame, (int(cx), int(cy)), int(radius), (255, 0, 0), 2)
                cv.putText(copy_frame, label + ", Circle, Area: " + str(area), (int(cx), int(cy)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                continue

            # --- Ellipse Fit ---
            if len(contour) >= 5:
                try:
                    ellipse = cv.fitEllipse(contour)
                    (ex, ey), (major_axis, minor_axis), angle = ellipse
                    ellipse_area = np.pi * (major_axis / 2) * (minor_axis / 2)
                    ellipse_threshold = 500 if DOWNSAMPLE else 1000
                    if abs(area - ellipse_area) < ellipse_threshold:
                        aspect_ratio = max(major_axis, minor_axis) / min(major_axis, minor_axis)
                        if aspect_ratio <= 2.0:
                            equiv_radius = np.sqrt(area / np.pi)
                            label = classify_ball_color(current, ex, ey, equiv_radius)
                            circles.append((ex * scale_factor, ey * scale_factor, equiv_radius * scale_factor, label))
                            cv.circle(copy_frame, (int(ex * scale_factor), int(ey * scale_factor)), int(equiv_radius * scale_factor), (0, 255, 0), 2)
                            cv.putText(copy_frame, label + ", Ellipse, Area: " + str(area), (int(ex * scale_factor), int(ey * scale_factor)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                            continue
                except cv.error:
                    pass

            # --- Hough Circles fallback ---
            roi_gray = gray[y:y+h, x:x+w]
            if roi_gray.size == 0:
                continue

            balls_blur = cv.GaussianBlur(roi_gray, (9, 9), 1.5)

            roi_circles = cv.HoughCircles(
                balls_blur,
                cv.HOUGH_GRADIENT,
                dp=2,
                minDist=min_dist,
                param1=30,
                param2=40,
                minRadius=min_radius,
                maxRadius=max_radius,
            )

            if roi_circles is not None:
                roi_circles = np.round(roi_circles[0, :]).astype("int")
                for hx, hy, hr in roi_circles:
                    global_x, global_y = (hx + x) * scale_factor, (hy + y) * scale_factor
                    label = classify_ball_color(current, hx + x, hy + y, hr)
                    circles.append((global_x, global_y, hr * scale_factor, label))
                    area = np.pi * hr**2
                    cv.circle(copy_frame, (int(global_x), int(global_y)), int(hr * scale_factor), (0, 0, 255), 2)
                    cv.putText(copy_frame, label + ", Hough, Area: " + str(area), (int(global_x), int(global_y)), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # cv.imshow("copy_frame", copy_frame)

        return circles if circles else []
