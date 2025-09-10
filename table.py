from typing import List, Tuple

import cv2 as cv
import numpy as np

from utils import find_dominant_color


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

        # cv.imshow("warped_reference", self.warped_reference)
        # cv.imshow("warped_table_mask", self.warped_table_mask)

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

    def update_frame(self, frame):
        self.reference_frame = frame
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        dominant_hue = find_dominant_color(hsv)
        lower_threshold = np.array([max(dominant_hue - 10, 0), 100, 100])
        upper_threshold = np.array([min(dominant_hue + 10, 179), 255, 255])
        self.mask = cv.inRange(hsv, lower_threshold, upper_threshold)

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

    def detect_balls(self, current_warped_frame) -> List[Tuple[int, int, int]]:
        assert self.is_ready_for_detection()

        # Downsample both frames
        warped_small = cv.pyrDown(self.warped_frame)
        current_small = cv.pyrDown(current_warped_frame)

        # cv.imshow("warped_small", warped_small)
        # cv.imshow("current_small", current_small)

        diff = cv.absdiff(warped_small, current_small)
        # cv.imshow("diff", diff)
        gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)
        # cv.imshow("gray", gray)

        _, thresh = cv.threshold(gray, 35, 255, cv.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv.morphologyEx(thresh, cv.MORPH_OPEN, kernel)
        thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)
        thresh = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel)

        # cv.imshow("thresh", thresh)
        contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        circles = []

        for contour in contours:
            # cv.drawContours(current_small, [contour], -1, (0, 0, 255), 3)
            area = cv.contourArea(contour)

            # Exclude small artifacts (adjusted for downsampled image)
            if area < 750:  # 3000 / 4
                continue

            # Exclude contours that touch image edges
            x, y, w, h = cv.boundingRect(contour)
            # cv.rectangle(current_small, (x, y), (x + w, y + h), (255, 0, 0), 2)

            height, width = current_small.shape[:2]
            if x <= 0 or y <= 0 or (x + w) >= width or (y + h) >= height:
                continue

            # cv.drawContours(current_small, [contour], -1, (0, 0, 255), 3)

            (cx, cy), radius = cv.minEnclosingCircle(contour)
            circle_area = np.pi * radius**2

            if abs(area - circle_area) / circle_area < 0.3:
                # cv.circle(current_small, (int(x), int(y)), int(radius), (0, 0, 255), 3)
                # Scale back to original size
                circles.append((cx * 2, cy * 2, radius * 2))
                continue

            # Need at least 5 points for ellipse fitting
            if len(contour) >= 5:
                try:
                    ellipse = cv.fitEllipse(contour)
                    (ex, ey), (major_axis, minor_axis), angle = ellipse

                    ellipse_area = np.pi * (major_axis / 2) * (minor_axis / 2)

                    # Check if ellipse fits the contour reasonably well (adjusted threshold)
                    if abs(area - ellipse_area) < 250:  # 1000 / 4
                        aspect_ratio = max(major_axis, minor_axis) / min(
                            major_axis, minor_axis
                        )

                        # Allow some elongation for motion blur
                        if aspect_ratio <= 2.0:
                            # Use equivalent radius for consistent tracking
                            equiv_radius = np.sqrt(area / np.pi)
                            # Scale back to original size
                            circles.append((ex * 2, ey * 2, equiv_radius * 2))

                            # cv.ellipse(current_small, ellipse, (0, 255, 0), 2)
                            continue
                except cv.error:
                    pass

            roi = gray[y : y + h, x : x + w]
            # If ROI is empty, skip
            if not roi.size > 0:
                continue

            balls_blur = cv.GaussianBlur(roi, (9, 9), 1.5)
            roi_circles = cv.HoughCircles(
                balls_blur,
                cv.HOUGH_GRADIENT,
                dp=2,
                minDist=25,  # 50 / 2
                param1=30,
                param2=40,
                minRadius=15,  # 30 / 2
                maxRadius=28,  # 45 / 2
            )

            if roi_circles is not None:
                roi_circles = np.round(roi_circles[0, :]).astype("int")
                for cx, cy, r in roi_circles:
                    # Adjust coordinates back to full image and scale up
                    global_x, global_y = (cx + x) * 2, (cy + y) * 2
                    circles.append((global_x, global_y, r * 2))

                    # cv.circle(current_small, (cx + x, cy + y), r, (0, 255, 0), 2)

        return circles if circles else []
