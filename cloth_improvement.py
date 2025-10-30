import cv2 as cv
import numpy as np

from utils import find_dominant_hsv

image_path = "assets/table_gray.png"
empty_frame = cv.imread(image_path)

if empty_frame is None:
    raise FileNotFoundError(f"Could not load image from {image_path}")
print(f"Loaded image: {empty_frame.shape}")

hsv = cv.cvtColor(empty_frame, cv.COLOR_BGR2HSV)
h, s, v = map(int, find_dominant_hsv(hsv))

lower = np.array([max(h - 40, 0), max(s - 20, 0), max(v - 50, 0)])
upper = np.array([min(h + 40, 179), min(s + 20, 255), min(v + 50, 255)])

mask = cv.inRange(hsv, lower, upper)

contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
table_contour = max(contours, key=cv.contourArea)

black_frame = np.zeros_like(empty_frame)
cv.drawContours(black_frame, [table_contour], -1, (255, 255, 255), cv.FILLED)

cv.imshow("black_frame", black_frame)

kernel = cv.getStructuringElement(cv.MORPH_RECT, (25, 25))
ellipse_kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (25, 25))
table_mask = cv.morphologyEx(black_frame, cv.MORPH_CLOSE, kernel, iterations=3)
table_mask = cv.morphologyEx(table_mask, cv.MORPH_CLOSE, ellipse_kernel, iterations=1)
table_mask = cv.morphologyEx(table_mask, cv.MORPH_OPEN, ellipse_kernel, iterations=1)


cv.imshow("table_mask", table_mask)

contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
if not contours:
    print("No contours found for table.")
    exit(1)

table_contour = max(contours, key=cv.contourArea)

cv.drawContours(empty_frame, [table_contour], -1, (0, 255, 0), 2)

# cv.imshow("table_contour", table_gray)

cv.waitKey(0)
cv.destroyAllWindows()
