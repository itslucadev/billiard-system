import cv2
import numpy as np

from main import TableDetector

current = cv2.imread('assets/table-8-ball-racked.png')

table_detector = TableDetector("assets/table.png")
table_detector.detect_table()

warped_current = cv2.warpPerspective(current, table_detector.warp_matrix, table_detector.warped_dimensions)

diff = cv2.absdiff(warped_current, table_detector.warped_reference)

# Wende die Maske an
diff = cv2.bitwise_and(diff, diff, mask=table_detector.warped_table_mask)

# In Graustufen umwandeln
gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)

kernel = np.ones((9, 9), np.uint8)
cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

cv2.imshow('Difference', diff)
cv2.imshow('Cleaned', cleaned)
cv2.waitKey(0)
cv2.destroyAllWindows()
