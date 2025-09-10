import cv2
import numpy as np

img = cv2.imread("assets/table.png")

img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

img_blur = cv2.GaussianBlur(img_gray, (11, 11), sigmaX=0, sigmaY=0)

sobelx64f = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
abs_sobel_x64f = np.absolute(sobelx64f)
sobel_x_8u = np.uint8(abs_sobel_x64f)

sobely64f = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)
abs_sobel_y64f = np.absolute(sobely64f)
sobel_y_8u = np.uint8(abs_sobel_y64f)

magnitude = np.hypot(sobel_x_8u, sobel_y_8u)
theta = np.arctan2(sobel_y_8u, sobel_x_8u)


# cv2.imshow("sobelx", sobelx)
# cv2.imshow("sobely", sobely)
cv2.imshow("M", np.uint8(magnitude))
cv2.waitKey(0)
cv2.destroyAllWindows()
