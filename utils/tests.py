"""
Key controls:
- P: Preview (original image)
- C: Canny edge detection
- H: Hough line detection
- F: Feature detection (corners)
- T: Table cloth detection
- O: Table contour visualization
- B: Table segmentation with ball detection
- Q/ESC: Quit
"""

import os

os.chdir(os.path.dirname("../"))

import cv2 as cv
import numpy as np

from utils import find_dominant_color


def load_images(filepath):
    """
    Load images in different formats from file and prepare them for processing

    Args:
        filepath (str): Path to the image file

    Returns:
        tuple: (grayscale_image, color_image, hsv_image)
    """
    src = cv.imread(cv.samples.findFile(filepath), cv.IMREAD_GRAYSCALE)
    src_color = cv.imread(cv.samples.findFile(filepath), cv.IMREAD_COLOR)
    hsv = cv.cvtColor(src_color, cv.COLOR_BGR2HSV)
    return src, src_color, hsv


def preprocess_image(gray_image):
    """
    Apply preprocessing steps to improve image quality for analysis

    Args:
        gray_image (numpy.ndarray): Grayscale input image

    Returns:
        tuple: (blurred_image, edges_image)
    """
    # Apply Gaussian blur to reduce noise
    blurred = cv.GaussianBlur(gray_image, (11, 11), 0)
    blurred = cv.medianBlur(blurred, 5)

    # Detect edges with Canny
    edges = cv.Canny(gray_image, 50, 200)

    return blurred, edges


def detect_cloth_mask(hsv_image):
    """
    Detect the pool table cloth using color segmentation

    Args:
        hsv_image (numpy.ndarray): HSV color space image

    Returns:
        tuple: (cloth_mask, dominant_hue)
    """
    # Use KMeans clustering to find dominant colors
    dominant_hue = find_dominant_color(hsv_image)

    # Define HSV range for cloth color
    lower = np.array([max(dominant_hue - 5, 0), 50, 50], dtype=np.uint8)
    upper = np.array(
        [min(dominant_hue + 5, 179), 255, 255], dtype=np.uint8
    )  # 179 OpenCV max value for hue

    # Create and clean mask
    mask = cv.inRange(hsv_image, lower, upper)

    # TODO: Add morphological operations to clean up the mask
    # kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    # mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    # mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)

    return mask, dominant_hue


# Filter mode constants
PREVIEW = 0
CANNY = 1
HOUGH = 2
CLOTH = 4
CONTOURS = 5
TABLE_MASK = 6

# Configuration
filename = "assets/table-with-some-balls.png"
window_name = "Pool Table"


def add_keybind_text(image):
    """Add keybinding information to the top left of the image"""
    text_lines = [
        "Controls:",
        "P - Preview",
        "C - Canny",
        "H - Hough",
        "T - Table cloth",
        "O - Contours",
        "M - Table mask",
        "Q/ESC - Quit",
    ]

    font_scale = 0.7
    thickness = 2
    padding = 10
    line_height = 30

    # Calculate background rectangle size
    max_width = 0
    for line in text_lines:
        (text_width, text_height), _ = cv.getTextSize(
            line, cv.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        max_width = max(max_width, text_width)

    bg_width = max_width + (padding * 2)
    bg_height = len(text_lines) * line_height + padding

    # Draw white background rectangle
    cv.rectangle(image, (0, 0), (bg_width, bg_height), (255, 255, 255), -1)

    # Add black text
    y_start = padding + 20
    for i, line in enumerate(text_lines):
        y_pos = y_start + (i * line_height)
        cv.putText(
            image,
            line,
            (padding, y_pos),
            cv.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
        )


def main():
    """Main function that runs the application"""
    # Initialize variables
    alive = True
    image_filter = PREVIEW

    # Create window
    cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    gray_img, color_img, hsv_img = load_images(filename)

    blurred, edges = preprocess_image(gray_img)

    while alive:
        if image_filter == PREVIEW:
            result = color_img.copy()

        elif image_filter == CANNY:
            result = edges.copy()

        elif image_filter == HOUGH:
            temp = color_img.copy()

            lines = cv.HoughLinesP(edges, 1, np.pi / 180, 50, None, 50, 10)
            if lines is not None:
                for i in range(0, len(lines)):
                    l = lines[i][0]
                    cv.line(
                        temp, (l[0], l[1]), (l[2], l[3]), (0, 0, 255), 3, cv.LINE_AA
                    )

            result = temp.copy()

        elif image_filter == CLOTH:
            result = color_img.copy()

            cloth_mask, _ = detect_cloth_mask(hsv_img)

            masked = cv.bitwise_and(result, result, mask=cloth_mask)
            result = masked.copy()

        elif image_filter == CONTOURS:
            result = color_img.copy()
            cloth_mask, _ = detect_cloth_mask(hsv_img)

            contours, _ = cv.findContours(
                cloth_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            cv.drawContours(result, contours, -1, (0, 255, 0), 2)

        elif image_filter == TABLE_MASK:
            result = np.zeros_like(color_img)  # Start with all black
            cloth_mask, _ = detect_cloth_mask(hsv_img)

            # Find contours of the cloth mask
            contours, _ = cv.findContours(
                cloth_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )

            if contours:
                # Get the largest contour (should be the table playing surface)
                largest_contour = max(contours, key=cv.contourArea)

                # Create a mask for the table frame (everything inside table boundary but outside cloth)
                table_boundary_mask = np.zeros(gray_img.shape, dtype=np.uint8)
                cv.fillPoly(table_boundary_mask, [largest_contour], 255)

                # Find holes: areas inside table boundary but NOT in cloth mask
                holes_mask = cv.bitwise_and(
                    table_boundary_mask, cv.bitwise_not(cloth_mask)
                )

                # Set holes to white
                result[holes_mask == 255] = [255, 255, 255]

        # Add keybinding text to all views
        add_keybind_text(result)

        # cv.imshow(window_name, result)

        key = cv.waitKey(0)
        if key in [ord("q"), ord("Q"), 27]:  # 27 = ESC
            alive = False
        elif key in [ord("p"), ord("P")]:
            image_filter = PREVIEW
        elif key in [ord("c"), ord("C")]:
            image_filter = CANNY
        elif key in [ord("h"), ord("H")]:
            image_filter = HOUGH
        elif key in [ord("t"), ord("T")]:
            image_filter = CLOTH
        elif key in [ord("o"), ord("O")]:
            image_filter = CONTOURS
        elif key in [ord("m"), ord("M")]:
            image_filter = TABLE_MASK

    cv.destroyWindow(window_name)


if __name__ == "__main__":
    main()
