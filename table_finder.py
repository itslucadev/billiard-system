import cv2 as cv
import numpy as np
from modules.table import Table

def create_sample_table_image():
    """Create a sample table image for demonstration"""
    img = np.ones((480, 640, 3), dtype=np.uint8) * 120
    table_pts = np.array([[100, 80], [540, 80], [540, 400], [100, 400]], np.int32)
    cv.fillPoly(img, [table_pts], (180, 180, 180))
    cv.polylines(img, [table_pts], True, (60, 60, 60), 5)
    return img

def main():
    # Step 1: Load table_gray from assets
    image_path = "assets/table_gray.jpg"
    try:
        table_gray = cv.imread(image_path)
        if table_gray is None:
            raise FileNotFoundError(f"Could not load image from {image_path}")
        print(f"Loaded image: {table_gray.shape}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please add your table_gray.jpg image to the assets/ directory")
        # For demo purposes, create a sample image
        table_gray = create_sample_table_image()
        print("Using sample table image for demonstration")

    # Step 2: Initialize Table class from modules/table.py
    table = Table(table_gray)
    
    if not table.is_ready():
        print("Error: Table initialization failed")
        return
    
    print("Table initialized successfully")

    # Step 3: Get the contour of the table
    table_contour = table.table_contour
    if table_contour is None:
        print("Error: No table contour found")
        return
    
    print(f"Table contour found with {len(table_contour)} points")

    # Step 4: Make a black frame (original frame size) only drawing the table contour
    black_frame = np.zeros_like(table_gray)
    cv.drawContours(black_frame, [table_contour], -1, (255, 255, 255), 2)
    
    # Convert to grayscale for Hough transform
    gray_contour = cv.cvtColor(black_frame, cv.COLOR_BGR2GRAY)
    
    # Step 5: Apply Probabilistic Hough Line Transform to the image
    lines = cv.HoughLinesP(
        gray_contour,
        rho=1,              # Distance resolution in pixels
        theta=np.pi/180,    # Angle resolution in radians
        threshold=50,       # Minimum number of votes
        minLineLength=30,   # Minimum line length
        maxLineGap=10      # Maximum gap between line segments
    )
    
    # Create output image showing the detected lines
    output_frame = table_gray.copy()
    
    if lines is not None:
        print(f"Detected {len(lines)} lines")
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv.line(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    else:
        print("No lines detected")
    
    # Display results
    cv.imshow("Original", table_gray)
    cv.imshow("Table Contour", black_frame)
    cv.imshow("Detected Lines", output_frame)
    
    print("Press any key to exit...")
    cv.waitKey(0)
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()