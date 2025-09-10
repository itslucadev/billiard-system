import cv2
import numpy as np
import glob
from calibration import load_coefficients

def show_undistorted_comparison(image_path, camera_matrix, dist_coeffs):
    """Show original and undistorted image side by side"""

    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load image: {image_path}")
        return

    h, w = img.shape[:2]

    # Get optimal camera matrix for undistortion
    newcameramtx, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))

    # Undistort the image
    undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, newcameramtx)

    # Crop the image based on ROI
    x, y, w_roi, h_roi = roi
    undistorted = undistorted[y:y+h_roi, x:x+w_roi]

    # Resize undistorted image to match original for comparison
    undistorted = cv2.resize(undistorted, (w, h))

    # Create side-by-side comparison
    comparison = np.hstack((img, undistorted))

    # Add labels
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(comparison, 'Original', (20, 30), font, 1, (0, 255, 0), 2)
    cv2.putText(comparison, 'Undistorted', (w + 20, 30), font, 1, (0, 255, 0), 2)

    # Show the comparison
    window_name = f"Original vs Undistorted - {image_path.split('/')[-1]}"
    cv2.imshow(window_name, comparison)

    print(f"Showing: {image_path}")
    print("Press any key to continue to next image, 'q' to quit")

    key = cv2.waitKey(0)
    cv2.destroyAllWindows()

    return key == ord('q')

if __name__ == "__main__":
    # Load camera calibration
    try:
        camera_matrix, dist_coeffs = load_coefficients("camera-calibration/camera_calibration.yml")
        print("Camera calibration loaded successfully")
    except Exception as e:
        print(f"Error loading calibration: {e}")
        exit(1)

    # Show all images in directory
    images = glob.glob("camera-calibration/images/*.png")
    if not images:
        print("No images found in camera-calibration/images/")
        exit(1)

    print(f"Found {len(images)} images")
    for image_path in sorted(images):
        should_quit = show_undistorted_comparison(image_path, camera_matrix, dist_coeffs)
        if should_quit:
            break
