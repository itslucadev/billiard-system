import cv2
import os
from datetime import datetime
from imutils.video import FileVideoStream

def extract_images_from_video(video_path):
    if not os.path.exists('camera-calibration/table_images'):
        os.makedirs('camera-calibration/table_images')

    fvs = FileVideoStream(video_path).start()

    saved_count = 0

    print("Press SPACE to save frame, 'q' to quit")

    while fvs.more():
        frame = fvs.read()

        if frame is None:
            break

        cv2.imshow('Video - Press SPACE to save frame', frame)

        key = cv2.waitKey(30) & 0xFF

        if key == ord(' '):  # Spacebar
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"camera-calibration/table_images/frame_{saved_count:03d}_{timestamp}.png"
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")
            saved_count += 1

        elif key == ord('q'):
            break

    fvs.stop()
    cv2.destroyAllWindows()
    print(f"Total frames saved: {saved_count}")

if __name__ == "__main__":
    video_path = "camera-calibration/checkerboard.mp4"

    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' not found")
    else:
        extract_images_from_video(video_path)
