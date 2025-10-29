import argparse
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import supervision as sv
from tqdm import tqdm

from strategies.ball_detection import YOLOBallDetectionStrategy

# Video path
VIDEO_PATH = Path("assets/!exercises/0002/success_2.mp4")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO Ball Detection Test")
    parser.add_argument(
        "--save", action="store_true", help="Save annotated video to output directory"
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="yolo_detection_output.mp4",
        help="Output filename for saved video (default: yolo_detection_output.mp4)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    # Initialize YOLO strategy
    yolo_detector = YOLOBallDetectionStrategy(min_confidence=0.3)

    # Initialize tracker
    tracker = sv.ByteTrack()

    # Initialize annotators
    circle_annotator = sv.CircleAnnotator()
    label_annotator = sv.LabelAnnotator()

    # Get video info
    video_info = sv.VideoInfo.from_video_path(video_path=VIDEO_PATH)
    frame_generator = sv.get_video_frames_generator(source_path=VIDEO_PATH)

    # Initialize video writer if saving
    video_writer = None
    if args.save:
        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        output_path = f"video_results/{args.output_name}"
        video_writer = cv.VideoWriter(
            output_path, fourcc, video_info.fps, (video_info.width, video_info.height)
        )
        print(f"Saving video to: {output_path}")

    # FPS tracking
    fps_counter = 0
    start_time = time.time()

    if args.save:
        print(f"Processing video: {VIDEO_PATH}")
        # Create progress bar for saving mode
        progress_bar = tqdm(total=video_info.total_frames, desc="Processing frames")
    else:
        print(f"Processing video: {VIDEO_PATH}")
        print("Press 'q' to quit, 'p' to pause")

    for frame in frame_generator:
        # Downsample frame for detection
        downsampled_frame = cv.pyrDown(frame)

        # Detect balls on downsampled frame
        balls = yolo_detector.detect(downsampled_frame, downsampled_frame)

        # Scale up ball coordinates to original frame size
        for ball in balls:
            ball.x *= 2
            ball.y *= 2
            ball.radius *= 2

        # Convert balls to supervision format
        if balls:
            detections = sv.Detections(
                xyxy=np.array([ball.xyxy for ball in balls]),
                confidence=np.array([ball.confidence or 0.0 for ball in balls]),
                class_id=np.array([ball.class_id or 0 for ball in balls]),
            )
        else:
            detections = sv.Detections.empty()

        # Update tracker
        detections = tracker.update_with_detections(detections)

        # Annotate frame
        annotated_frame = frame.copy()
        annotated_frame = circle_annotator.annotate(annotated_frame, detections)

        # Create labels with class names
        class_names = [
            "1-Ball",
            "2-Ball",
            "3-Ball",
            "4-Ball",
            "5-Ball",
            "6-Ball",
            "7-Ball",
            "8-Ball",
            "9-Ball",
            "10-Ball",
            "11-Ball",
            "12-Ball",
            "13-Ball",
            "14-Ball",
            "15-Ball",
            "Cueball",
        ]

        labels = []
        for i in range(len(detections)):
            class_id = detections.class_id[i] if detections.class_id is not None else 0
            tracker_id = (
                detections.tracker_id[i] if detections.tracker_id is not None else -1
            )

            if 0 <= class_id < len(class_names):
                ball_name = class_names[class_id]
            else:
                ball_name = f"Unknown_{class_id}"

            if tracker_id != -1:
                labels.append(f"ID:{tracker_id} {ball_name}")
            else:
                labels.append(ball_name)

        annotated_frame = label_annotator.annotate(
            annotated_frame, detections, labels=labels
        )

        # Calculate and display FPS
        fps_counter += 1
        if fps_counter % 30 == 0:  # Update FPS every 30 frames
            elapsed_time = time.time() - start_time
            fps = fps_counter / elapsed_time

        # Add FPS text to frame
        if fps_counter >= 30:
            cv.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (annotated_frame.shape[1] - 150, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

        # Save or display frame
        if args.save:
            # Write frame to video
            video_writer.write(annotated_frame)
            progress_bar.update(1)
        else:
            # Display frame
            cv.imshow("YOLO Ball Detection", annotated_frame)

            # Handle key presses
            key = cv.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                cv.waitKey(0)  # Pause until any key is pressed

    # Cleanup
    if args.save:
        video_writer.release()
        progress_bar.close()
        print(f"Video saved successfully! Processed {fps_counter} frames")
    else:
        cv.destroyAllWindows()
        print(f"Processed {fps_counter} frames")


if __name__ == "__main__":
    main()
