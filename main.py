import logging

import cv2 as cv
import numpy as np
import supervision as sv
from tqdm import tqdm
from ultralytics import YOLO

from hit_detection import HitDetection
from table import Table
from table_state import TableState
from utils import convert_to_supervision_detections, get_undistorted_remapped_frame

SAVE_VIDEO = False

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG)

model = YOLO("yolo_detection/detection-v4/weights/best.mlpackage", task="detect")


def process_frame(frame: np.ndarray, index: int) -> np.ndarray:
    YOLO = True
    logger.debug(f"Processing frame {index}")

    frame = get_undistorted_remapped_frame(frame)

    cropped_frame = table.crop_to_table(frame)

    if YOLO:
        results = model(cropped_frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        logger.debug(f"Detections: {len(detections)}, {detections}")
    else:
        detected_balls = table.detect_balls(cropped_frame)
        logger.debug(f"Detected balls: {len(detected_balls)}, {detected_balls}")
        detections = convert_to_supervision_detections(detected_balls)

    logger.debug(f"Detections: {len(detections)}, {detections}")
    table_state.update_detections(detections, index + 1, cropped_frame)
    logger.debug(f"Table state detections: {len(table_state.get_current_detections())}")

    hit_detector.update_position_history(detections)
    hits = hit_detector.detect_hits(
        table_state.get_current_detections(),
        table_state.get_detections_history(),
        index + 1,
    )

    if hits:
        for hit in hits:
            logger.info(f"HIT DETECTED at frame {index + 1}: {hit}")

    annotated_frame = table_state.annotate(cropped_frame)

    return annotated_frame


if __name__ == "__main__":
    video_name = "exercise_0002_success"
    video_path = f"assets/!exercises/0002/{video_name}.mp4"

    empty_frame = cv.imread("assets/table.png")
    empty_frame = get_undistorted_remapped_frame(empty_frame)
    table = Table()
    table.set_reference_frame(empty_frame)

    table_state = TableState()
    hit_detector = HitDetection(table)

    logger.debug("Hit detection system initialized")
    logger.debug(
        f"Ball-to-ball collision threshold: {hit_detector.hit_threshold_distance} pixels"
    )
    logger.debug(f"Velocity threshold: {hit_detector.velocity_threshold} pixels/frame")

    assert table.is_ready_for_detection()

    video_info = sv.VideoInfo.from_video_path(video_path=video_path)
    frame_generator = sv.get_video_frames_generator(source_path=video_path)

    if SAVE_VIDEO:
        output_path = f"video_results/{video_name}_processed.mp4"

        # Use H.264 codec instead of default mp4v for better compatibility
        with sv.VideoSink(
            target_path=output_path, video_info=video_info, codec="avc1"
        ) as sink:
            for index, frame in enumerate(
                tqdm(frame_generator, desc="Processing video")
            ):
                try:
                    processed_frame = process_frame(frame, index)
                    if processed_frame.shape[:2] != (
                        video_info.height,
                        video_info.width,
                    ):
                        processed_frame = cv.resize(
                            processed_frame, (video_info.width, video_info.height)
                        )
                    sink.write_frame(processed_frame)
                except Exception as e:
                    print(f"Error processing frame {index}: {e}")
                    sink.write_frame(frame)

        print(f"Video saved to {output_path}")
    else:
        frame_count = 0
        paused = False

        for frame in frame_generator:
            processed_frame = process_frame(frame, frame_count)
            frame_count += 1

            cv.imshow("Video", processed_frame)

            while True:
                key = cv.waitKey(1) & 0xFF

                if key == ord("q"):
                    cv.destroyAllWindows()
                    exit()
                elif key == ord(" "):  # Spacebar
                    paused = not paused
                    if paused:
                        logger.info("VIDEO PAUSED - Press SPACE to continue")

                        logger.debug(f"\n--- DETECTIONS (Frame {frame_count}) ---")
                        current_detections = table_state.get_current_detections()
                        if (
                            current_detections is not None
                            and len(current_detections) > 0
                        ):
                            for i in range(len(current_detections)):
                                x1, y1, x2, y2 = current_detections.xyxy[i]
                                confidence = current_detections.confidence[i]
                                tracker_id = (
                                    current_detections.tracker_id[i]
                                    if current_detections.tracker_id is not None
                                    else i
                                )
                                radius = (
                                    current_detections.data["radius"][i]
                                    if "radius" in current_detections.data
                                    else "N/A"
                                )
                                center_x = (x1 + x2) / 2
                                center_y = (y1 + y2) / 2
                                logger.debug(
                                    f"  Ball #{tracker_id}: center=({center_x:.1f}, {center_y:.1f}), radius={radius}, confidence={confidence:.2f}"
                                )
                        else:
                            logger.debug("  No balls detected")
                        logger.debug("--- END PROCESSED DETECTIONS ---\n")
                    else:
                        logger.info("VIDEO RESUMED")
                        break
                elif not paused:
                    break

        cv.destroyAllWindows()
