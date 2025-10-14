import logging
import time
from datetime import datetime
from typing import List, Tuple

import coloredlogs
import cv2 as cv
import numpy as np
import supervision as sv
from hit_detection import HitDetection
from table_state import TableState
from tqdm import tqdm

from modules import Table
from utils import get_undistorted_remapped_frame

SAVE_VIDEO = False

logger = logging.getLogger("MAIN")
logging.basicConfig(level=logging.INFO)

coloredlogs.install(
    level="INFO",
    logger=logger,
    fmt="%(name)s %(levelname)s %(message)s",
)


def convert_to_supervision_detections(
    detected_balls: List[Tuple[int, int, int]],
) -> sv.Detections:
    """Convert ball detections from (cx, cy, radius) tuples to supervision Detections format."""
    if not detected_balls:
        return sv.Detections.empty()

    xyxy = []
    confidences = []
    radii = []

    for cx, cy, radius in detected_balls:
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = int(cx + radius)
        y2 = int(cy + radius)

        xyxy.append([x1, y1, x2, y2])
        confidences.append(1.0)
        radii.append(radius)

    detections = sv.Detections(
        xyxy=np.array(xyxy),
        confidence=np.array(confidences),
        data={"radius": np.array(radii)},
    )

    logger.debug(f"Converted to Supervision Detections: {detections}")

    return detections


def process_frame(frame: np.ndarray, index: int) -> np.ndarray:
    logger.debug(f"Processing frame {index} \n --------------------------")

    frame = get_undistorted_remapped_frame(frame)

    cropped_frame = table.crop_to_table(frame)

    detected_balls = table.detect_balls(cropped_frame)
    detections = convert_to_supervision_detections(detected_balls)

    table_state.update_detections(detections, index + 1, cropped_frame)

    hit_detector.update_position_history(table_state.get_current_detections())
    hits = hit_detector.detect_hits(
        table_state.get_current_detections(),
        table_state.get_detections_history(),
        index + 1,
        cropped_frame,
    )

    if hits:
        for hit in hits:
            logger.info(f"HIT DETECTED at frame {index + 1}: {hit}")

    annotated_frame = table_state.annotate(cropped_frame)

    text = f"DETECTED: {len(detections)} | AFTER UPDATE: {table_state.get_detection_count()}"
    cv.putText(
        annotated_frame,
        text,
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        4,
        cv.LINE_AA,
    )
    cv.putText(
        annotated_frame,
        text,
        (10, 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )

    return annotated_frame


if __name__ == "__main__":
    video_name = "success"
    video_path = f"assets/!exercises/0002/{video_name}.mp4"

    empty_frame = cv.imread("assets/table_gray.png")
    empty_frame = get_undistorted_remapped_frame(empty_frame)
    #########################################################
    table = Table()
    table.set_reference_frame(empty_frame)

    table_state = TableState()
    hit_detector = HitDetection(table)

    assert table.is_ready_for_detection()

    video_info = sv.VideoInfo.from_video_path(video_path=video_path)
    frame_generator = sv.get_video_frames_generator(source_path=video_path, start=60)

    if SAVE_VIDEO:
        timestamp = datetime.now().strftime("%d-%H-%M")
        output_path = f"video_results/{video_name}_{timestamp}.mp4"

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
                    break
    else:
        frame_count = 0
        paused = False
        prev_time = time.time()

        for frame in frame_generator:
            processed_frame = process_frame(frame, frame_count)
            frame_count += 1

            now = time.time()
            fps = 1.0 / max(1e-6, (now - prev_time))
            prev_time = now

            fps_text = f"FPS: {fps:.1f}"
            cv.putText(
                processed_frame,
                fps_text,
                (10, 60),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )

            cv.imshow("Video", processed_frame)

            while True:
                key = cv.waitKey(1) & 0xFF

                if key == ord("q"):
                    cv.destroyAllWindows()
                    exit()
                elif key == ord(" "):  # Spacebar
                    paused = not paused
                    if paused:
                        logger.debug("VIDEO PAUSED - Press SPACE to continue")
                    else:
                        logger.debug("VIDEO RESUMED")
                        break
                elif not paused:
                    break

        cv.destroyAllWindows()
