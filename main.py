from typing import List, Tuple

import cv2 as cv
import numpy as np
import supervision as sv

from table import Table
from table_state import TableState

SAVE_VIDEO = True


def convert_to_supervision_detections(
    detected_balls: List[Tuple[int, int, int]],
) -> sv.Detections:
    """Convert ball detections from (cx, cy, radius) tuples to supervision Detections format."""
    if not detected_balls:
        return sv.Detections.empty()

    xyxy = []
    confidence = []
    class_id = []
    radii = []

    for cx, cy, radius in detected_balls:
        x1 = max(0, int(cx - radius))
        y1 = max(0, int(cy - radius))
        x2 = int(cx + radius)
        y2 = int(cy + radius)

        xyxy.append([x1, y1, x2, y2])
        confidence.append(1.0)
        class_id.append(0)
        radii.append(radius)

    return sv.Detections(
        xyxy=np.array(xyxy),
        class_id=np.array(class_id),
        confidence=np.array(confidence),
        data={"radius": np.array(radii)},
    )


def process_frame(frame: np.ndarray, index: int) -> np.ndarray:
    frame = table.crop_to_table(frame)

    detected_balls = table.detect_balls(frame)
    detections = convert_to_supervision_detections(detected_balls)
    table_state.update_detections(detections, index + 1)
    frame = table_state.annotate(frame)

    return frame


if __name__ == "__main__":
    empty_frame = cv.imread("assets/table.png")
    table = Table()
    table.set_reference_frame(empty_frame)
    table_state = TableState()

    video_name = "6"
    video_path = f"assets/{video_name}.mp4"

    assert table.is_ready_for_detection()

    if SAVE_VIDEO:
        output_path = f"video_results/{video_name}_processed.mp4"
        sv.process_video(
            source_path=video_path, target_path=output_path, callback=process_frame
        )
        print(f"Video saved to {output_path}")
    else:
        video_info = sv.VideoInfo.from_video_path(video_path=video_path)
        frame_generator = sv.get_video_frames_generator(source_path=video_path)

        frame_count = 0

        for frame in frame_generator:
            processed_frame = process_frame(frame, frame_count)
            frame_count += 1

            cv.imshow("Video", processed_frame)

            if cv.waitKey(1) & 0xFF == ord("q"):
                break

        cv.destroyAllWindows()
