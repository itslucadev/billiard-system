import logging
import time

import cv2 as cv

from .base import FrameProcessingStrategy
from .threaded_io import PrefetchingReader

logger = logging.getLogger("video-display")


class DisplayStrategy(FrameProcessingStrategy):
    def run(self, system, frame_generator):
        frame_count = 0
        paused = False
        prev_time = time.time()

        # imshow must stay on the main thread (macOS), so only reading runs ahead.
        for frame in PrefetchingReader(frame_generator):
            processed = system.process_frame(frame, frame_count)
            frame_count += 1

            now = time.time()
            fps = 1.0 / max(1e-6, (now - prev_time))
            prev_time = now

            cv.putText(
                processed,
                f"FPS: {fps:.1f}",
                (10, 60),
                cv.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )

            cv.imshow("Billiard Analysis", processed)

            while True:
                key = cv.waitKey(1) & 0xFF
                if key == ord("q"):
                    cv.destroyAllWindows()
                    logger.info("🛑 Quit requested by user.")
                    return
                elif key == ord(" "):  # pause
                    paused = not paused
                    if paused:
                        logger.info(f"⏸️ Paused at frame {frame_count - 1}")
                    else:
                        logger.info("▶️ Resumed")
                    if not paused:
                        break
                elif not paused:
                    break

        cv.destroyAllWindows()
