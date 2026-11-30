"""Overlap video decoding and encoding with the pipeline.

The pipeline itself stays on the calling thread because tracking, motion and
episodes depend on the previous frame. Only reading and writing, which depend
on nothing, run beside it. OpenCV and CoreML release the GIL while they work,
so plain threads give real parallelism here.
"""

import queue
import threading
from typing import Callable, Iterable, Iterator, Optional

import numpy as np

# Small queues: a 4K frame is ~25 MB, and live use must not build up latency.
QUEUE_SIZE = 4
_END = object()


class PrefetchingReader:
    """Pulls frames from a generator on a background thread."""

    def __init__(self, frames: Iterable[np.ndarray], size: int = QUEUE_SIZE):
        self._frames = frames
        self._queue: queue.Queue = queue.Queue(maxsize=size)
        self._stop = threading.Event()
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            for frame in self._frames:
                if not self._put(frame):
                    return
        except BaseException as e:
            self._error = e
        self._put(_END)

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def __iter__(self) -> Iterator[np.ndarray]:
        try:
            while True:
                item = self._queue.get()
                if item is _END:
                    if self._error is not None:
                        raise self._error
                    return
                yield item
        finally:
            self.close()

    def close(self):
        self._stop.set()
        self._thread.join()


class BackgroundWriter:
    """Hands frames to `write` on a background thread, in order."""

    def __init__(self, write: Callable[[np.ndarray], None], size: int = QUEUE_SIZE):
        self._write = write
        self._queue: queue.Queue = queue.Queue(maxsize=size)
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def _run(self):
        while True:
            frame = self._queue.get()
            if frame is _END:
                return
            if self._error is None:
                try:
                    self._write(frame)
                except BaseException as e:
                    self._error = e

    def put(self, frame: np.ndarray):
        if self._error is not None:
            raise self._error
        self._queue.put(frame)

    def __exit__(self, *exc):
        self._queue.put(_END)
        self._thread.join()
        if self._error is not None and exc[0] is None:
            raise self._error
