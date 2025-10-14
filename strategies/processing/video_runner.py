from typing import Generator

import numpy as np


class VideoProcessingRunner:
    def __init__(self, strategy):
        self.strategy = strategy

    def run(self, system, frame_generator: Generator[np.ndarray, None, None]):
        """Executes the selected strategy."""
        self.strategy.run(system, frame_generator)
