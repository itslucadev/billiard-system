import logging
from collections import deque

import numpy as np

from config import EpisodeConfig
from pipeline import Ctx, GlobalContext, Stage
from strategies.tracking import TrackingStrategy

logger = logging.getLogger("TRACKING")

RADIUS_CALIBRATION_FRAMES = 30


class TrackingStage(Stage):
    name = "tracking"

    def __init__(self, strategy: TrackingStrategy):
        self.strategy = strategy
        self.first_frame_processed = False
        self._radius_samples: deque = deque(maxlen=RADIUS_CALIBRATION_FRAMES)
        self._radius_calibrated = False

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        ctx.balls = self.strategy.update(ctx.balls, ctx.warped_frame, g.tracker_state)

        logger.debug(f"Tracks: {ctx.balls}")

        if ctx.balls and not self._radius_calibrated:
            self._update_ball_radius(ctx, g)

        if (
            not self.first_frame_processed
            and ctx.balls
            and g.exercise_validator is not None
        ):
            logger.info(
                "First frame with balls detected, initializing exercise mapping"
            )
            g.exercise_validator.initialize_ball_mapping(ctx.balls)
            self.first_frame_processed = True

        return ctx

    def _update_ball_radius(self, ctx: Ctx, g: GlobalContext) -> None:
        radii = [ball.radius for ball in ctx.balls if ball.radius > 0]
        if radii:
            self._radius_samples.append(np.median(radii))

        if len(self._radius_samples) >= RADIUS_CALIBRATION_FRAMES:
            observed = float(np.median(self._radius_samples))
            g.observed_ball_radius = observed
            g.episode_manager.config = EpisodeConfig.scaled(observed)
            self._radius_calibrated = True
            logger.info(
                f"Ball radius calibrated: {observed:.1f}px "
                f"(collision_dist={observed * EpisodeConfig.BALL_COLLISION_DISTANCE_FACTOR:.1f}px, "
                f"cushion_dist={observed * EpisodeConfig.CUSHION_DISTANCE_FACTOR:.1f}px)"
            )
