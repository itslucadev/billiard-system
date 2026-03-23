import logging
from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np

from models import Ball, HitEvent
from modules import EpisodeManager, MotionManager, Table, TrackerState

logger = logging.getLogger("SYSTEM")


@dataclass
class Ctx:
    index: int
    original_frame: np.ndarray
    warped_frame: Optional[np.ndarray] = None
    balls: List[Ball] = field(default_factory=list)
    hits: List[HitEvent] = field(default_factory=list)
    annotated: Optional[np.ndarray] = None


@dataclass
class GlobalContext:
    table: Table
    tracker_state: TrackerState
    motion_manager: MotionManager
    episode_manager: EpisodeManager
    exercise_validator: Optional[Any] = None
    observed_ball_radius: Optional[float] = None


class BilliardSystem:
    def __init__(self, context: GlobalContext, stages: list):
        self.context = context
        self.stages = stages

    def process_frame(self, frame, index):
        logger.debug(f"Processing frame {index}")
        logger.debug(
            "--------------------------------START--------------------------------"
        )
        ctx = Ctx(original_frame=frame, index=index)
        for s in self.stages:
            # time_start = time.time()
            ctx = s.process(ctx, self.context)
            # time_end = time.time()
            # print(f"Stage {s.name} took {time_end - time_start} seconds")

        # After Pipeline is run, update global context
        self.context.tracker_state.update(ctx.balls)
        self.context.table.last_warped_frame = ctx.warped_frame

        logger.debug(
            "--------------------------------END--------------------------------"
        )

        return ctx.annotated


class Stage:
    name: str = "stage"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        return ctx
