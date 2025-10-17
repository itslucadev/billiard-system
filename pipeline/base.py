import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from models import Ball, Hit
from modules import HitDetection, Table, TrackerState

logger = logging.getLogger("SYSTEM")


@dataclass
class Ctx:
    index: int
    original_frame: np.ndarray  # BGR
    warped_frame: Optional[np.ndarray] = None  # Warped BGR
    balls: List[Ball] = field(default_factory=list)
    hits: List[Hit] = field(default_factory=list)
    annotated: Optional[np.ndarray] = None


@dataclass
class GlobalContext:
    table: Table
    tracker_state: TrackerState
    hit_detector: HitDetection


class BilliardSystem:
    def __init__(self, context: GlobalContext, stages: list):
        self.context = context
        self.stages = stages

    def process_frame(self, frame, index):
        ctx = Ctx(original_frame=frame, index=index)
        for s in self.stages:
            ctx = s.process(ctx, self.context)
            self.context.tracker_state.update(ctx.balls, frame)
        return ctx.annotated


class Stage:
    name: str = "stage"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        return ctx
