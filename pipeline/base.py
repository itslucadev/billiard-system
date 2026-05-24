import logging
import time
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
    capture_timestamp_ns: Optional[int] = None
    presentation_timestamp_ns: Optional[int] = None
    warped_frame: Optional[np.ndarray] = None
    raw_balls: List[Ball] = field(default_factory=list)
    filtered_balls: List[Ball] = field(default_factory=list)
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


@dataclass
class StageTiming:
    name: str
    started_ns: int
    finished_ns: int

    @property
    def duration_ns(self) -> int:
        return self.finished_ns - self.started_ns


@dataclass
class FrameProcessRecord:
    index: int
    capture_timestamp_ns: Optional[int]
    presentation_timestamp_ns: Optional[int]
    started_ns: int
    finished_ns: int
    stage_timings: List[StageTiming]
    ctx: Ctx

    @property
    def duration_ns(self) -> int:
        return self.finished_ns - self.started_ns


class BilliardSystem:
    def __init__(self, context: GlobalContext, stages: list):
        self.context = context
        self.stages = stages

    def process_frame_record(
        self,
        frame,
        index,
        capture_timestamp_ns: Optional[int] = None,
        presentation_timestamp_ns: Optional[int] = None,
    ) -> FrameProcessRecord:
        logger.debug(f"Processing frame {index}")
        logger.debug(
            "--------------------------------START--------------------------------"
        )
        started_ns = time.perf_counter_ns()
        ctx = Ctx(
            original_frame=frame,
            index=index,
            capture_timestamp_ns=capture_timestamp_ns,
            presentation_timestamp_ns=presentation_timestamp_ns,
        )
        stage_timings: List[StageTiming] = []
        for s in self.stages:
            stage_started_ns = time.perf_counter_ns()
            ctx = s.process(ctx, self.context)
            stage_finished_ns = time.perf_counter_ns()
            stage_timings.append(
                StageTiming(
                    name=s.name,
                    started_ns=stage_started_ns,
                    finished_ns=stage_finished_ns,
                )
            )

        # After Pipeline is run, update global context
        self.context.tracker_state.update(ctx.balls)
        self.context.table.last_warped_frame = ctx.warped_frame

        logger.debug(
            "--------------------------------END--------------------------------"
        )

        finished_ns = time.perf_counter_ns()
        return FrameProcessRecord(
            index=index,
            capture_timestamp_ns=capture_timestamp_ns,
            presentation_timestamp_ns=presentation_timestamp_ns,
            started_ns=started_ns,
            finished_ns=finished_ns,
            stage_timings=stage_timings,
            ctx=ctx,
        )

    def process_frame(
        self,
        frame,
        index,
        capture_timestamp_ns: Optional[int] = None,
        presentation_timestamp_ns: Optional[int] = None,
    ):
        record = self.process_frame_record(
            frame,
            index,
            capture_timestamp_ns=capture_timestamp_ns,
            presentation_timestamp_ns=presentation_timestamp_ns,
        )
        return record.ctx.annotated


class Stage:
    name: str = "stage"

    def process(self, ctx: Ctx, g: GlobalContext) -> Ctx:
        return ctx
