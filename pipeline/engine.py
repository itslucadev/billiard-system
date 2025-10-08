from __future__ import annotations

from typing import Callable, List, Any
from .types import PipelineContext


class Pipeline:
    def __init__(self, stages: List[Callable[[PipelineContext, Any], Any]]):
        self.stages = stages

    def run_step(self, ctx: PipelineContext, data):
        out = data
        for stage in self.stages:
            out = stage(ctx, out)
        return out
