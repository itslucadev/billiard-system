from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable
import supervision as sv
import numpy as np

from .types import FrameBatch, TableData, DetectionData, TrackingData, AnnotationData, PipelineContext


@runtime_checkable
class PipelineStage(Protocol):
    def __call__(self, ctx: PipelineContext, data):
        ...


class ITableProcessor(ABC):
    @abstractmethod
    def process(self, ctx: PipelineContext, frame: FrameBatch) -> TableData: ...


class IDetector(ABC):
    @abstractmethod
    def detect(self, ctx: PipelineContext, table: TableData) -> DetectionData: ...


class ITracker(ABC):
    @abstractmethod
    def update(self, ctx: PipelineContext, detections: DetectionData) -> TrackingData: ...


class IAnnotator(ABC):
    @abstractmethod
    def annotate(self, ctx: PipelineContext, table: TableData, tracking: TrackingData) -> AnnotationData: ...
