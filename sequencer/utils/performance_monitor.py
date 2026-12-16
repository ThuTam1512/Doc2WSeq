"""Lightweight performance monitoring utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict


@dataclass(slots=True)
class _TimingEntry:
    start: float = 0.0
    duration: float = 0.0


class PerformanceMonitor:
    """Track execution durations for pipeline operations."""

    def __init__(self) -> None:
        """Initializes the performance monitor."""
        self._operation_timings: Dict[str, _TimingEntry] = {}
        self._processing_start: float = 0.0
        self._processing_end: float = 0.0

    def start_processing(self) -> None:
        """Starts tracking overall processing time."""
        self._processing_start = time.perf_counter()

    def end_processing(self) -> None:
        """Ends tracking overall processing time."""
        self._processing_end = time.perf_counter()

    def start_operation(self, name: str) -> None:
        """Starts timing a specific operation."""
        self._operation_timings[name] = _TimingEntry(start=time.perf_counter())

    def end_operation(self, name: str) -> None:
        """Ends timing a specific operation."""
        entry = self._operation_timings.get(name)
        if entry is None:
            return
        entry.duration = time.perf_counter() - entry.start

    def get_total_processing_time_ms(self) -> float:
        """Returns total processing time in milliseconds."""
        if self._processing_end <= self._processing_start:
            return 0.0
        return (self._processing_end - self._processing_start) * 1000.0

    def get_total_processing_time_sec(self) -> float:
        """Returns total processing time in seconds."""
        return self.get_total_processing_time_ms() / 1000.0

    def get_operation_duration_ms(self, name: str) -> float:
        """Returns duration of a specific operation in milliseconds."""
        entry = self._operation_timings.get(name)
        if not entry:
            return 0.0
        return entry.duration * 1000.0

