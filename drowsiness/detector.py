"""Threshold-based drowsiness alert rules and alarm latching.

The alert is driven by three sustained conditions only: eyes closed for
``microsleep_seconds``, mouth open for ``yawn_seconds`` and head down for
``nod_seconds``.  PERCLOS is still tracked as an informational metric but does
not raise an alert on its own.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .metrics import FrameMetrics, MetricsTracker


@dataclass
class DriverState:
    """Final per-frame alert state of the driver."""

    alarm: bool                   # True while the alert (banner, red ticks, sound) is active
    reasons: tuple[str, ...]      # human-readable causes, most important first


class AlertnessEngine:
    """Stateful per-driver pipeline: raw values -> metrics -> rules -> alert."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracker = MetricsTracker(cfg)
        self._alarm_until: float | None = None

    def on_face_lost(self, timestamp: float) -> None:
        """Drop the alarm hold while no face is visible.

        Continuous timers are reset automatically by the tracker if the gap
        between valid frames exceeds ``cfg.max_sample_gap``.
        """
        self._alarm_until = None

    # ------------------------------------------------------------------
    def _trigger_reasons(self, metrics: FrameMetrics) -> list[str]:
        """Evaluate the drowsiness thresholds on the tracked metrics."""
        reasons: list[str] = []
        if metrics.microsleep:
            reasons.append(f"eyes closed {metrics.closure_seconds:.1f}s")
        if metrics.yawning:
            reasons.append(f"yawning {metrics.mouth_open_seconds:.1f}s")
        if metrics.nodding:
            reasons.append(f"head down {metrics.head_down_seconds:.1f}s")
        return reasons

    def process(
        self, ear: float, mar: float, head_ratio: float, timestamp: float
    ) -> tuple[FrameMetrics, DriverState]:
        """Account for one frame with a detected face."""
        cfg = self.cfg
        ts = float(timestamp)

        metrics = self.tracker.update(ear, mar, head_ratio, ts)
        reason_list = self._trigger_reasons(metrics)
        triggered = bool(reason_list)
        reasons: tuple[str, ...] = tuple(reason_list) if triggered else ()

        # Latch the alarm briefly so it does not flicker on single calm frames.
        if triggered:
            self._alarm_until = ts + cfg.alarm_hold_seconds
        alarm = self._alarm_until is not None and ts <= self._alarm_until
        if not alarm:
            self._alarm_until = None

        state = DriverState(alarm=alarm, reasons=reasons)
        return metrics, state
