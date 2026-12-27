"""Facial geometry (EAR, MAR, head-pose cue) and temporal drowsiness metrics.

All geometric functions expect ``points`` to be an ``(N, 2)`` array of facial
landmark pixel coordinates (x right, y down) in the order produced by the
MediaPipe Face Landmarker (478 landmarks).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import Config

# ---------------------------------------------------------------------------
# MediaPipe Face Landmarker indices
# ---------------------------------------------------------------------------
# Eye order: outer corner, upper-outer lid, upper-inner lid, inner corner,
# lower-inner lid, lower-outer lid.  The EAR formula below pairs P2-P6 and P3-P5.
RIGHT_EYE = (33, 160, 158, 133, 153, 144)    # subject's right eye
LEFT_EYE = (362, 385, 387, 263, 373, 380)    # subject's left eye

# Mouth landmarks: inner lip corners and the inner upper / lower lip centres.
MOUTH_LEFT = 78
MOUTH_RIGHT = 308
MOUTH_TOP = 13
MOUTH_BOTTOM = 14

# Head-pose cue landmarks: eye corners and nose tip / chin.
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
LEFT_EYE_INNER = 263
LEFT_EYE_OUTER = 362
NOSE_TIP = 1
CHIN = 152

# Every landmark read by the calculations above (18 of MediaPipe's 478).
# The app draws its tick marks only on these points.
USED_LANDMARKS: tuple[int, ...] = tuple(
    dict.fromkeys(
        (
            *RIGHT_EYE,
            *LEFT_EYE,
            MOUTH_LEFT,
            MOUTH_RIGHT,
            MOUTH_TOP,
            MOUTH_BOTTOM,
            RIGHT_EYE_OUTER,
            RIGHT_EYE_INNER,
            LEFT_EYE_INNER,
            LEFT_EYE_OUTER,
            NOSE_TIP,
            CHIN,
        )
    )
)

_EPS = 1e-6
# Timers are differences of floating-point timestamps; allow a tiny tolerance
# so a duration that is mathematically equal to a threshold always counts.
_TIME_EPS = 1e-9


# ---------------------------------------------------------------------------
# Pure geometry
# ---------------------------------------------------------------------------
def _distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(points: np.ndarray, eye: tuple[int, ...] = RIGHT_EYE) -> float:
    """EAR = (|P2-P6| + |P3-P5|) / (2 * |P1-P4|); small when the eye is closed."""
    p1, p2, p3, p4, p5, p6 = (points[i] for i in eye)
    horizontal = _distance(p1, p4)
    if horizontal < _EPS:
        return 0.0
    vertical = _distance(p2, p6) + _distance(p3, p5)
    return vertical / (2.0 * horizontal)


def mouth_aspect_ratio(points: np.ndarray) -> float:
    """MAR = inner lip opening / mouth width; large when the mouth is open."""
    width = _distance(points[MOUTH_LEFT], points[MOUTH_RIGHT])
    if width < _EPS:
        return 0.0
    opening = _distance(points[MOUTH_TOP], points[MOUTH_BOTTOM])
    return opening / width


def head_down_ratio(points: np.ndarray) -> float:
    """Scale-invariant head-pitch cue.

    Measures how far the nose tip sits below the eye line as a fraction of the
    eye-line-to-chin height.  The ratio barely changes with distance to the
    camera, head roll or head yaw, but clearly grows when the head drops
    forward (nodding), because the protruding nose tip swings downwards.
    """
    right_eye = 0.5 * (points[RIGHT_EYE_OUTER] + points[RIGHT_EYE_INNER])
    left_eye = 0.5 * (points[LEFT_EYE_INNER] + points[LEFT_EYE_OUTER])
    eye_mid = 0.5 * (right_eye + left_eye)
    face_height = float(points[CHIN][1] - eye_mid[1])
    if face_height < _EPS:
        return 0.0
    nose_drop = float(points[NOSE_TIP][1] - eye_mid[1])
    return nose_drop / face_height


@dataclass(frozen=True)
class RawMetrics:
    """Instantaneous measurements from a single frame."""

    ear: float
    mar: float
    head_ratio: float


def compute_raw_metrics(points: np.ndarray) -> RawMetrics:
    """Compute EAR, MAR and the head-pitch cue from one frame of landmarks."""
    ear = 0.5 * (
        eye_aspect_ratio(points, RIGHT_EYE) + eye_aspect_ratio(points, LEFT_EYE)
    )
    return RawMetrics(
        ear=ear,
        mar=mouth_aspect_ratio(points),
        head_ratio=head_down_ratio(points),
    )


# ---------------------------------------------------------------------------
# Temporal tracking
# ---------------------------------------------------------------------------
@dataclass
class FrameMetrics:
    """Per-frame measurements enriched with rolling / sustained indicators."""

    timestamp: float
    ear: float
    mar: float
    eyes_closed: bool
    closure_seconds: float
    microsleep: bool
    perclos: float
    perclos_ready: bool
    mouth_open: bool
    mouth_open_seconds: float
    yawning: bool
    head_ratio: float
    head_baseline: float | None
    head_deviation: float
    calibrating: bool
    calibration_progress: float
    nod_active: bool
    head_down_seconds: float
    nodding: bool


class MetricsTracker:
    """Turns per-frame raw values into PERCLOS and sustained-sign timers."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        # (timestamp, eyes_closed) samples inside the rolling PERCLOS window.
        self._samples: deque[tuple[float, bool]] = deque()
        self._closed_count = 0

        self._last_ts: float | None = None
        self._observed_since: float | None = None
        self._closed_since: float | None = None
        self._mouth_open_since: float | None = None
        self._head_down_since: float | None = None

        self._calibration_samples: list[float] = []
        self._baseline: float | None = None

    # -- lifecycle ---------------------------------------------------------
    @property
    def head_baseline(self) -> float | None:
        return self._baseline

    # -- main update -------------------------------------------------------
    def update(self, ear: float, mar: float, head_ratio: float, timestamp: float) -> FrameMetrics:
        cfg = self.cfg
        ts = float(timestamp)

        # A long gap (face lost, stalled camera) breaks continuous signs; the
        # PERCLOS window keeps its old samples and simply ages them out.
        previous_ts = self._last_ts
        if previous_ts is not None and ts - previous_ts > cfg.max_sample_gap:
            self._closed_since = None
            self._mouth_open_since = None
            self._head_down_since = None
        # PERCLOS "observation time" starts at the first frame after a reset or
        # after a gap longer than the window itself (all earlier samples are
        # then outside the window).  This is separate from the timestamps of
        # the samples left in the window so that min_seconds == window works
        # even though the oldest sample inside the window is always slightly
        # younger than the window length.
        if (
            self._observed_since is None
            or (previous_ts is not None and ts - previous_ts > cfg.perclos_window)
        ):
            self._observed_since = ts
        self._last_ts = ts

        # 1. Eye closure and continuous closure duration.
        eyes_closed = ear < cfg.ear_threshold
        if eyes_closed:
            if self._closed_since is None:
                self._closed_since = ts
            closure_seconds = ts - self._closed_since
        else:
            self._closed_since = None
            closure_seconds = 0.0
        microsleep = eyes_closed and closure_seconds >= cfg.microsleep_seconds - _TIME_EPS

        # 2. Rolling PERCLOS over the last `perclos_window` seconds (informational).
        self._samples.append((ts, eyes_closed))
        if eyes_closed:
            self._closed_count += 1
        cutoff = ts - cfg.perclos_window
        while self._samples and self._samples[0][0] <= cutoff:
            _, was_closed = self._samples.popleft()
            if was_closed:
                self._closed_count -= 1
        sample_count = len(self._samples)
        perclos = self._closed_count / sample_count if sample_count else 0.0
        history_span = ts - self._observed_since if self._observed_since is not None else 0.0
        perclos_ready = (
            sample_count >= 2 and history_span >= cfg.perclos_min_seconds - _TIME_EPS
        )

        # 3. Mouth opening and yawning.
        mouth_open = mar >= cfg.mar_threshold
        if mouth_open:
            if self._mouth_open_since is None:
                self._mouth_open_since = ts
            mouth_open_seconds = ts - self._mouth_open_since
        else:
            self._mouth_open_since = None
            mouth_open_seconds = 0.0
        yawning = mouth_open and mouth_open_seconds >= cfg.yawn_seconds - _TIME_EPS

        # 4. Neutral head pose calibration, then nodding detection.
        if self._baseline is None:
            self._calibration_samples.append(head_ratio)
            if len(self._calibration_samples) >= cfg.calibration_frames:
                self._baseline = float(np.median(self._calibration_samples))
        calibrating = self._baseline is None
        if calibrating:
            calibration_progress = min(1.0, len(self._calibration_samples) / cfg.calibration_frames)
            head_deviation = 0.0
            nod_active = False
            head_down_seconds = 0.0
            nodding = False
        else:
            calibration_progress = 1.0
            head_deviation = head_ratio - self._baseline
            nod_active = head_deviation > cfg.nod_delta
            if nod_active:
                if self._head_down_since is None:
                    self._head_down_since = ts
                head_down_seconds = ts - self._head_down_since
            else:
                self._head_down_since = None
                head_down_seconds = 0.0
            nodding = nod_active and head_down_seconds >= cfg.nod_seconds - _TIME_EPS

        return FrameMetrics(
            timestamp=ts,
            ear=float(ear),
            mar=float(mar),
            eyes_closed=eyes_closed,
            closure_seconds=closure_seconds,
            microsleep=microsleep,
            perclos=perclos,
            perclos_ready=perclos_ready,
            mouth_open=mouth_open,
            mouth_open_seconds=mouth_open_seconds,
            yawning=yawning,
            head_ratio=float(head_ratio),
            head_baseline=self._baseline,
            head_deviation=head_deviation,
            calibrating=calibrating,
            calibration_progress=calibration_progress,
            nod_active=nod_active,
            head_down_seconds=head_down_seconds,
            nodding=nodding,
        )
