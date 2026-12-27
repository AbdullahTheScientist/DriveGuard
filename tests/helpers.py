"""Shared helpers for building synthetic landmarks and configurations in tests."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from drowsiness.config import Config
from drowsiness.metrics import (
    CHIN,
    LEFT_EYE,
    LEFT_EYE_OUTER,
    MOUTH_BOTTOM,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    MOUTH_TOP,
    NOSE_TIP,
    RIGHT_EYE,
    RIGHT_EYE_OUTER,
)


def make_cfg(**overrides) -> Config:
    """Return a validated Config with the given fields replaced."""
    cfg = replace(Config(), **overrides)
    cfg.validate()
    return cfg


def make_landmarks(
    ear: float = 0.30,
    mar: float = 0.05,
    head_ratio: float = 0.45,
    ear_left: float | None = None,
    ear_right: float | None = None,
    scale: float = 1.0,
    center: tuple[float, float] = (270.0, 250.0),
) -> np.ndarray:
    """Build a (478, 2) landmark array whose EAR / MAR / head ratio are exact.

    Local layout (pixels): eye line at y=200 with eye centres at x=240 and
    x=300, chin at y=300 (face height = 100 px), nose at y=200+100*head_ratio,
    mouth at y=250 with width 40 px.  The points are then scaled around
    (270, 250) and moved to ``center``.
    """
    ear_left = ear if ear_left is None else ear_left
    ear_right = ear if ear_right is None else ear_right

    pts = np.zeros((478, 2), dtype=np.float64)

    def place_eye(eye: tuple[int, ...], cx: float, cy: float, outer_side: int, ear_value: float) -> None:
        p1, p2, p3, p4, p5, p6 = eye
        half_width = 15.0
        v = ear_value * 2.0 * half_width          # vertical opening => EAR = v / (2 * half_width)
        pts[p1] = (cx + outer_side * half_width, cy)
        pts[p4] = (cx - outer_side * half_width, cy)
        pts[p2] = (cx + outer_side * half_width / 2.0, cy - v / 2.0)
        pts[p6] = (cx + outer_side * half_width / 2.0, cy + v / 2.0)
        pts[p3] = (cx - outer_side * half_width / 2.0, cy - v / 2.0)
        pts[p5] = (cx - outer_side * half_width / 2.0, cy + v / 2.0)

    # Subject's right eye is on the image-left side (outer corner points left).
    place_eye(RIGHT_EYE, 240.0, 200.0, -1, ear_right)
    # Subject's left eye is on the image-right side (outer corner points right).
    place_eye(LEFT_EYE, 300.0, 200.0, +1, ear_left)

    eye_mid = 0.5 * (pts[RIGHT_EYE_OUTER] + pts[LEFT_EYE_OUTER])      # (270, 200)
    pts[NOSE_TIP] = (eye_mid[0], eye_mid[1] + 100.0 * head_ratio)
    pts[CHIN] = (eye_mid[0], eye_mid[1] + 100.0)

    width = 40.0
    opening = mar * width
    pts[MOUTH_LEFT] = (250.0, 250.0)
    pts[MOUTH_RIGHT] = (290.0, 250.0)
    pts[MOUTH_TOP] = (270.0, 250.0 - opening / 2.0)
    pts[MOUTH_BOTTOM] = (270.0, 250.0 + opening / 2.0)

    # Fill every remaining landmark with a plausible point inside the face so
    # geometry helpers always receive a complete (478, 2) array.
    unused = np.all(pts == 0.0, axis=1)
    pts[unused] = (270.0, 250.0)

    pivot = np.array([270.0, 250.0])
    pts = (pts - pivot) * scale + np.asarray(center, dtype=np.float64)
    return pts.astype(np.float32)
