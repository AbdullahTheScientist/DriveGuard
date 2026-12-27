"""Monitoring session: webcam/video frames -> Face Landmarker -> alertness engine -> alarm.

The frontend owns the Tk window and calls :class:`DetectionSession` once per
frame.  Frames are left untouched unless ``show_landmarks`` is enabled, in
which case small tick marks are drawn on the landmarks used by the metrics
(eyes, mouth, nose tip and chin), not on all 478 detected landmarks.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .alarm import Alarm
from .config import Config
from .detector import AlertnessEngine, DriverState
from .landmarks import FaceLandmarker
from .metrics import USED_LANDMARKS, compute_raw_metrics

# Tick-mark colours in OpenCV BGR order.
LANDMARK_TICK_COLOR = (0, 255, 0)        # green while alert
LANDMARK_ALARM_COLOR = (0, 0, 255)       # red while the drowsiness alarm is active


def open_capture(cfg: Config, video_path: str | None = None) -> tuple[cv2.VideoCapture, bool, float]:
    """Open the webcam (or a video file for uploaded videos).

    Returns ``(capture, is_live, source_fps)``.  The webcam is requested at
    ``cfg.frame_width x cfg.frame_height`` (640x480 by default).
    """
    if video_path:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not 1.0 <= fps <= 240.0:
            fps = 30.0
        return capture, False, fps

    capture = cv2.VideoCapture(cfg.camera_index)

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open webcam {cfg.camera_index}. Close other apps using the camera, "
            "check the camera privacy settings, or try again."
        )

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return capture, True, 30.0


def draw_landmark_ticks(
    frame_bgr: np.ndarray,
    landmarks: np.ndarray,
    colour: tuple[int, int, int] = LANDMARK_TICK_COLOR,
    indices: tuple[int, ...] = USED_LANDMARKS,
) -> None:
    """Draw a small tick mark at each landmark used in the calculations, in place.

    ``landmarks`` is the full normalised (478, 3) MediaPipe set; only the
    ``indices`` points read by EAR, MAR and the head-ratio cue are drawn.
    """
    height, width = frame_bgr.shape[:2]
    selected = landmarks[list(indices), :2]
    xs = np.rint(selected[:, 0] * width).astype(np.int32)
    ys = np.rint(selected[:, 1] * height).astype(np.int32)
    for x, y in zip(xs.tolist(), ys.tolist()):
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(frame_bgr, (x, y), 1, colour, -1, lineType=cv2.LINE_AA)


class DetectionSession:
    """One webcam or uploaded-video run.

    The caller reads frames with :meth:`read_frame`, feeds them to
    :meth:`process_frame` and shows the frame afterwards.  The frame is shown
    unchanged unless ``show_landmarks`` is enabled (initially taken from
    ``cfg.show_landmarks`` and safe to change while a run is in progress), in
    which case tick marks are drawn on the landmarks used by the metrics
    (18 points: eyes, mouth, nose tip and chin): green normally and red while
    the drowsiness alarm is active.  Call :meth:`close` when the run ends or
    the window is closed.
    """

    def __init__(self, cfg: Config, video_path: str | None = None, alarm: Alarm | None = None):
        cfg.validate()
        self.cfg = cfg
        self.video_path = video_path
        self.show_landmarks = bool(cfg.show_landmarks)   # live-togglable from the frontend
        self.alarm = alarm if alarm is not None else Alarm(
            enabled=True,
            speech=cfg.alarm_speech,
            speech_text=cfg.alarm_speech_text,
            speech_repeat_seconds=cfg.alarm_speech_repeat_seconds,
        )
        self.engine = AlertnessEngine(cfg)
        self.last_state: DriverState | None = None
        self.frames_processed = 0
        self.face_frames = 0
        self.alarm_episodes = 0

        self._last_ts_ms = 0
        self._frame_index = 0

        self.capture, self.is_live, self.source_fps = open_capture(cfg, video_path)
        try:
            self.landmarker = FaceLandmarker(cfg.landmark_model_path)
        except Exception:
            self.capture.release()
            self.alarm.close()
            raise

    def read_frame(self) -> tuple[bool, np.ndarray | None, float]:
        """Read and prepare the next frame.

        Returns ``(ok, frame, timestamp)``.  The webcam image is mirrored and
        every frame is resized to the configured size before detection.  Live
        timestamps come from the real clock; video timestamps come from the
        frame index and the file's FPS.
        """
        ok, frame = self.capture.read()
        if not ok:
            return False, None, 0.0

        if self.is_live:
            timestamp = time.perf_counter()
        else:
            timestamp = self._frame_index / self.source_fps
        self._frame_index += 1

        if self.is_live and self.cfg.mirror:
            frame = cv2.flip(frame, 1)
        if frame.shape[1] != self.cfg.frame_width or frame.shape[0] != self.cfg.frame_height:
            frame = cv2.resize(
                frame, (self.cfg.frame_width, self.cfg.frame_height),
                interpolation=cv2.INTER_LINEAR,
            )
        return True, frame, timestamp

    def process_frame(self, frame: np.ndarray, timestamp: float) -> DriverState | None:
        """Detect the face, update the alertness engine and drive the alarm.

        Returns the driver state, or ``None`` when no face was found.
        """
        # MediaPipe VIDEO mode needs strictly increasing timestamps (ms).
        ts_ms = int(round(timestamp * 1000.0))
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        landmarks = self.landmarker.detect(frame, ts_ms)
        self.frames_processed += 1
        if landmarks is None:
            self.engine.on_face_lost(timestamp)
            self.alarm.stop()                         # silence beeps and voice
            self.last_state = None
            return None

        self.face_frames += 1
        height, width = frame.shape[:2]
        points = landmarks[:, :2] * np.array([width, height], dtype=np.float32)
        raw = compute_raw_metrics(points)
        _, state = self.engine.process(raw.ear, raw.mar, raw.head_ratio, timestamp)
        if self.show_landmarks:
            tick_colour = LANDMARK_ALARM_COLOR if state.alarm else LANDMARK_TICK_COLOR
            draw_landmark_ticks(frame, landmarks, tick_colour)
        self.last_state = state
        self._update_alarm(state)
        return state

    def _update_alarm(self, state: DriverState) -> None:
        if not self.alarm.enabled:
            return
        if state.alarm and not self.alarm.active:
            self.alarm.start()
            self.alarm_episodes += 1
        elif not state.alarm and self.alarm.active:
            # Stop beeping now, but let a spoken warning that is already
            # playing finish its sentence.
            self.alarm.release()

    def close(self) -> None:
        """Stop the alarm and release the camera, landmarker and audio."""
        self.alarm.close()
        self.landmarker.close()
        self.capture.release()
