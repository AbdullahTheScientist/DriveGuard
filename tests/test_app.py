"""Tests for the detection session and the two-option Tkinter frontend.

Video files are written to a temporary directory; drowsiness scenarios replace
the Face Landmarker with a deterministic fake so landmark input can be
controlled frame by frame.  One end-to-end test runs the real MediaPipe model
on a generated clip of the bundled test portrait.  Frontend tests use a hidden
Tk window and a fake session, so they never open a real camera or play sound.
"""
from __future__ import annotations

import contextlib
import io
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from drowsiness.alarm import Alarm
from drowsiness.app import DetectionSession, draw_landmark_ticks, open_capture
from drowsiness.config import Config
from drowsiness.detector import DriverState
from drowsiness.frontend import DrowsinessFrontend
from drowsiness.metrics import NOSE_TIP, USED_LANDMARKS
from tests.helpers import make_landmarks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(Config().landmark_model_path)
FACE_IMAGE = PROJECT_ROOT / "tests" / "assets" / "test_face.jpg"


def write_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> Path:
    """Write BGR frames to an MJPG AVI file."""
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create a test video (MJPG encoder missing)")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def gray_frame(value: int = 120, width: int = 640, height: int = 480) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


def colour_frame(bgr: tuple[int, int, int], width: int = 640, height: int = 480) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = bgr
    return frame


def landmarks_array(ear: float, mar: float = 0.05, head_ratio: float = 0.40) -> np.ndarray:
    """Build landmarks for a 640x480 frame, normalised like MediaPipe output."""
    points = make_landmarks(
        ear=ear, mar=mar, head_ratio=head_ratio, scale=1.6, center=(320.0, 200.0)
    )
    # MediaPipe returns coordinates normalised by frame width / height; the
    # backend multiplies them back by (640, 480) before computing EAR / MAR.
    normalised = points / np.array([640.0, 480.0], dtype=np.float32)
    return np.column_stack([normalised, np.zeros(len(points), dtype=np.float32)]).astype(np.float32)


def landmark_pixel(index: int, ear: float = 0.32, mar: float = 0.05,
                   head_ratio: float = 0.40) -> tuple[int, int]:
    """Pixel ``(x, y)`` of one landmark in the synthetic 640x480 test frames."""
    points = make_landmarks(
        ear=ear, mar=mar, head_ratio=head_ratio, scale=1.6, center=(320.0, 200.0)
    )
    return int(round(float(points[index, 0]))), int(round(float(points[index, 1])))


class FakeLandmarker:
    """Stands in for ``FaceLandmarker``; returns a scripted sequence of results.

    Each script entry is either ``None`` (no face) or a tuple
    ``(ear, mar, head_ratio)`` so the tracker sees continuous eye closure /
    yawning / nodding.  Class-level state is reset for every run via
    :meth:`reset`.
    """

    script: list = []
    instances: list["FakeLandmarker"] = []
    frames_seen: list[np.ndarray] = []
    timestamps: list[int] = []
    delay: float = 0.0
    record_frames: bool = False

    def __init__(self, model_path):
        self.model_path = model_path
        self.closed = False
        self.call = 0
        FakeLandmarker.instances.append(self)

    @classmethod
    def reset(cls, script: list, record_frames: bool = False, delay: float = 0.0) -> None:
        cls.script = list(script)
        cls.instances = []
        cls.frames_seen = []
        cls.timestamps = []
        cls.delay = float(delay)
        cls.record_frames = bool(record_frames)

    def detect(self, frame_bgr, timestamp_ms=0):
        index = self.call
        self.call += 1
        FakeLandmarker.timestamps.append(int(timestamp_ms))
        if FakeLandmarker.record_frames:
            FakeLandmarker.frames_seen.append(frame_bgr.copy())
        if FakeLandmarker.delay > 0:
            time.sleep(FakeLandmarker.delay)               # lets the alarm thread run
        entry = FakeLandmarker.script[min(index, len(FakeLandmarker.script) - 1)]
        if entry is None:
            return None
        ear, mar, head_ratio = entry
        return landmarks_array(ear, mar, head_ratio)

    def close(self):
        self.closed = True


class FakeCapture:
    """In-memory stand-in for ``cv2.VideoCapture``."""

    def __init__(self, frames: list[np.ndarray]):
        self.frames = list(frames)
        self.index = 0
        self.released = False

    def read(self):
        if self.released or self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame.copy()

    def release(self):
        self.released = True


def make_recording_alarm(beeps: list[float]) -> Alarm:
    return Alarm(
        enabled=True, beep_ms=2, gap_ms=4, repeat_pause_ms=60, beeps_per_cycle=1,
        beep_fn=lambda: beeps.append(1.0), speech=False,
    )


def run_session(session: DetectionSession) -> list:
    """Read and process frames until the source ends; return all states."""
    states = []
    while True:
        ok, frame, timestamp = session.read_frame()
        if not ok:
            break
        states.append(session.process_frame(frame, timestamp))
    return states


class CaptureTests(unittest.TestCase):
    def test_open_video_file_reports_fps_and_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "clip.avi", [gray_frame(50 + i) for i in range(6)], fps=25.0)
            capture, is_live, fps = open_capture(Config(), str(path))
            try:
                self.assertFalse(is_live)
                self.assertAlmostEqual(fps, 25.0, delta=1.0)
                frames = []
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
            finally:
                capture.release()
            self.assertEqual(len(frames), 6)
            self.assertEqual(frames[0].shape, (480, 640, 3))

    def test_open_missing_video_file_raises(self):
        with self.assertRaises(RuntimeError) as ctx:
            open_capture(Config(), str(PROJECT_ROOT / "does_not_exist.avi"))
        self.assertIn("Could not open video file", str(ctx.exception))


class DetectionSessionTests(unittest.TestCase):
    def tearDown(self):
        FakeLandmarker.reset([])

    def test_video_session_runs_microsleep_clip_and_triggers_alarm(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 105 frames at 30 fps: 1 s open eyes, then 2.5 s with eyes shut.
            # Also uses a 320x240 source to exercise resizing to 640x480.
            frames = [gray_frame(90, width=320, height=240) for _ in range(105)]
            path = write_video(Path(tmp) / "microsleep.avi", frames, fps=30.0)
            script = [(0.32, 0.05, 0.40)] * 30 + [(0.10, 0.05, 0.40)] * 75
            FakeLandmarker.reset(script, record_frames=True, delay=0.003)

            beeps: list[float] = []
            alarm = make_recording_alarm(beeps)
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(Config(), video_path=str(path), alarm=alarm)
                try:
                    states = run_session(session)
                    self.assertEqual(session.frames_processed, 105)
                    self.assertEqual(session.face_frames, 105)
                    self.assertEqual(session.alarm_episodes, 1)
                    self.assertEqual(len(states), 105)
                    self.assertIsNotNone(session.last_state)
                    self.assertTrue(session.last_state.alarm)
                    self.assertTrue(any("eyes closed" in r for r in session.last_state.reasons))
                    self.assertIsNotNone(states[0])
                    self.assertFalse(states[0].alarm)
                    self.assertEqual(states[0].reasons, ())
                    self.assertGreaterEqual(len(beeps), 1)
                    self.assertFalse(FakeLandmarker.instances[0].closed)
                    # MediaPipe VIDEO mode timestamps must strictly increase.
                    self.assertEqual(len(FakeLandmarker.timestamps), 105)
                    self.assertTrue(all(
                        b > a for a, b in zip(FakeLandmarker.timestamps, FakeLandmarker.timestamps[1:])
                    ))
                    # Every frame was resized to 640x480 before detection.
                    self.assertTrue(all(f.shape == (480, 640, 3) for f in FakeLandmarker.frames_seen))
                finally:
                    session.close()
            self.assertTrue(FakeLandmarker.instances[0].closed)   # landmarker released
            self.assertFalse(session.capture.isOpened())           # capture released
            self.assertFalse(alarm.active)                          # audio stopped

    def test_yawn_triggers_alert_and_alarm(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 120 frames: 20 calm (baseline) then 100 with a wide-open mouth (~3.3 s).
            path = write_video(Path(tmp) / "yawn.avi", [gray_frame() for _ in range(120)], fps=30.0)
            script = [(0.32, 0.05, 0.40)] * 20 + [(0.32, 0.72, 0.40)] * 100
            FakeLandmarker.reset(script, delay=0.003)
            beeps: list[float] = []
            alarm = make_recording_alarm(beeps)
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(Config(), video_path=str(path), alarm=alarm)
                try:
                    run_session(session)
                    self.assertIsNotNone(session.last_state)
                    self.assertTrue(session.last_state.alarm)
                    self.assertIn("yawning", " ".join(session.last_state.reasons))
                    self.assertEqual(session.alarm_episodes, 1)
                    self.assertGreaterEqual(len(beeps), 1)
                finally:
                    session.close()

    def test_face_loss_stops_alarm_and_releases_hold(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1 + 70 + 32 + 15 = 118 frames at 30 fps.
            path = write_video(Path(tmp) / "face_loss.avi", [gray_frame() for _ in range(118)], fps=30.0)
            # 1 calibration frame, 70 frames with closed eyes (microsleep alarm
            # after 2 s), 32 frames (~1.1 s) with no face so the short PERCLOS
            # window empties, then 15 calm open-eyed frames.
            script = (
                [(0.32, 0.05, 0.40)]
                + [(0.10, 0.05, 0.40)] * 70
                + [None] * 32
                + [(0.32, 0.05, 0.40)] * 15
            )
            FakeLandmarker.reset(script, delay=0.003)
            cfg = Config(
                calibration_frames=1, perclos_window=0.6, perclos_min_seconds=0.3,
                alarm_hold_seconds=5.0, microsleep_seconds=2.0, max_sample_gap=0.75,
            )
            beeps: list[float] = []
            alarm = make_recording_alarm(beeps)
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(cfg, video_path=str(path), alarm=alarm)
                try:
                    saw_alarm = False
                    checked_face_loss = False
                    while True:
                        ok, frame, timestamp = session.read_frame()
                        if not ok:
                            break
                        state = session.process_frame(frame, timestamp)
                        if state is not None and state.alarm:
                            saw_alarm = True
                        if state is None and not checked_face_loss:
                            # Face lost: beeps and voice must stop at once.
                            self.assertTrue(saw_alarm)
                            self.assertFalse(alarm.active)
                            checked_face_loss = True
                    self.assertTrue(saw_alarm)
                    self.assertTrue(checked_face_loss)
                    self.assertEqual(session.frames_processed, 118)
                    self.assertEqual(session.face_frames, 86)
                    self.assertEqual(session.alarm_episodes, 1)   # hold was cleared, not re-triggered
                    self.assertIsNotNone(session.last_state)
                    self.assertFalse(session.last_state.alarm)
                    self.assertFalse(alarm.active)
                    self.assertGreaterEqual(len(beeps), 1)
                finally:
                    session.close()

    def test_webcam_session_mirrors_and_resizes_live_frames(self):
        source = gray_frame(0, width=320, height=240)
        source[:, :160] = 255                                # bright left half
        for mirror in (True, False):
            FakeLandmarker.reset([])
            capture = FakeCapture([source])
            beeps: list[float] = []
            alarm = make_recording_alarm(beeps)
            with mock.patch("drowsiness.app.open_capture", return_value=(capture, True, 30.0)), \
                    mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(Config(mirror=mirror), alarm=alarm)
                try:
                    ok, frame, timestamp = session.read_frame()
                    self.assertTrue(ok)
                    self.assertEqual(frame.shape, (480, 640, 3))
                    self.assertGreater(timestamp, 1_000.0)   # live wall-clock timestamp
                    left = float(frame[:, :100].mean())
                    right = float(frame[:, 540:].mean())
                    if mirror:
                        self.assertLess(left, 10.0)           # flipped: bright half is now right
                        self.assertGreater(right, 245.0)
                    else:
                        self.assertGreater(left, 245.0)
                        self.assertLess(right, 10.0)
                finally:
                    session.close()
            self.assertTrue(capture.released)
            self.assertTrue(FakeLandmarker.instances[0].closed)

    def test_uploaded_video_is_not_mirrored(self):
        frame = gray_frame(0)
        frame[:, :320] = 255                                 # bright left half
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "asym.avi", [frame.copy() for _ in range(2)], fps=30.0)
            FakeLandmarker.reset([])
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(Config(mirror=True), video_path=str(path),
                                           alarm=make_recording_alarm([]))
                try:
                    ok, first, timestamp = session.read_frame()
                    self.assertTrue(ok)
                    self.assertEqual(timestamp, 0.0)          # video timeline starts at zero
                    self.assertEqual(first.shape, (480, 640, 3))
                    self.assertGreater(float(first[:, :100].mean()), 245.0)
                    self.assertLess(float(first[:, 540:].mean()), 10.0)
                finally:
                    session.close()

    def test_landmark_tick_marks_are_drawn_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "black.avi", [colour_frame((0, 0, 0))], fps=30.0)
            for show in (False, True):
                FakeLandmarker.reset([(0.32, 0.05, 0.40)])
                with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                    session = DetectionSession(
                        Config(show_landmarks=show), video_path=str(path),
                        alarm=make_recording_alarm([]),
                    )
                    try:
                        ok, frame, timestamp = session.read_frame()
                        self.assertTrue(ok)
                        before = frame.copy()
                        self.assertIsNotNone(session.process_frame(frame, timestamp))
                        if show:
                            changed = np.any(frame != before, axis=2)
                            self.assertGreater(int(changed.sum()), 50)
                            pixels = frame[changed].astype(np.int16)
                            # Tick marks are bright-green dots over the face.
                            self.assertGreater(float(pixels[:, 1].mean()), 100.0)
                            self.assertLess(float(pixels[:, 0].mean()), 60.0)
                            self.assertLess(float(pixels[:, 2].mean()), 60.0)
                            # The nose tip (used in the head-pose calculation) is drawn green.
                            nx, ny = landmark_pixel(NOSE_TIP)
                            self.assertGreater(int(frame[ny, nx, 1]), 200)
                            self.assertLess(int(frame[ny, nx, 0]), 30)
                            self.assertLess(int(frame[ny, nx, 2]), 30)
                            # Unused landmarks (filled at the face centre) are not drawn.
                            self.assertEqual(tuple(int(v) for v in frame[200, 320]), (0, 0, 0))
                        else:
                            np.testing.assert_array_equal(frame, before)
                    finally:
                        session.close()

    def test_only_metric_landmarks_are_drawn(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        landmarks = np.zeros((478, 3), dtype=np.float32)
        # Lay all 478 landmarks out on a widely spaced grid so every dot is isolated.
        for index in range(478):
            row, col = divmod(index, 22)
            landmarks[index, 0] = (10 + col * 25) / 640.0
            landmarks[index, 1] = (10 + row * 20) / 480.0
        draw_landmark_ticks(frame, landmarks)
        used = set(USED_LANDMARKS)
        self.assertEqual(len(USED_LANDMARKS), 18)
        for index in range(478):
            x = int(np.rint(landmarks[index, 0] * 640))
            y = int(np.rint(landmarks[index, 1] * 480))
            green = int(frame[y, x, 1])
            if index in used:
                self.assertGreater(green, 200, f"used landmark {index} was not drawn")
            else:
                self.assertEqual(green, 0, f"unused landmark {index} should not be drawn")

    def test_show_landmarks_can_be_toggled_during_a_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "black.avi", [colour_frame((0, 0, 0))] * 3, fps=30.0)
            FakeLandmarker.reset([(0.32, 0.05, 0.40)] * 3)
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(
                    Config(show_landmarks=False), video_path=str(path),
                    alarm=make_recording_alarm([]),
                )
                try:
                    for show in (False, True, False):
                        session.show_landmarks = show
                        ok, frame, timestamp = session.read_frame()
                        self.assertTrue(ok)
                        before = frame.copy()
                        self.assertIsNotNone(session.process_frame(frame, timestamp))
                        if show:
                            self.assertGreater(int(np.any(frame != before, axis=2).sum()), 50)
                        else:
                            np.testing.assert_array_equal(frame, before)
                finally:
                    session.close()

    def test_landmark_tick_marks_turn_red_while_alarm_is_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = [colour_frame((0, 0, 0))] * 126
            path = write_video(Path(tmp) / "microsleep.avi", frames, fps=30.0)
            # 1 open frame, then eyes shut long enough to alarm, then open again
            # long enough for the alarm and its hold to clear.
            script = (
                [(0.32, 0.05, 0.40)]
                + [(0.10, 0.05, 0.40)] * 70
                + [(0.32, 0.05, 0.40)] * 55
            )
            FakeLandmarker.reset(script)
            cfg = Config(
                show_landmarks=True, calibration_frames=1, microsleep_seconds=2.0
            )
            alarm_red = None
            alarm_cleared_green = None
            nose_x, nose_y = landmark_pixel(NOSE_TIP)
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(
                    cfg, video_path=str(path), alarm=make_recording_alarm([])
                )
                try:
                    while True:
                        ok, frame, timestamp = session.read_frame()
                        if not ok:
                            break
                        state = session.process_frame(frame, timestamp)
                        pixel = tuple(int(v) for v in frame[nose_y, nose_x])   # B, G, R
                        if state.alarm and alarm_red is None:
                            alarm_red = pixel
                        elif alarm_red is not None and not state.alarm:
                            alarm_cleared_green = pixel
                            break
                finally:
                    session.close()
            self.assertIsNotNone(alarm_red)
            blue, green, red = alarm_red
            self.assertGreater(red, 200)                      # red while the alarm is active
            self.assertLess(green, 30)
            self.assertLess(blue, 30)
            self.assertIsNotNone(alarm_cleared_green)
            blue, green, red = alarm_cleared_green
            self.assertGreater(green, 200)                    # green again once it clears
            self.assertLess(red, 30)
            self.assertLess(blue, 30)

    def test_default_alarm_uses_speech_settings_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "one.avi", [gray_frame()], fps=30.0)
            FakeLandmarker.reset([])
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                cfg = Config(
                    alarm_speech=True,
                    alarm_speech_text="Wake up and rest.",
                    alarm_speech_repeat_seconds=4.0,
                )
                session = DetectionSession(cfg, video_path=str(path))
                try:
                    self.assertTrue(session.alarm.enabled)
                    self.assertTrue(session.alarm.speech)
                    self.assertEqual(session.alarm.speech_text, "Wake up and rest.")
                    self.assertEqual(session.alarm.speech_repeat_seconds, 4.0)
                finally:
                    session.close()

                quiet = DetectionSession(Config(alarm_speech=False), video_path=str(path))
                try:
                    self.assertTrue(quiet.alarm.enabled)
                    self.assertFalse(quiet.alarm.speech)      # beeps only, no voice
                    self.assertIsNone(quiet.alarm._speaker)
                finally:
                    quiet.close()

    def test_session_initialization_failure_releases_capture_and_alarm(self):
        capture = FakeCapture([gray_frame()])
        alarm = make_recording_alarm([])
        with mock.patch("drowsiness.app.open_capture", return_value=(capture, True, 30.0)), \
                mock.patch("drowsiness.app.FaceLandmarker", side_effect=RuntimeError("model failed")):
            with self.assertRaises(RuntimeError):
                DetectionSession(Config(), alarm=alarm)
        self.assertTrue(capture.released)
        self.assertTrue(alarm._closed)

    def test_close_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_video(Path(tmp) / "one.avi", [gray_frame()], fps=30.0)
            FakeLandmarker.reset([])
            with mock.patch("drowsiness.app.FaceLandmarker", FakeLandmarker):
                session = DetectionSession(Config(), video_path=str(path),
                                           alarm=make_recording_alarm([]))
                session.close()
                session.close()
            self.assertTrue(FakeLandmarker.instances[0].closed)
            self.assertFalse(session.capture.isOpened())

    @unittest.skipUnless(MODEL_PATH.is_file() and FACE_IMAGE.is_file(),
                         "Face Landmarker model or test face image is not available")
    def test_real_model_on_generated_face_clip(self):
        face = cv2.imread(str(FACE_IMAGE))
        self.assertIsNotNone(face)
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for _ in range(12):
                frame = np.full((480, 640, 3), 90, dtype=np.uint8)
                frame[80:400, 160:480] = face
                frames.append(frame)
            path = write_video(Path(tmp) / "face_clip.avi", frames, fps=10.0)

            states = []
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                session = DetectionSession(Config(), video_path=str(path),
                                           alarm=make_recording_alarm([]))
                try:
                    states = [s for s in run_session(session) if s is not None]
                    self.assertEqual(session.frames_processed, 12)
                    self.assertGreaterEqual(session.face_frames, 10)   # real face found in most frames
                    self.assertEqual(session.alarm_episodes, 0)
                finally:
                    session.close()
            self.assertTrue(states)
            self.assertTrue(all(not state.alarm for state in states))  # open-eyed portrait is alert
            self.assertEqual(err.getvalue().strip(), "")         # native INFO logs are suppressed


class FakeSession:
    """Records what the frontend does with a session, without a camera."""

    def __init__(self, frames: list[np.ndarray], *, is_live: bool = True,
                 source_fps: float = 30.0, video_path: str | None = None,
                 states: list | None = None, show_landmarks: bool = False):
        self.frames = frames
        self.is_live = is_live
        self.source_fps = source_fps
        self.video_path = video_path
        self.states = list(states) if states is not None else []
        self.show_landmarks = show_landmarks
        self.index = 0
        self.processed: list[tuple[float, np.ndarray]] = []
        self.closed = False

    def read_frame(self):
        if self.closed or self.index >= len(self.frames):
            return False, None, 0.0
        frame = self.frames[self.index]
        timestamp = (self.index + 1) * 0.01 if self.is_live else self.index / self.source_fps
        self.index += 1
        return True, frame, timestamp

    def process_frame(self, frame, timestamp):
        index = len(self.processed)
        self.processed.append((timestamp, frame.copy()))
        return self.states[index] if index < len(self.states) else None

    def close(self):
        self.closed = True


class FrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # One hidden Tk root is shared by the whole class: repeatedly creating
        # and destroying roots in one process makes Tk print a harmless
        # ``ttk::ThemeChanged`` teardown warning to stderr.
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk is not available: {exc}")
        cls.root.withdraw()                                  # keep test windows hidden

    @classmethod
    def tearDownClass(cls):
        try:
            cls.root.update()
            cls.root.destroy()
        except tk.TclError:
            pass

    def setUp(self):
        self.cfg = Config()
        self.frontend = DrowsinessFrontend(self.root, self.cfg)

    def tearDown(self):
        # Keep the shared root alive: stop the run and remove the widgets the
        # frontend built for this test (the close path itself is covered by
        # ``test_closing_the_window_stops_the_running_session``).
        self.frontend._teardown_session()
        self.frontend._photo = None
        for child in self.root.winfo_children():
            child.destroy()
        self.root.update_idletasks()

    def pump(self, predicate, timeout: float = 2.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            self.root.update()
            if predicate():
                return True
            time.sleep(0.002)
        self.root.update()
        return bool(predicate())

    def test_home_screen_has_only_upload_and_webcam_options(self):
        self.assertEqual(self.frontend.page, "home")
        buttons, checkboxes = [], []

        def collect(widget):
            for child in widget.winfo_children():
                if isinstance(child, tk.Button):
                    buttons.append(child)
                elif isinstance(child, tk.Checkbutton):
                    checkboxes.append(child)
                collect(child)

        collect(self.frontend.home)
        self.assertEqual([b.cget("text") for b in buttons], ["Upload Video", "Connect Webcam"])
        # The tick-mark option is not on the home screen; it appears on the player.
        self.assertEqual(checkboxes, [])
        self.assertEqual(self.frontend.landmarks_tick.cget("text"), "Show tick marks on face")
        self.assertTrue(str(self.frontend.landmarks_tick).startswith(str(self.frontend.player) + "."))
        self.assertFalse(self.frontend.show_landmarks_var.get())
        self.assertIsNone(self.frontend.session)
        self.assertEqual(self.frontend.home_status.cget("text"), "")

    def test_tick_box_toggles_tick_marks_live_during_a_run(self):
        fake = FakeSession([colour_frame((0, 0, 255))] * 20, is_live=True)
        with mock.patch("drowsiness.frontend.DetectionSession", return_value=fake) as cls:
            self.frontend.connect_webcam()
            self.assertEqual(self.frontend.page, "player")
            self.assertFalse(cls.call_args.args[0].show_landmarks)   # unticked by default
            self.assertFalse(fake.show_landmarks)
            self.frontend.landmarks_tick.invoke()            # switch on during the webcam run
            self.assertTrue(self.frontend.show_landmarks_var.get())
            self.assertTrue(fake.show_landmarks)
            self.frontend.landmarks_tick.invoke()            # switch off again, still running
            self.assertFalse(fake.show_landmarks)
            self.frontend.landmarks_tick.invoke()            # leave it on for the next run
            self.frontend.stop()
            self.assertTrue(fake.closed)
            self.assertTrue(self.frontend.show_landmarks_var.get())

            second = FakeSession([colour_frame((0, 0, 255))] * 20, is_live=True)
            with mock.patch("drowsiness.frontend.DetectionSession", return_value=second) as cls2:
                self.frontend.connect_webcam()
                self.assertTrue(cls2.call_args.args[0].show_landmarks)
                self.assertEqual(cls2.call_args.args[0].ear_threshold, self.cfg.ear_threshold)
                self.assertFalse(self.cfg.show_landmarks)     # base config is left untouched
                self.assertTrue(second.show_landmarks)
                self.frontend.stop()
        self.assertTrue(second.closed)

    def test_red_alert_banner_shows_and_hides_with_the_alarm(self):
        alarm = DriverState(alarm=True, reasons=("eyes closed 2.0s",))
        hold = DriverState(alarm=True, reasons=())
        clear = DriverState(alarm=False, reasons=())
        # 5 fps video keeps each frame up for ~200 ms, so the test can watch the
        # banner appear, stay through the alarm hold and clear while still playing.
        fake = FakeSession(
            [colour_frame((0, 0, 255))] * 100, is_live=False, source_fps=5.0,
            states=[alarm, hold, clear],
        )
        box, text_item = self.frontend._alert_box, self.frontend._alert_text

        def box_state():
            return self.frontend.canvas.itemcget(box, "state")

        def text_state():
            return self.frontend.canvas.itemcget(text_item, "state")

        def banner_text():
            return self.frontend.canvas.itemcget(text_item, "text")

        self.assertEqual(box_state(), "hidden")
        with mock.patch("drowsiness.frontend.DetectionSession", return_value=fake):
            self.frontend.start("drive.mp4")
            # Frame 1 (synchronous): alarm -> red banner over the video.
            self.assertEqual(self.frontend.page, "player")
            self.assertEqual(box_state(), "normal")
            self.assertEqual(text_state(), "normal")
            self.assertIn("DROWSINESS DETECTED", banner_text())
            self.assertIn("eyes closed 2.0s", banner_text())
            # Frame 2 (alarm hold, reasons now empty): banner keeps the last reason.
            self.assertTrue(self.pump(lambda: len(fake.processed) >= 2))
            self.assertEqual(self.frontend.page, "player")
            self.assertEqual(box_state(), "normal")
            self.assertIn("eyes closed 2.0s", banner_text())
            # Frame 3 (alarm cleared): banner disappears while the video continues.
            self.assertTrue(self.pump(lambda: box_state() == "hidden"))
            self.assertEqual(text_state(), "hidden")
            self.assertEqual(self.frontend.page, "player")
            self.frontend.stop()
        self.assertEqual(box_state(), "hidden")
        self.assertEqual(self.frontend.page, "home")

    def test_connect_webcam_shows_plain_frames_and_returns_home_when_done(self):
        red = colour_frame((0, 0, 255))                      # BGR pure red
        fake = FakeSession([red, colour_frame((255, 0, 0))], is_live=True)
        with mock.patch("drowsiness.frontend.DetectionSession", return_value=fake) as cls:
            self.frontend.connect_webcam()
            self.assertEqual(cls.call_args.args[0], self.cfg)
            self.assertFalse(cls.call_args.args[0].show_landmarks)
            self.assertIsNone(cls.call_args.kwargs["video_path"])
            self.assertEqual(self.frontend.page, "player")
            self.assertIs(self.frontend.session, fake)
            self.assertEqual(self.frontend.player_header.cget("text"), "Webcam")
            self.assertEqual(len(fake.processed), 1)         # first frame processed immediately
            # The frame is displayed untouched: no landmarks, no dashboard.
            self.assertIsNotNone(self.frontend._photo)
            for xy in ((10, 10), (320, 240), (630, 470)):
                self.assertEqual(self.frontend._photo.get(*xy), (255, 0, 0))
            self.assertTrue(self.pump(lambda: self.frontend.page == "home"))
        self.assertEqual(len(fake.processed), 2)
        self.assertTrue(fake.closed)
        self.assertIsNone(self.frontend.session)
        self.assertIn("Webcam", self.frontend.home_status.cget("text"))

    def test_upload_video_uses_chosen_file_and_finishes_home(self):
        fake = FakeSession(
            [colour_frame((0, 255, 0))], is_live=False, source_fps=200.0, video_path="drive.mp4"
        )
        with mock.patch("drowsiness.frontend.filedialog.askopenfilename",
                        return_value=r"C:\videos\drive.mp4") as ask, \
                mock.patch("drowsiness.frontend.DetectionSession", return_value=fake) as cls:
            self.frontend.choose_video()
            ask.assert_called_once()
            self.assertEqual(cls.call_args.args[0], self.cfg)
            self.assertEqual(cls.call_args.kwargs["video_path"], r"C:\videos\drive.mp4")
            self.assertEqual(self.frontend.page, "player")
            self.assertIn("drive.mp4", self.frontend.player_header.cget("text"))
            self.assertTrue(self.pump(lambda: self.frontend.page == "home"))
        self.assertEqual(len(fake.processed), 1)
        self.assertTrue(fake.closed)
        self.assertEqual(self.frontend.home_status.cget("text"), "Video finished.")

    def test_cancelled_upload_stays_home_without_starting_a_session(self):
        with mock.patch("drowsiness.frontend.filedialog.askopenfilename", return_value=""), \
                mock.patch("drowsiness.frontend.DetectionSession") as cls:
            self.frontend.choose_video()
        cls.assert_not_called()
        self.assertEqual(self.frontend.page, "home")
        self.assertIsNone(self.frontend.session)

    def test_stop_ends_the_run_and_no_more_frames_are_processed(self):
        fake = FakeSession([colour_frame((0, 0, 255))] * 200, is_live=True)
        with mock.patch("drowsiness.frontend.DetectionSession", return_value=fake):
            self.frontend.connect_webcam()
            self.assertEqual(self.frontend.page, "player")
            self.assertTrue(self.pump(lambda: len(fake.processed) >= 3))
            self.frontend.stop()
        self.assertEqual(self.frontend.page, "home")
        self.assertTrue(fake.closed)
        self.assertIsNone(self.frontend.session)
        self.assertEqual(self.frontend.home_status.cget("text"), "Stopped.")
        stopped_at = len(fake.processed)
        deadline = time.perf_counter() + 0.08
        while time.perf_counter() < deadline:
            self.root.update()
            time.sleep(0.004)
        self.assertEqual(len(fake.processed), stopped_at)

    def test_closing_the_window_stops_the_running_session(self):
        fake = FakeSession([colour_frame((0, 0, 255))] * 100, is_live=True)
        with mock.patch("drowsiness.frontend.DetectionSession", return_value=fake), \
                mock.patch.object(self.root, "destroy") as destroy:
            self.frontend.connect_webcam()
            self.assertIs(self.frontend.session, fake)
            self.frontend.close()
            destroy.assert_called_once_with()                 # the Tk window is destroyed
        self.assertTrue(fake.closed)
        self.assertIsNone(self.frontend.session)

    def test_start_error_shows_message_and_stays_home(self):
        with mock.patch("drowsiness.frontend.DetectionSession",
                        side_effect=RuntimeError("Could not open webcam 0.")), \
                mock.patch("drowsiness.frontend.messagebox.showerror") as error:
            self.frontend.connect_webcam()
        error.assert_called_once()
        self.assertIn("Could not open webcam 0.", error.call_args.args[1])
        self.assertEqual(self.frontend.page, "home")
        self.assertIsNone(self.frontend.session)

    def test_frame_error_shows_message_and_returns_home(self):
        fake = FakeSession([colour_frame((0, 0, 255))], is_live=True)
        with mock.patch("drowsiness.frontend.DetectionSession", return_value=fake), \
                mock.patch.object(fake, "process_frame", side_effect=RuntimeError("decode error")), \
                mock.patch("drowsiness.frontend.messagebox.showerror") as error:
            self.frontend.connect_webcam()
        error.assert_called_once()
        self.assertIn("decode error", error.call_args.args[1])
        self.assertTrue(fake.closed)
        self.assertIsNone(self.frontend.session)
        self.assertEqual(self.frontend.page, "home")


if __name__ == "__main__":
    unittest.main()
