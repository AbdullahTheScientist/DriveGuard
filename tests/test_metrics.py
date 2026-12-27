"""Unit tests for facial geometry and temporal drowsiness metrics."""
from __future__ import annotations

import unittest

import numpy as np

from drowsiness.metrics import (
    CHIN,
    LEFT_EYE,
    RIGHT_EYE,
    RIGHT_EYE_OUTER,
    USED_LANDMARKS,
    MetricsTracker,
    compute_raw_metrics,
    eye_aspect_ratio,
    head_down_ratio,
    mouth_aspect_ratio,
)
from tests.helpers import make_cfg, make_landmarks


class UsedLandmarkTests(unittest.TestCase):
    def test_used_landmarks_cover_exactly_the_metric_points(self):
        expected = {
            33, 160, 158, 133, 153, 144,      # right eye
            362, 385, 387, 263, 373, 380,     # left eye
            13, 14, 78, 308,                  # mouth
            1, 152,                           # nose tip, chin
        }
        self.assertEqual(len(USED_LANDMARKS), 18)
        self.assertEqual(set(USED_LANDMARKS), expected)
        self.assertEqual(len(set(USED_LANDMARKS)), len(USED_LANDMARKS))


class GeometryTests(unittest.TestCase):
    def test_eye_aspect_ratio_matches_construction(self):
        for ear in (0.10, 0.21, 0.30, 0.45):
            pts = make_landmarks(ear=ear)
            self.assertAlmostEqual(eye_aspect_ratio(pts, RIGHT_EYE), ear, places=5)
            self.assertAlmostEqual(eye_aspect_ratio(pts, LEFT_EYE), ear, places=5)

    def test_eyes_are_measured_separately_and_averaged(self):
        pts = make_landmarks(ear_left=0.32, ear_right=0.12)
        self.assertAlmostEqual(eye_aspect_ratio(pts, LEFT_EYE), 0.32, places=5)
        self.assertAlmostEqual(eye_aspect_ratio(pts, RIGHT_EYE), 0.12, places=5)
        self.assertAlmostEqual(compute_raw_metrics(pts).ear, 0.22, places=5)

    def test_closed_eye_has_smaller_ear_than_open_eye(self):
        self.assertLess(eye_aspect_ratio(make_landmarks(ear=0.08)), eye_aspect_ratio(make_landmarks(ear=0.32)))

    def test_degenerate_eye_returns_zero(self):
        pts = make_landmarks()
        pts[list(RIGHT_EYE)] = 0.0
        self.assertEqual(eye_aspect_ratio(pts, RIGHT_EYE), 0.0)

    def test_mouth_aspect_ratio_matches_construction(self):
        for mar in (0.03, 0.20, 0.55, 0.90):
            self.assertAlmostEqual(mouth_aspect_ratio(make_landmarks(mar=mar)), mar, places=5)

    def test_mouth_aspect_ratio_degenerate_returns_zero(self):
        pts = make_landmarks()
        pts[[78, 308]] = 0.0
        self.assertEqual(mouth_aspect_ratio(pts), 0.0)

    def test_head_down_ratio_matches_construction(self):
        for ratio in (0.30, 0.40, 0.50):
            self.assertAlmostEqual(head_down_ratio(make_landmarks(head_ratio=ratio)), ratio, places=5)

    def test_head_down_ratio_grows_when_nose_moves_down(self):
        neutral = head_down_ratio(make_landmarks(head_ratio=0.40))
        nodding = head_down_ratio(make_landmarks(head_ratio=0.46))
        self.assertGreater(nodding, neutral)
        self.assertAlmostEqual(nodding - neutral, 0.06, places=5)

    def test_head_down_ratio_invariant_to_scale_and_translation(self):
        base = head_down_ratio(make_landmarks(head_ratio=0.42))
        scaled = make_landmarks(head_ratio=0.42, scale=1.8, center=(450.0, 120.0))
        self.assertAlmostEqual(head_down_ratio(scaled), base, places=5)

    def test_head_down_ratio_invariant_to_in_plane_roll(self):
        base = head_down_ratio(make_landmarks(head_ratio=0.42))
        angle = np.deg2rad(20.0)
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        pivot = np.array([270.0, 200.0])                      # eye-line midpoint
        rolled = (make_landmarks(head_ratio=0.42) - pivot) @ rotation.T + pivot
        self.assertAlmostEqual(head_down_ratio(rolled), base, places=5)

    def test_head_down_ratio_degenerate_returns_zero(self):
        pts = make_landmarks()
        pts[CHIN] = pts[RIGHT_EYE_OUTER]                      # zero face height
        self.assertEqual(head_down_ratio(pts), 0.0)

    def test_compute_raw_metrics(self):
        pts = make_landmarks(ear_left=0.30, ear_right=0.20, mar=0.40, head_ratio=0.50)
        raw = compute_raw_metrics(pts)
        self.assertAlmostEqual(raw.ear, 0.25, places=5)
        self.assertAlmostEqual(raw.mar, 0.40, places=5)
        self.assertAlmostEqual(raw.head_ratio, 0.50, places=5)


class TrackerCalibrationTests(unittest.TestCase):
    def test_head_pose_calibration_uses_median_of_first_frames(self):
        cfg = make_cfg(calibration_frames=5, nod_delta=0.06)
        tracker = MetricsTracker(cfg)
        ratios = [0.40, 0.41, 0.40, 0.90, 0.42]               # 0.90 is an outlier
        for i, ratio in enumerate(ratios):
            m = tracker.update(0.32, 0.05, ratio, i / 30.0)
            if i < 4:
                self.assertTrue(m.calibrating)
                self.assertIsNone(m.head_baseline)
                self.assertAlmostEqual(m.calibration_progress, (i + 1) / 5, places=6)
                self.assertFalse(m.nod_active)
                self.assertEqual(m.head_deviation, 0.0)
        # Baseline is ready on the 5th frame: median([0.40, 0.41, 0.40, 0.90, 0.42]).
        self.assertAlmostEqual(tracker.head_baseline, 0.41, places=6)
        m = tracker.update(0.32, 0.05, 0.50, 5 / 30.0)
        self.assertFalse(m.calibrating)
        self.assertAlmostEqual(m.calibration_progress, 1.0)
        self.assertAlmostEqual(m.head_baseline, 0.41, places=6)
        self.assertAlmostEqual(m.head_deviation, 0.09, places=6)
        self.assertTrue(m.nod_active)


class TrackerEyeTests(unittest.TestCase):
    def test_eye_closure_timer_and_microsleep(self):
        cfg = make_cfg(ear_threshold=0.21, microsleep_seconds=1.5, calibration_frames=1)
        tracker = MetricsTracker(cfg)
        tracker.update(0.32, 0.05, 0.40, 0.0)                 # calibration frame

        times = [0.1, 0.5, 1.0, 1.4, 1.6, 1.7]
        expected = [0.0, 0.4, 0.9, 1.3, 1.5, 1.6]
        for ts, exp in zip(times, expected):
            m = tracker.update(0.10, 0.05, 0.40, ts)
            self.assertTrue(m.eyes_closed)
            self.assertAlmostEqual(m.closure_seconds, exp, places=6)
            self.assertEqual(m.microsleep, exp >= 1.5)

        reopened = tracker.update(0.32, 0.05, 0.40, 1.8)
        self.assertFalse(reopened.eyes_closed)
        self.assertEqual(reopened.closure_seconds, 0.0)
        self.assertFalse(reopened.microsleep)

        # A normal blink stays far below the microsleep threshold.
        tracker.update(0.15, 0.05, 0.40, 2.0)
        blink = tracker.update(0.15, 0.05, 0.40, 2.3)
        self.assertAlmostEqual(blink.closure_seconds, 0.3, places=6)
        self.assertFalse(blink.microsleep)

    def test_ear_equal_to_threshold_counts_as_open(self):
        cfg = make_cfg(ear_threshold=0.21, calibration_frames=1)
        tracker = MetricsTracker(cfg)
        m = tracker.update(0.21, 0.05, 0.40, 0.0)
        self.assertFalse(m.eyes_closed)

    def test_long_gap_restarts_continuous_timers_but_keeps_perclos_samples(self):
        cfg = make_cfg(max_sample_gap=0.75, microsleep_seconds=1.5, calibration_frames=1)
        tracker = MetricsTracker(cfg)
        tracker.update(0.32, 0.05, 0.40, 0.0)                 # open (calibration)
        tracker.update(0.10, 0.05, 0.40, 0.2)                 # closed
        m = tracker.update(0.10, 0.05, 0.40, 1.2)             # 1.0 s gap > 0.75 s
        self.assertTrue(m.eyes_closed)
        self.assertEqual(m.closure_seconds, 0.0)              # timer restarted
        self.assertFalse(m.microsleep)
        self.assertAlmostEqual(m.perclos, 2.0 / 3.0, places=6)  # old samples kept


class TrackerPerclosTests(unittest.TestCase):
    def test_perclos_is_rolling_fraction_of_closed_samples(self):
        cfg = make_cfg(perclos_window=10.0, perclos_min_seconds=2.0, calibration_frames=1)
        tracker = MetricsTracker(cfg)
        results = []
        for t in range(10):                                   # t = 0..9, 1 sample/s
            ear = 0.10 if t <= 4 else 0.32                    # closed at t=0..4, open after
            results.append(tracker.update(ear, 0.05, 0.40, float(t)))

        self.assertFalse(results[0].perclos_ready)            # only 1 sample
        self.assertFalse(results[1].perclos_ready)            # 1 s of history
        self.assertTrue(results[2].perclos_ready)             # 2 s of history
        self.assertAlmostEqual(results[2].perclos, 1.0, places=6)
        last = results[9]
        self.assertAlmostEqual(last.perclos, 0.5, places=6)   # 5 of 10 samples
        self.assertTrue(last.perclos_ready)

        m = tracker.update(0.32, 0.05, 0.40, 10.0)            # prunes t=0 (cutoff=0)
        self.assertAlmostEqual(m.perclos, 0.4, places=6)      # 4 of 10 samples (t=1..10)

        m = tracker.update(0.32, 0.05, 0.40, 15.0)            # prunes t<=5
        self.assertAlmostEqual(m.perclos, 0.0, places=6)

    def test_perclos_never_exceeds_one_and_no_samples_means_zero(self):
        cfg = make_cfg(perclos_window=5.0, perclos_min_seconds=1.0, calibration_frames=1)
        tracker = MetricsTracker(cfg)
        for i in range(12):
            m = tracker.update(0.05, 0.05, 0.40, i * 0.1)
            self.assertGreaterEqual(m.perclos, 0.0)
            self.assertLessEqual(m.perclos, 1.0)
        self.assertAlmostEqual(m.perclos, 1.0, places=6)


class TrackerMouthAndHeadTests(unittest.TestCase):
    def test_yawn_timer_needs_sustained_mouth_opening(self):
        cfg = make_cfg(mar_threshold=0.55, yawn_seconds=0.8, calibration_frames=1, max_sample_gap=1.0)
        tracker = MetricsTracker(cfg)
        tracker.update(0.32, 0.05, 0.40, 0.0)

        below = tracker.update(0.32, 0.50, 0.40, 0.5)         # just under threshold
        self.assertFalse(below.mouth_open)
        self.assertEqual(below.mouth_open_seconds, 0.0)
        self.assertFalse(below.yawning)

        m = tracker.update(0.32, 0.60, 0.40, 0.6)             # mouth opens: timer starts at 0
        self.assertTrue(m.mouth_open)
        self.assertAlmostEqual(m.mouth_open_seconds, 0.0, places=6)
        self.assertFalse(m.yawning)

        m = tracker.update(0.32, 0.65, 0.40, 1.0)
        self.assertAlmostEqual(m.mouth_open_seconds, 0.4, places=6)
        self.assertFalse(m.yawning)

        m = tracker.update(0.32, 0.70, 0.40, 1.4)
        self.assertAlmostEqual(m.mouth_open_seconds, 0.8, places=6)
        self.assertTrue(m.yawning)

        closed = tracker.update(0.32, 0.40, 0.40, 1.5)
        self.assertFalse(closed.mouth_open)
        self.assertEqual(closed.mouth_open_seconds, 0.0)
        self.assertFalse(closed.yawning)

    def test_head_nod_timer_and_deviation(self):
        cfg = make_cfg(calibration_frames=2, nod_delta=0.06, nod_seconds=0.5, max_sample_gap=1.0)
        tracker = MetricsTracker(cfg)
        tracker.update(0.32, 0.05, 0.40, 0.0)                 # calibration
        tracker.update(0.32, 0.05, 0.40, 0.1)                 # baseline = 0.40

        m = tracker.update(0.32, 0.05, 0.47, 0.2)             # +0.07 > 0.06
        self.assertTrue(m.nod_active)
        self.assertAlmostEqual(m.head_deviation, 0.07, places=6)
        self.assertAlmostEqual(m.head_down_seconds, 0.0, places=6)
        self.assertFalse(m.nodding)

        m = tracker.update(0.32, 0.05, 0.47, 0.5)
        self.assertAlmostEqual(m.head_down_seconds, 0.3, places=6)
        self.assertFalse(m.nodding)

        m = tracker.update(0.32, 0.05, 0.47, 0.7)
        self.assertAlmostEqual(m.head_down_seconds, 0.5, places=6)
        self.assertTrue(m.nodding)

        # Small dip within the tolerance band is not a nod.
        m = tracker.update(0.32, 0.05, 0.45, 0.8)             # +0.05 <= 0.06
        self.assertFalse(m.nod_active)
        self.assertEqual(m.head_down_seconds, 0.0)
        self.assertFalse(m.nodding)
        self.assertAlmostEqual(m.head_deviation, 0.05, places=6)

        # Looking slightly up gives a negative deviation.
        m = tracker.update(0.32, 0.05, 0.37, 0.9)             # looking slightly up
        self.assertFalse(m.nod_active)
        self.assertAlmostEqual(m.head_deviation, -0.03, places=6)


class TrackerPerclosReadyTests(unittest.TestCase):
    def test_perclos_is_raw_until_min_history_is_reached(self):
        # A blink in the first frames reads as 100 % raw PERCLOS, but the rule
        # must not treat it as drowsiness before 2 s of history exist.
        cfg = make_cfg(
            perclos_window=10.0, perclos_min_seconds=2.0, calibration_frames=1,
            ear_threshold=0.21, max_sample_gap=5.0,
        )
        tracker = MetricsTracker(cfg)
        first = tracker.update(0.10, 0.05, 0.40, 0.0)         # single blink frame
        self.assertFalse(first.perclos_ready)
        self.assertEqual(first.perclos, 1.0)

        for t in (0.1, 0.2, 0.3, 0.4):                        # eyes open afterwards
            m = tracker.update(0.32, 0.05, 0.40, t)
            self.assertFalse(m.perclos_ready)
        self.assertLess(m.perclos, 0.3)
        m = tracker.update(0.32, 0.05, 0.40, 2.0)
        self.assertTrue(m.perclos_ready)
        self.assertAlmostEqual(m.perclos, 1.0 / 6.0, places=6)  # 1 closed of 6 samples

    def test_perclos_ready_when_min_seconds_equals_window(self):
        cfg = make_cfg(
            perclos_window=1.0, perclos_min_seconds=1.0, calibration_frames=1,
            ear_threshold=0.21, max_sample_gap=0.75,
        )
        tracker = MetricsTracker(cfg)
        for i in range(31):                                   # 0 .. 1.0 s at 30 fps, eyes open
            m = tracker.update(0.32, 0.05, 0.40, i / 30.0)
            self.assertEqual(m.perclos_ready, i == 30)
        self.assertTrue(m.perclos_ready)
        self.assertEqual(m.perclos, 0.0)
        # A gap longer than the window throws away the old samples and the
        # observation clock: the window has to fill up again.
        m = tracker.update(0.32, 0.05, 0.40, 2.2)             # gap 1.2 s > window 1.0 s
        self.assertFalse(m.perclos_ready)
        self.assertEqual(len(tracker._samples), 1)
        for i in range(1, 31):                                # 30 more frames = 1 s
            m = tracker.update(0.32, 0.05, 0.40, 2.2 + i / 30.0)
        self.assertTrue(m.perclos_ready)


if __name__ == "__main__":
    unittest.main()
