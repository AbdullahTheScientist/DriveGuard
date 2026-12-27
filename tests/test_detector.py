"""Unit tests for the threshold engine: rules, reasons and alarm hold."""
from __future__ import annotations

import unittest

from drowsiness.detector import AlertnessEngine
from tests.helpers import make_cfg


class EngineAlertTests(unittest.TestCase):
    def test_alert_driver_has_no_alarm_and_no_reasons(self):
        engine = AlertnessEngine(make_cfg(calibration_frames=1))
        for i in range(10):
            _, state = engine.process(0.32, 0.05, 0.40, i * 0.1)
        self.assertFalse(state.alarm)
        self.assertEqual(state.reasons, ())

    def test_normal_blink_does_not_alarm(self):
        cfg = make_cfg(
            calibration_frames=1, microsleep_seconds=2.0, max_sample_gap=5.0
        )
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)                 # calibration, eyes open
        engine.process(0.10, 0.05, 0.40, 0.2)                 # eyes close
        _, state = engine.process(0.10, 0.05, 0.40, 0.5)      # 0.3 s: normal blink
        self.assertFalse(state.alarm)
        self.assertEqual(state.reasons, ())
        _, state = engine.process(0.10, 0.05, 0.40, 1.9)      # 1.7 s: still below 2 s
        self.assertFalse(state.alarm)
        self.assertEqual(state.reasons, ())

    def test_perclos_alone_does_not_trigger_the_alarm(self):
        # Alternating 0.5 s closed / 0.5 s open keeps continuous closure short
        # while PERCLOS stays around 50 %, well above the reference threshold.
        cfg = make_cfg(
            calibration_frames=1, perclos_window=10.0, perclos_min_seconds=5.0,
            microsleep_seconds=2.0, max_sample_gap=5.0,
        )
        engine = AlertnessEngine(cfg)
        alarms = set()
        metrics = None
        for i in range(30):
            ear = 0.10 if i % 2 else 0.32
            metrics, state = engine.process(ear, 0.05, 0.40, i * 0.5)
            alarms.add(state.alarm)
        self.assertTrue(metrics.perclos_ready)
        self.assertGreaterEqual(metrics.perclos, 0.30)
        self.assertFalse(metrics.microsleep)
        self.assertEqual(alarms, {False})


class EngineRuleTests(unittest.TestCase):
    def test_eye_closure_alarms_at_two_seconds(self):
        cfg = make_cfg(
            calibration_frames=1, microsleep_seconds=2.0, max_sample_gap=5.0
        )
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)                 # calibration, eyes open
        engine.process(0.10, 0.05, 0.40, 0.5)                 # eyes close, timer starts
        _, state = engine.process(0.10, 0.05, 0.40, 2.4)      # 1.9 s closed: not yet
        self.assertFalse(state.alarm)
        self.assertEqual(state.reasons, ())

        _, state = engine.process(0.10, 0.05, 0.40, 2.5)      # 2.0 s closed: alarm
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ("eyes closed 2.0s",))

    def test_yawn_rule_needs_three_seconds_of_mouth_opening(self):
        cfg = make_cfg(calibration_frames=1, yawn_seconds=3.0, max_sample_gap=5.0)
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)                 # calibration, mouth closed
        _, state = engine.process(0.32, 0.50, 0.40, 0.5)      # below MAR threshold
        self.assertFalse(state.alarm)
        self.assertEqual(state.reasons, ())
        engine.process(0.32, 0.70, 0.40, 1.0)                 # mouth opens, timer starts
        _, state = engine.process(0.32, 0.70, 0.40, 3.9)      # 2.9 s: not yet
        self.assertFalse(state.alarm)
        _, state = engine.process(0.32, 0.70, 0.40, 4.0)      # 3.0 s: yawn alarm
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ("yawning 3.0s",))

    def test_head_nod_rule_uses_calibrated_baseline_and_three_seconds(self):
        cfg = make_cfg(calibration_frames=2, nod_delta=0.06, nod_seconds=3.0, max_sample_gap=5.0)
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.39, 0.0)                 # calibration samples
        engine.process(0.32, 0.05, 0.41, 0.1)                 # baseline = median = 0.40
        engine.process(0.32, 0.05, 0.475, 0.5)                # deviation +0.075 => head-down starts
        _, state = engine.process(0.32, 0.05, 0.475, 3.4)     # 2.9 s down: not yet
        self.assertFalse(state.alarm)
        _, state = engine.process(0.32, 0.05, 0.475, 3.5)     # 3.0 s down: alarm
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ("head down 3.0s",))

    def test_small_head_movement_does_not_trigger_nod_rule(self):
        cfg = make_cfg(calibration_frames=1, nod_delta=0.06, nod_seconds=3.0, max_sample_gap=5.0)
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)
        for t in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
            _, state = engine.process(0.32, 0.05, 0.455, t)   # +0.055 < 0.06
        self.assertFalse(state.alarm)

    def test_multiple_rules_are_all_reported_most_severe_first(self):
        cfg = make_cfg(
            calibration_frames=1, microsleep_seconds=2.0, yawn_seconds=3.0,
            max_sample_gap=5.0,
        )
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)                 # calibration: calm
        engine.process(0.10, 0.70, 0.40, 0.5)                 # eyes closed, mouth open
        _, state = engine.process(0.10, 0.70, 0.40, 2.4)      # 1.9 s: still below both
        self.assertFalse(state.alarm)
        _, state = engine.process(0.10, 0.70, 0.40, 2.5)      # 2.0 s closed: eyes only
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ("eyes closed 2.0s",))
        _, state = engine.process(0.10, 0.70, 0.40, 3.5)      # 3.0 s closed and 3.0 s mouth open
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ("eyes closed 3.0s", "yawning 3.0s"))

    def test_gap_resets_continuous_signs(self):
        cfg = make_cfg(calibration_frames=1, yawn_seconds=3.0, max_sample_gap=0.75)
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)
        engine.process(0.32, 0.70, 0.40, 0.2)
        # A 1.0 s gap (dropped frames) means the open mouth cannot be a yawn.
        _, state = engine.process(0.32, 0.70, 0.40, 1.2)
        self.assertFalse(state.alarm)

        cfg2 = make_cfg(calibration_frames=1, microsleep_seconds=2.0, max_sample_gap=0.75)
        engine2 = AlertnessEngine(cfg2)
        engine2.process(0.32, 0.05, 0.40, 0.0)
        engine2.process(0.10, 0.05, 0.40, 0.2)
        # A 2.3 s gap restarts the closure timer, so 2.5 s later is not 2.3 s closed.
        _, state = engine2.process(0.10, 0.05, 0.40, 2.5)
        self.assertFalse(state.alarm)


class EngineAlarmHoldTests(unittest.TestCase):
    def test_alarm_is_latched_then_released_after_hold(self):
        cfg = make_cfg(
            calibration_frames=1, microsleep_seconds=2.0, alarm_hold_seconds=1.5,
            max_sample_gap=5.0,
        )
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)                 # calm
        engine.process(0.10, 0.05, 0.40, 0.5)                 # eyes close
        _, state = engine.process(0.10, 0.05, 0.40, 2.5)      # 2.0 s closed; hold until 4.0
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ("eyes closed 2.0s",))

        _, state = engine.process(0.32, 0.05, 0.40, 2.6)      # eyes open: inside hold
        self.assertTrue(state.alarm)                          # alarm keeps sounding
        self.assertEqual(state.reasons, ())

        _, state = engine.process(0.32, 0.05, 0.40, 4.0)      # exactly at the end of the hold
        self.assertTrue(state.alarm)

        _, state = engine.process(0.32, 0.05, 0.40, 4.1)      # hold expired
        self.assertFalse(state.alarm)

    def test_hold_is_extended_while_signs_persist(self):
        cfg = make_cfg(
            calibration_frames=1, microsleep_seconds=2.0, alarm_hold_seconds=1.0,
            max_sample_gap=5.0,
        )
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)
        engine.process(0.10, 0.05, 0.40, 0.5)
        _, state = engine.process(0.10, 0.05, 0.40, 2.5)      # 2.0 s closed; hold -> 3.5
        self.assertTrue(state.alarm)
        _, state = engine.process(0.10, 0.05, 0.40, 3.0)      # still closed: hold -> 4.0
        self.assertTrue(state.alarm)
        _, state = engine.process(0.32, 0.05, 0.40, 3.1)      # eyes open again: inside hold
        self.assertTrue(state.alarm)
        self.assertEqual(state.reasons, ())
        _, state = engine.process(0.32, 0.05, 0.40, 3.8)      # would have expired without extension
        self.assertTrue(state.alarm)
        _, state = engine.process(0.32, 0.05, 0.40, 4.1)
        self.assertFalse(state.alarm)

    def test_face_lost_clears_the_alarm_hold(self):
        cfg = make_cfg(
            calibration_frames=1, microsleep_seconds=2.0, alarm_hold_seconds=5.0,
            max_sample_gap=5.0,
        )
        engine = AlertnessEngine(cfg)
        engine.process(0.32, 0.05, 0.40, 0.0)
        engine.process(0.10, 0.05, 0.40, 0.5)
        _, state = engine.process(0.10, 0.05, 0.40, 2.5)      # 2.0 s closed -> alarm
        self.assertTrue(state.alarm)

        engine.on_face_lost(2.6)
        _, state = engine.process(0.32, 0.05, 0.40, 2.7)      # eyes open after face returns
        self.assertFalse(state.alarm)


class EngineScenarioTests(unittest.TestCase):
    def test_alert_then_microsleep_end_to_end(self):
        cfg = make_cfg(calibration_frames=1, max_sample_gap=2.0, alarm_hold_seconds=1.2)
        engine = AlertnessEngine(cfg)
        state = None
        for i in range(30):                                   # 1 s of open eyes, calm face
            _, state = engine.process(0.32, 0.05, 0.40, i / 30.0)
        self.assertFalse(state.alarm)

        for i in range(30, 100):                              # eyes shut for > 2 s
            _, state = engine.process(0.10, 0.05, 0.40, i / 30.0)
        self.assertTrue(state.alarm)
        self.assertTrue(any(reason.startswith("eyes closed") for reason in state.reasons))

    def test_two_second_closure_sequence_triggers_alarm(self):
        cfg = make_cfg(calibration_frames=1, max_sample_gap=2.0, alarm_hold_seconds=1.2)
        engine = AlertnessEngine(cfg)
        state = None
        for i in range(30):                                   # 1 s of open eyes
            _, state = engine.process(0.32, 0.05, 0.40, i / 30.0)
        self.assertFalse(state.alarm)
        for i in range(30, 90):                               # eyes shut for 60 frames (~1.97 s)
            _, state = engine.process(0.10, 0.05, 0.40, i / 30.0)
        self.assertFalse(state.alarm)
        _, state = engine.process(0.10, 0.05, 0.40, 90 / 30.0)  # 2.0 s closed
        self.assertTrue(state.alarm)
        self.assertTrue(any(reason.startswith("eyes closed") for reason in state.reasons))

    def test_startup_blink_does_not_false_alarm(self):
        # A blink on the very first frame makes the raw PERCLOS 50-100 %, which
        # must not be mistaken for drowsiness while history is being collected.
        cfg = make_cfg(calibration_frames=1, perclos_window=30.0, perclos_min_seconds=5.0,
                       max_sample_gap=2.0)
        engine = AlertnessEngine(cfg)
        alarms = []
        for i in range(180):                                  # 6 s at 30 fps
            ear = 0.10 if i == 0 else 0.32                    # one blink frame, then open eyes
            metrics, state = engine.process(ear, 0.05, 0.40, i / 30.0)
            alarms.append(state.alarm)
            self.assertFalse(metrics.microsleep)
        self.assertFalse(any(alarms))
        self.assertTrue(metrics.perclos_ready)                # history is ready by the end
        self.assertLess(metrics.perclos, 0.1)

    def test_yawn_sequence_triggers_alarm(self):
        cfg = make_cfg(calibration_frames=1, max_sample_gap=2.0, alarm_hold_seconds=1.2)
        engine = AlertnessEngine(cfg)
        state = None
        for i in range(20):                                   # calm: 0 .. 0.63 s
            _, state = engine.process(0.32, 0.05, 0.40, i / 30.0)
        self.assertFalse(state.alarm)
        for i in range(20, 130):                              # mouth opens: 0.67 .. 4.3 s (> 3 s)
            _, state = engine.process(0.32, 0.72, 0.40, i / 30.0)
        self.assertTrue(state.alarm)
        self.assertIn("yawning", " ".join(state.reasons))


if __name__ == "__main__":
    unittest.main()
