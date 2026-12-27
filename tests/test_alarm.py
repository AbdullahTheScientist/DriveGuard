"""Unit tests for the non-blocking audio alarm (using an injected fake beeper)."""
from __future__ import annotations

import contextlib
import io
import threading
import time
import unittest
from unittest import mock

from drowsiness.alarm import DEFAULT_SPEECH_TEXT, Alarm, Speaker, _speech_command


def wait_until(predicate, timeout: float = 2.0, interval: float = 0.005) -> bool:
    """Poll ``predicate`` until it is true or ``timeout`` seconds elapse."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class FakeSpeaker:
    """Records voice calls without starting a speech process."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.texts: list[str] = []
        self.stops = 0

    def speak(self, text: str) -> None:
        if self.fail:
            raise RuntimeError("no voice installed")
        self.texts.append(text)

    def stop(self) -> None:
        self.stops += 1


class FakeProcess:
    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True


class AlarmTests(unittest.TestCase):
    def make_alarm(self, beep_fn, **overrides) -> Alarm:
        params = dict(
            enabled=True, beep_ms=5, gap_ms=10, repeat_pause_ms=40,
            beeps_per_cycle=2, beep_fn=beep_fn, speech=False,
        )
        params.update(overrides)
        alarm = Alarm(**params)
        self.addCleanup(alarm.close)
        return alarm

    def test_start_beeps_repeatedly_and_stop_silences(self):
        beeps: list[float] = []
        alarm = self.make_alarm(lambda: beeps.append(time.perf_counter()))

        self.assertFalse(alarm.active)
        alarm.start()
        self.assertTrue(alarm.active)                         # latched immediately
        self.assertTrue(wait_until(lambda: len(beeps) >= 3), "alarm did not beep")

        alarm.stop()
        self.assertFalse(alarm.active)
        time.sleep(0.04)                                      # allow an in-flight beep to end
        count_after_stop = len(beeps)
        time.sleep(0.15)
        self.assertLessEqual(len(beeps), count_after_stop)    # nothing new after stopping
        self.assertFalse(alarm.active)

    def test_start_is_idempotent_and_plays_one_pattern_at_a_time(self):
        beeps: list[float] = []
        alarm = self.make_alarm(lambda: beeps.append(time.perf_counter()), gap_ms=30, repeat_pause_ms=500)
        alarm.start()
        thread = alarm._thread
        self.assertTrue(wait_until(lambda: len(beeps) >= 1))
        alarm.start()                                         # second call while running
        alarm.start()
        self.assertIs(alarm._thread, thread)
        self.assertTrue(thread.is_alive())
        time.sleep(0.02)
        self.assertLessEqual(len(beeps), 2)                   # gap respected: not duplicated bursts

    def test_restart_after_stop_uses_the_worker_again(self):
        beeps: list[float] = []
        alarm = self.make_alarm(lambda: beeps.append(time.perf_counter()))
        alarm.start()
        self.assertTrue(wait_until(lambda: len(beeps) >= 1))
        alarm.stop()
        self.assertTrue(wait_until(lambda: not alarm.active))
        first_thread = alarm._thread
        time.sleep(0.02)
        before = len(beeps)

        alarm.start()
        self.assertTrue(wait_until(lambda: len(beeps) >= before + 2))
        self.assertIs(alarm._thread, first_thread)            # thread reused, not leaked
        self.assertTrue(first_thread.is_alive())
        alarm.stop()

    def test_disabled_alarm_never_beeps(self):
        beeps: list[float] = []
        alarm = self.make_alarm(lambda: beeps.append(time.perf_counter()), enabled=False)
        alarm.start()
        time.sleep(0.08)
        self.assertFalse(alarm.active)
        self.assertEqual(beeps, [])
        alarm.stop()                                          # harmless

    def test_beep_failure_disables_audio_and_is_reported_once(self):
        calls = []

        def broken_beep() -> None:
            calls.append(1)
            raise RuntimeError("no audio device")

        alarm = self.make_alarm(broken_beep)
        captured = io.StringIO()
        with contextlib.redirect_stderr(captured):
            alarm.start()
            self.assertTrue(wait_until(lambda: not alarm.enabled))
            time.sleep(0.05)
            self.assertFalse(alarm.active)
            alarm.start()                                     # disabled: no restart
            alarm.start()
            time.sleep(0.05)

        self.assertEqual(len(calls), 1)                       # gave up after the first failure
        self.assertFalse(alarm.enabled)
        self.assertFalse(alarm.active)
        message = captured.getvalue()
        self.assertEqual(message.count("Audio output unavailable"), 1)
        self.assertIn("no audio device", message)

    def test_close_stops_worker_and_prevents_restart(self):
        beeps: list[float] = []
        alarm = self.make_alarm(lambda: beeps.append(time.perf_counter()))
        alarm.start()
        self.assertTrue(wait_until(lambda: len(beeps) >= 1))
        thread = alarm._thread
        alarm.close()
        self.assertFalse(alarm.active)
        self.assertFalse(thread.is_alive())                   # joined promptly
        count = len(beeps)
        alarm.start()                                         # ignored after close
        time.sleep(0.08)
        self.assertEqual(len(beeps), count)
        self.assertFalse(alarm.active)
        alarm.close()                                         # idempotent

    def test_close_before_start_is_safe(self):
        alarm = self.make_alarm(lambda: None)
        alarm.close()
        alarm.start()
        self.assertIsNone(alarm._thread)
        self.assertFalse(alarm.active)

    def test_stop_before_start_and_repeated_stop_are_safe(self):
        alarm = self.make_alarm(lambda: None)
        alarm.stop()
        alarm.stop()
        self.assertFalse(alarm.active)
        self.assertIsNone(alarm._thread)

    def test_beeps_are_woken_immediately_by_stop(self):
        started = threading.Event()
        finished = threading.Event()

        def slow_beep() -> None:
            started.set()
            finished.wait(0.5)

        alarm = self.make_alarm(slow_beep, gap_ms=500, repeat_pause_ms=500)
        alarm.start()
        self.assertTrue(started.wait(1.0))
        begin = time.perf_counter()
        alarm.stop()
        finished.set()
        # Stopping must not wait for the long gap/pause.
        self.assertLess(time.perf_counter() - begin, 0.2)

    def test_default_beep_is_selected_when_no_function_is_injected(self):
        alarm = Alarm(enabled=False, speech=False)
        self.assertTrue(callable(alarm._beep_fn))

    # -- spoken warning ----------------------------------------------------
    def test_speech_is_enabled_by_default_with_warning_text(self):
        alarm = Alarm(enabled=False)
        try:
            self.assertTrue(alarm.speech)
            self.assertEqual(alarm.speech_text, DEFAULT_SPEECH_TEXT)
            self.assertEqual(
                alarm.speech_text, "Please maintain your focus on the road."
            )
            self.assertIsInstance(alarm._speaker, Speaker)
            self.assertIsNone(alarm._speaker._proc)          # nothing started yet
        finally:
            alarm.close()

    def test_speaks_default_warning_and_repeats_while_alarm_is_on(self):
        beeps: list[float] = []
        speaker = FakeSpeaker()
        alarm = self.make_alarm(
            lambda: beeps.append(time.perf_counter()), speech=True, speaker=speaker,
            speech_repeat_seconds=0.05, gap_ms=5, repeat_pause_ms=15,
        )
        alarm.start()
        self.assertTrue(wait_until(lambda: len(speaker.texts) >= 2), "voice warning did not repeat")
        self.assertEqual(speaker.texts[0], DEFAULT_SPEECH_TEXT)
        self.assertGreaterEqual(len(beeps), 1)               # beeps and voice both run
        alarm.stop()

    def test_speech_repeat_zero_speaks_once_per_episode(self):
        speaker = FakeSpeaker()
        alarm = self.make_alarm(
            lambda: None, speech=True, speaker=speaker,
            speech_repeat_seconds=0.0, gap_ms=5, repeat_pause_ms=10,
        )
        alarm.start()
        self.assertTrue(wait_until(lambda: len(speaker.texts) == 1))
        time.sleep(0.12)                                     # several beep cycles
        self.assertEqual(len(speaker.texts), 1)
        alarm.stop()

        alarm.start()                                        # a new episode speaks again
        self.assertTrue(wait_until(lambda: len(speaker.texts) == 2))
        alarm.stop()

    def test_release_lets_the_voice_finish_but_stop_silences_it(self):
        speaker = FakeSpeaker()
        alarm = self.make_alarm(
            lambda: None, speech=True, speaker=speaker, speech_repeat_seconds=60.0,
            gap_ms=5, repeat_pause_ms=10,
        )
        alarm.start()
        self.assertTrue(wait_until(lambda: len(speaker.texts) == 1))
        stops_before = speaker.stops

        alarm.release()                                      # natural clear: beeps off, voice may finish
        self.assertFalse(alarm.active)
        time.sleep(0.03)
        self.assertEqual(speaker.stops, stops_before)

        alarm.stop()                                         # mute / face lost: everything off
        self.assertGreater(speaker.stops, stops_before)

    def test_speech_failure_warns_once_and_keeps_beeping(self):
        beeps: list[float] = []
        speaker = FakeSpeaker(fail=True)
        alarm = self.make_alarm(
            lambda: beeps.append(time.perf_counter()), speech=True, speaker=speaker,
            speech_repeat_seconds=0.01, gap_ms=5, repeat_pause_ms=10,
        )
        captured = io.StringIO()
        with contextlib.redirect_stderr(captured):
            alarm.start()
            self.assertTrue(wait_until(lambda: alarm._speaker is None))
            self.assertTrue(wait_until(lambda: len(beeps) >= 2))
            time.sleep(0.05)
            self.assertTrue(alarm.active)                    # beeps keep working
            self.assertTrue(alarm.enabled)
            alarm.stop()
        message = captured.getvalue()
        self.assertEqual(message.count("Speech output unavailable"), 1)
        self.assertIn("no voice installed", message)
        self.assertIn("beeps only", message)

    def test_speech_disabled_never_uses_the_speaker(self):
        beeps: list[float] = []
        speaker = FakeSpeaker()
        alarm = self.make_alarm(
            lambda: beeps.append(time.perf_counter()), speech=False, speaker=speaker,
            gap_ms=5, repeat_pause_ms=10,
        )
        alarm.start()
        self.assertTrue(wait_until(lambda: len(beeps) >= 2))
        time.sleep(0.05)
        alarm.stop()
        self.assertEqual(speaker.texts, [])
        self.assertEqual(speaker.stops, 0)
        self.assertIsNone(alarm._speaker)


class SpeakerTests(unittest.TestCase):
    def test_speaker_starts_helper_process_and_terminates_it_on_stop(self):
        procs: list[FakeProcess] = []
        commands: list[list[str]] = []

        def fake_popen(command, **kwargs):
            commands.append(command)
            proc = FakeProcess()
            procs.append(proc)
            return proc

        with mock.patch("drowsiness.alarm._speech_command", return_value=["voice", "hello"]), \
                mock.patch("drowsiness.alarm.subprocess.Popen", side_effect=fake_popen):
            speaker = Speaker()
            speaker.speak("hello")
            self.assertEqual(len(procs), 1)
            self.assertEqual(commands[0], ["voice", "hello"])
            self.assertFalse(procs[0].terminated)
            speaker.stop()
            self.assertTrue(procs[0].terminated)
            speaker.stop()                                   # already stopped: harmless
            self.assertTrue(procs[0].terminated)

    def test_speaking_again_replaces_the_previous_process(self):
        procs: list[FakeProcess] = []

        def fake_popen(command, **kwargs):
            proc = FakeProcess()
            procs.append(proc)
            return proc

        with mock.patch("drowsiness.alarm._speech_command", return_value=["voice"]), \
                mock.patch("drowsiness.alarm.subprocess.Popen", side_effect=fake_popen):
            speaker = Speaker()
            speaker.speak("one")
            speaker.speak("two")
            self.assertTrue(procs[0].terminated)             # old sentence is cut off
            self.assertFalse(procs[1].terminated)
            speaker.stop()
            self.assertTrue(procs[1].terminated)

    def test_speaker_raises_runtime_error_without_backend(self):
        with mock.patch("drowsiness.alarm._speech_command", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                Speaker().speak("hello")
        self.assertIn("text-to-speech", str(ctx.exception))

    def test_speaker_reports_launch_failure(self):
        with mock.patch("drowsiness.alarm._speech_command", return_value=["voice"]), \
                mock.patch("drowsiness.alarm.subprocess.Popen", side_effect=OSError("not found")):
            with self.assertRaises(RuntimeError) as ctx:
                Speaker().speak("hello")
        self.assertIn("could not start the speech process", str(ctx.exception))


class SpeechCommandTests(unittest.TestCase):
    def test_windows_uses_powershell_system_speech(self):
        cmd = _speech_command(
            "You are tired.", platform="win32",
            which=lambda name: r"C:\Windows\powershell.exe" if name == "powershell" else None,
        )
        self.assertEqual(cmd[0], r"C:\Windows\powershell.exe")
        self.assertIn("-NoProfile", cmd)
        self.assertIn("System.Speech", cmd[-1])
        self.assertIn("Speak('You are tired.')", cmd[-1])

    def test_windows_escapes_single_quotes(self):
        cmd = _speech_command("driver's rest", platform="win32", which=lambda name: "powershell")
        self.assertIn("Speak('driver''s rest')", cmd[-1])

    def test_windows_without_powershell_has_no_backend(self):
        self.assertIsNone(_speech_command("hi", platform="win32", which=lambda name: None))

    def test_macos_uses_say(self):
        cmd = _speech_command(
            "Take a rest", platform="darwin",
            which=lambda name: "/usr/bin/say" if name == "say" else None,
        )
        self.assertEqual(cmd, ["/usr/bin/say", "Take a rest"])

    def test_linux_prefers_spd_say_then_espeak(self):
        cmd = _speech_command(
            "Take a rest", platform="linux",
            which=lambda name: "/usr/bin/spd-say" if name == "spd-say" else None,
        )
        self.assertEqual(cmd, ["/usr/bin/spd-say", "Take a rest"])
        cmd = _speech_command(
            "Take a rest", platform="linux",
            which=lambda name: "/usr/bin/espeak" if name == "espeak" else None,
        )
        self.assertEqual(cmd, ["/usr/bin/espeak", "Take a rest"])

    def test_linux_without_speech_tools_has_no_backend(self):
        self.assertIsNone(_speech_command("hi", platform="linux", which=lambda name: None))


if __name__ == "__main__":
    unittest.main()
