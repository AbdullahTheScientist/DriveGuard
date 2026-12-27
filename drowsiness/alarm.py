"""Non-blocking audio alarm: repeating beeps plus a spoken warning.

A tiny daemon thread plays a repeating beep pattern while the alarm is
active, so the video loop never stalls.  On Windows the beep uses the
standard-library ``winsound`` module and the voice uses the built-in
``System.Speech`` engine through PowerShell, so no extra Python dependency is
needed.  Other systems fall back to the terminal bell and, when available,
``say`` / ``spd-say`` / ``espeak``.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

DEFAULT_SPEECH_TEXT = "Please maintain your focus on the road."


def _speech_command(
    text: str,
    platform: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str] | None:
    """Return a command that speaks ``text``, or ``None`` if none is available.

    ``platform`` and ``which`` are injectable so the command construction can
    be tested without actually speaking.
    """
    platform = sys.platform if platform is None else platform
    if platform == "win32":
        powershell = which("powershell")
        if not powershell:
            return None
        escaped = text.replace("'", "''")
        script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 0; $s.Volume = 100; "
            f"$s.Speak('{escaped}'); $s.Dispose();"
        )
        return [powershell, "-NoProfile", "-NonInteractive", "-Command", script]
    if platform == "darwin":
        say = which("say")
        return [say, text] if say else None
    for name in ("spd-say", "espeak"):
        tool = which(name)
        if tool:
            return [tool, text]
    return None


class Speaker:
    """Best-effort text-to-speech that plays in the background.

    ``speak()`` starts a short-lived helper process and returns immediately;
    ``stop()`` terminates it so stopping the alarm also cuts the voice.
    """

    def __init__(self, command_builder: Callable[[str], list[str] | None] | None = None):
        self._build_command = command_builder or _speech_command
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None

    def speak(self, text: str) -> None:
        command = self._build_command(text)
        if not command:
            raise RuntimeError(
                "no text-to-speech backend found "
                "(PowerShell System.Speech, say, spd-say or espeak)"
            )
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        with self._lock:
            self._terminate_locked()
            try:
                self._proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    **kwargs,
                )
            except OSError as exc:
                raise RuntimeError(f"could not start the speech process ({exc})") from exc

    def stop(self) -> None:
        with self._lock:
            self._terminate_locked()

    def _terminate_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
        except OSError:
            pass


class Alarm:
    """Repeating beeps and an optional spoken warning, controlled by start/stop.

    ``stop()`` silences everything immediately.  ``release()`` ends the alarm
    but lets a spoken warning that is already playing finish, so a short
    drowsiness episode still delivers the whole message.
    """

    def __init__(
        self,
        enabled: bool = True,
        frequency: int = 2400,
        beep_ms: int = 180,
        gap_ms: int = 110,
        repeat_pause_ms: int = 650,
        beeps_per_cycle: int = 3,
        beep_fn: Callable[[], None] | None = None,
        speech: bool = True,
        speech_text: str = DEFAULT_SPEECH_TEXT,
        speech_repeat_seconds: float = 8.0,
        speaker: Speaker | None = None,
    ):
        self.enabled = enabled
        self.frequency = int(frequency)
        self.beep_ms = int(beep_ms)
        self.gap_ms = int(gap_ms)
        self.repeat_pause_ms = int(repeat_pause_ms)
        self.beeps_per_cycle = max(1, int(beeps_per_cycle))
        self._beep_fn = beep_fn or self._default_beep
        self._warned = False

        self.speech = bool(speech) and bool(str(speech_text).strip())
        self.speech_text = str(speech_text)
        self.speech_repeat_seconds = max(0.0, float(speech_repeat_seconds))
        self._speaker = (speaker if speaker is not None else Speaker()) if self.speech else None
        self._speech_lock = threading.Lock()
        self._next_speech_at = 0.0
        self._speech_warned = False

        self._active = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()

    # -- public API --------------------------------------------------------
    @property
    def active(self) -> bool:
        """True while the beep alarm is latched on (a beep may be mid-gap)."""
        return self._active and self.enabled

    def start(self) -> None:
        """Latch the alarm on.  Idempotent; returns immediately."""
        if not self.enabled:
            return
        # The speech lock makes "reset the voice timer, then activate" atomic
        # with respect to the worker thread's _maybe_speak().
        with self._speech_lock:
            with self._cond:
                if self._closed:
                    return
                if not self._active:
                    self._next_speech_at = 0.0
                self._active = True
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(
                        target=self._run, name="drowsiness-alarm", daemon=True
                    )
                    self._thread.start()
                self._cond.notify_all()

    def stop(self) -> None:
        """Silence the alarm immediately (beeps and voice).  Idempotent."""
        with self._cond:
            self._active = False
            self._cond.notify_all()
        self._stop_speech()

    def release(self) -> None:
        """End the alarm but let an already-spoken warning finish.

        Used when drowsiness signs clear: the beeps stop at once, while the
        voice can finish "Please maintain your focus on the road." instead of
        being cut off after the short alarm-hold period.
        """
        with self._cond:
            self._active = False
            self._cond.notify_all()

    def close(self) -> None:
        """Stop the alarm and terminate the worker thread and any voice."""
        with self._cond:
            self._closed = True
            self._active = False
            self._cond.notify_all()
            thread = self._thread
        self._stop_speech()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)

    # -- worker thread -----------------------------------------------------
    def _is_on(self) -> bool:
        return self._active and self.enabled and not self._closed

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._active or self._closed)
                if self._closed:
                    return
            while self._is_on():
                self._maybe_speak()
                for _ in range(self.beeps_per_cycle):
                    if not self._is_on():
                        break
                    self._try_beep()
                    self._pause(self.gap_ms / 1000.0)
                self._pause(self.repeat_pause_ms / 1000.0)

    def _maybe_speak(self) -> None:
        """Start the voice warning once per episode and then every N seconds."""
        with self._speech_lock:
            if self._speaker is None or not self._is_on():
                return
            now = time.monotonic()
            if now < self._next_speech_at:
                return
            if self.speech_repeat_seconds <= 0:
                self._next_speech_at = float("inf")     # once per alarm episode
            else:
                self._next_speech_at = now + self.speech_repeat_seconds
            try:
                self._speaker.speak(self.speech_text)
            except Exception as exc:  # missing voice / no PowerShell / audio device
                if not self._speech_warned:
                    self._speech_warned = True
                    print(
                        f"[alarm] Speech output unavailable ({exc}); "
                        "continuing with beeps only.",
                        file=sys.stderr,
                    )
                self._speaker = None

    def _stop_speech(self) -> None:
        with self._speech_lock:
            if self._speaker is not None:
                self._speaker.stop()

    def _pause(self, seconds: float) -> None:
        """Sleep between beeps, waking immediately if the alarm is stopped."""
        if seconds <= 0:
            return
        with self._cond:
            if self._is_on():
                self._cond.wait(timeout=seconds)

    def _try_beep(self) -> None:
        try:
            self._beep_fn()
        except Exception as exc:  # no audio device, remote session, ...
            with self._cond:
                if not self._warned:
                    self._warned = True
                    print(
                        f"[alarm] Audio output unavailable ({exc}); disabling sound.",
                        file=sys.stderr,
                    )
                self.enabled = False
                self._active = False
            self._stop_speech()

    def _default_beep(self) -> None:
        if sys.platform == "win32":
            import winsound

            winsound.Beep(self.frequency, self.beep_ms)
        else:
            # Portable fallback: terminal bell, then wait for the beep length.
            sys.stderr.write("\a")
            sys.stderr.flush()
            time.sleep(self.beep_ms / 1000.0)
