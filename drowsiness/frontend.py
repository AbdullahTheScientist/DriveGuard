"""Simple Tkinter frontend: upload a video or connect the webcam.

The home screen offers exactly two actions (Upload Video, Connect Webcam).
While a video or the webcam is running, frames are shown plain or with small
tick marks on the facial landmarks used by the calculations (eyes, mouth, nose
tip, chin) when the "Show tick marks on face" tick box
on the player screen is ticked.  The tick box can be switched on and off live
during playback.  When drowsiness is detected, a red alert banner is drawn
over the video in addition to the audio alarm.  A Stop button returns to the
home screen.
"""
from __future__ import annotations

import sys
import time
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np

from .app import DetectionSession
from .config import Config

WINDOW_TITLE = "Drive Guard"
VIDEO_FILETYPES = [
    ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v"),
    ("All files", "*.*"),
]

BG = "#f3f4f6"
TEXT = "#111827"
MUTED = "#6b7280"
UPLOAD_BG, UPLOAD_ACTIVE = "#2563eb", "#1d4ed8"
WEBCAM_BG, WEBCAM_ACTIVE = "#059669", "#047857"
STOP_BG, STOP_ACTIVE = "#374151", "#1f2937"
ALERT_BG, ALERT_OUTLINE = "#dc2626", "#ffffff"
FONT = "Segoe UI"


def frame_to_photo(frame_bgr: np.ndarray, master: tk.Misc | None = None) -> tk.PhotoImage:
    """Convert a BGR OpenCV frame to a Tk image via binary PPM (no Pillow)."""
    height, width = frame_bgr.shape[:2]
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    data = header + frame_bgr[:, :, ::-1].tobytes()
    return tk.PhotoImage(master=master, data=data, format="PPM")


class DrowsinessFrontend:
    """Two-option launcher: Upload Video or Connect Webcam."""
    
    def __init__(self, root: tk.Tk, cfg: Config | None = None):
        self.root = root
        self.cfg = cfg if cfg is not None else Config()
        self.cfg.validate()

        self.session: DetectionSession | None = None
        self.page = "home"
        self._run_id = 0
        self._after_id: str | None = None
        self._photo: tk.PhotoImage | None = None
        self._next_frame_time = 0.0
        self.show_landmarks_var = tk.BooleanVar(
            master=self.root, value=bool(self.cfg.show_landmarks)
        )
        self._alert_reason = ""

        self.root.title(WINDOW_TITLE)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._build_home()
        self._build_player()
        self._show_home()

    # -- layout ------------------------------------------------------------
    def _build_home(self) -> None:
        self.home = tk.Frame(self.root, bg=BG)
        tk.Label(
            self.home, text=WINDOW_TITLE, font=(FONT, 24, "bold"), bg=BG, fg=TEXT
        ).pack(pady=(40, 10))
        tk.Label(
            self.home,
            text="Choose a video file or use your webcam.\n"
                 "If drowsiness is detected, an alert appears and the alarm sounds.",
            font=(FONT, 11), bg=BG, fg=MUTED, justify="center",
        ).pack(pady=(0, 28))

        options = tk.Frame(self.home, bg=BG)
        options.pack(pady=(0, 28))
        self.upload_button = self._option_button(
            options, "Upload Video", UPLOAD_BG, UPLOAD_ACTIVE, self.choose_video
        )
        self.upload_button.pack(side="left", padx=10)
        self.webcam_button = self._option_button(
            options, "Connect Webcam", WEBCAM_BG, WEBCAM_ACTIVE, self.connect_webcam
        )
        self.webcam_button.pack(side="left", padx=10)

        self.home_status = tk.Label(self.home, text="", font=(FONT, 10), bg=BG, fg=MUTED)
        self.home_status.pack(pady=(0, 20))

    def _option_button(self, parent, text, bg, active_bg, command) -> tk.Button:
        return tk.Button(
            parent, text=text, command=command, font=(FONT, 14, "bold"),
            width=18, height=4, bg=bg, fg="white", activebackground=active_bg,
            activeforeground="white", cursor="hand2",
            highlightthickness=0,
        )

    def _build_player(self) -> None:
        self.player = tk.Frame(self.root, bg=BG)
        self.player_header = tk.Label(
            self.player, text="", font=(FONT, 12, "bold"), bg=BG, fg=TEXT
        )
        self.player_header.pack(pady=(12, 8))

        width, height = self.cfg.frame_width, self.cfg.frame_height
        self.canvas = tk.Canvas(
            self.player, width=width, height=height, bg="#000000", highlightthickness=0
        )
        self.canvas.pack(padx=12)
        self._image_item = self.canvas.create_image(width // 2, height // 2, image=None)
        # Red alert banner drawn over the top of the video while the alarm is on.
        self._alert_box = self.canvas.create_rectangle(
            8, 8, width - 8, 68, fill=ALERT_BG, outline=ALERT_OUTLINE, width=2,
            state="hidden",
        )
        self._alert_text = self.canvas.create_text(
            width // 2, 38, text="", fill="white", font=(FONT, 12, "bold"),
            justify="center", state="hidden",
        )

        bar = tk.Frame(self.player, bg=BG)
        bar.pack(fill="x", padx=12, pady=10)
        self.stop_button = tk.Button(
            bar, text="Stop", command=self.stop, font=(FONT, 11, "bold"),
            width=10, bg=STOP_BG, fg="white", activebackground=STOP_ACTIVE,
            activeforeground="white", relief="flat", bd=0, cursor="hand2",
            highlightthickness=0,
        )
        self.stop_button.pack(side="left")
        self.player_status = tk.Label(
            bar, text="", font=(FONT, 10), bg=BG, fg=MUTED, anchor="w"
        )
        self.player_status.pack(side="left", padx=12)
        # Shown only on the player screen so it can be toggled live during a run.
        self.landmarks_tick = tk.Checkbutton(
            bar, text="Show tick marks on face", variable=self.show_landmarks_var,
            command=self._on_landmarks_toggle, font=(FONT, 10), bg=BG, fg=TEXT,
            activebackground=BG, activeforeground=TEXT, selectcolor="#ffffff",
            highlightthickness=0, bd=0, cursor="hand2",
        )
        self.landmarks_tick.pack(side="right")

    def _show_home(self) -> None:
        self.player.pack_forget()
        self.home.pack(fill="both", expand=True)
        self.page = "home"

    def _show_player(self) -> None:
        self.home.pack_forget()
        self.player.pack(fill="both", expand=True)
        self.page = "player"

    # -- actions -----------------------------------------------------------
    def choose_video(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Upload a video", filetypes=VIDEO_FILETYPES
        )
        if path:
            self.start(path)

    def connect_webcam(self) -> None:
        self.start(None)

    def _on_landmarks_toggle(self) -> None:
        """Apply a tick box change to the running session immediately."""
        if self.session is not None:
            self.session.show_landmarks = bool(self.show_landmarks_var.get())

    def start(self, video_path: str | None = None) -> None:
        """Start a webcam run (``None``) or an uploaded video, then return at once."""
        self._teardown_session()
        self.home_status.configure(text="")
        self.player_header.configure(
            text=f"Playing video: {Path(video_path).name}" if video_path else "Webcam"
        )
        self.player_status.configure(text="Starting...")
        self._photo = None
        self.canvas.itemconfigure(self._image_item, image=None)
        self._show_player()
        self.root.update_idletasks()          # paint the starting screen before loading

        try:
            run_cfg = replace(
                self.cfg, show_landmarks=bool(self.show_landmarks_var.get())
            )
            session = DetectionSession(run_cfg, video_path=video_path)
        except Exception as exc:
            self._show_home()
            messagebox.showerror(WINDOW_TITLE, str(exc), parent=self.root)
            return

        session.show_landmarks = bool(self.show_landmarks_var.get())
        self.session = session
        self._run_id += 1
        run_id = self._run_id
        self._next_frame_time = time.perf_counter()
        self.player_status.configure(
            text="Webcam running" if session.is_live
            else f"Video running at {session.source_fps:.0f} fps"
        )
        self._step(run_id)

    def stop(self) -> None:
        """Stop the current video or webcam run and return to the home screen."""
        if self.session is None:
            return
        self._finish_run("Stopped.")

    def close(self) -> None:
        """Stop everything and close the window."""
        self._teardown_session()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    # -- frame loop --------------------------------------------------------
    def _step(self, run_id: int) -> None:
        session = self.session
        if session is None or run_id != self._run_id:
            return
        self._after_id = None
        try:
            ok, frame, timestamp = session.read_frame()
            if not ok:
                self._finish_run("Video finished." if not session.is_live else "Webcam stopped.")
                return
            state = session.process_frame(frame, timestamp)
            self._update_alert(state)
            self._display_frame(frame)
            
        except Exception as exc:             # unexpected camera, codec or model error
            self._finish_run("")
            messagebox.showerror(WINDOW_TITLE, str(exc), parent=self.root)
            return

        if session.is_live:
            delay_ms = 1
        else:
            # Best-effort real-time playback: late frames run without extra delay.
            self._next_frame_time += 1.0 / session.source_fps
            delay_ms = max(0, int((self._next_frame_time - time.perf_counter()) * 1000))
        self._after_id = self.root.after(delay_ms, lambda: self._step(run_id))

    def _display_frame(self, frame: np.ndarray) -> None:
        self._photo = frame_to_photo(frame, master=self.root)
        self.canvas.itemconfigure(self._image_item, image=self._photo)

    # -- alert banner ------------------------------------------------------
    def _update_alert(self, state) -> None:
        """Show the red on-video alert while the alarm is active; hide it otherwise."""
        if state is not None and state.alarm:
            if state.reasons:
                self._alert_reason = ", ".join(state.reasons)
            text = "DROWSINESS DETECTED — WAKE UP!"
            if self._alert_reason:
                text += "\n" + self._alert_reason
            self.canvas.itemconfigure(self._alert_text, text=text)
            self.canvas.itemconfigure(self._alert_text, state="normal")
            self.canvas.itemconfigure(self._alert_box, state="normal")
        else:
            self._hide_alert()

    def _hide_alert(self) -> None:
        self._alert_reason = ""
        try:
            self.canvas.itemconfigure(self._alert_box, state="hidden")
            self.canvas.itemconfigure(self._alert_text, state="hidden")
        except tk.TclError:
            pass

    def _finish_run(self, message: str) -> None:
        self._teardown_session()
        self._show_home()
        self.home_status.configure(text=message)

    def _teardown_session(self) -> None:
        self._run_id += 1
        self._hide_alert()
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        session, self.session = self.session, None
        if session is not None:
            session.close()


def main() -> int:
    """Open the frontend window and run the Tk event loop."""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"Could not start the window: {exc}", file=sys.stderr)
        return 1
    DrowsinessFrontend(root)
    root.mainloop()
    return 0
