"""Central configuration for the driver drowsiness detection system.

Every tunable threshold lives here so the behaviour of the system can be
reviewed and adjusted in one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_LANDMARK_MODEL = MODELS_DIR / "face_landmarker.task"


@dataclass
class Config:
    """Thresholds and runtime options (defaults tuned for a 640x480 webcam)."""

    # --- Camera / display ---
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    mirror: bool = True                 # mirror the webcam image (video files are not mirrored)
    show_landmarks: bool = False        # initial state of the "Show tick marks" checkbox

    # --- Eye Aspect Ratio (EAR): eyes are "closed" below this value ---
    ear_threshold: float = 0.21

    # --- PERCLOS: fraction of the rolling window spent with eyes closed (informational) ---
    perclos_window: float = 30.0        # seconds of history
    perclos_min_seconds: float = 5.0    # ignore PERCLOS until this much history exists

    # --- Sustained drowsiness signs (the only conditions that sound the alarm) ---
    microsleep_seconds: float = 2.0     # continuous eye closure => alert
    mar_threshold: float = 0.55         # mouth open (possible yawn) above this
    yawn_seconds: float = 3.0           # mouth open this long => alert
    nod_delta: float = 0.06             # head-down deviation from neutral baseline
    nod_seconds: float = 3.0            # head down this long => alert
    calibration_frames: int = 30        # face frames used to learn neutral head pose
    max_sample_gap: float = 0.75        # gap that breaks continuous timers (seconds)
    alarm_hold_seconds: float = 1.2     # keep the alarm on shortly after signs clear

    # --- Audio alarm ---
    alarm_speech: bool = True           # speak a warning while the alarm sounds
    alarm_speech_text: str = "Please maintain your focus on the road."
    alarm_speech_repeat_seconds: float = 8.0   # repeat while drowsy; 0 = once per episode

    # --- Files ---
    landmark_model_path: str = str(DEFAULT_LANDMARK_MODEL)

    def validate(self) -> None:
        """Raise ValueError when the configuration cannot make sense."""
        if self.frame_width <= 0 or self.frame_height <= 0:
            raise ValueError("frame_width and frame_height must be positive")
        if not 0.0 < self.ear_threshold < 0.5:
            raise ValueError("ear_threshold must be between 0 and 0.5")
        if self.perclos_window <= 0:
            raise ValueError("perclos_window must be positive")
        if self.perclos_min_seconds < 0:
            raise ValueError("perclos_min_seconds cannot be negative")
        if self.perclos_min_seconds > self.perclos_window:
            raise ValueError("perclos_min_seconds cannot exceed perclos_window")
        if self.microsleep_seconds <= 0:
            raise ValueError("microsleep_seconds must be positive")
        if self.mar_threshold <= 0:
            raise ValueError("mar_threshold must be positive")
        if self.yawn_seconds <= 0 or self.nod_seconds <= 0:
            raise ValueError("yawn_seconds and nod_seconds must be positive")
        if self.nod_delta <= 0:
            raise ValueError("nod_delta must be positive")
        if self.calibration_frames < 1:
            raise ValueError("calibration_frames must be at least 1")
        if self.max_sample_gap < 0 or self.alarm_hold_seconds < 0:
            raise ValueError("durations cannot be negative")
        if self.alarm_speech_repeat_seconds < 0:
            raise ValueError("alarm_speech_repeat_seconds cannot be negative")
        if self.alarm_speech and not self.alarm_speech_text.strip():
            raise ValueError("alarm_speech_text cannot be empty while speech is enabled")
