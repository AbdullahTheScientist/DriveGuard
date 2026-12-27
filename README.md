# Driver Drowsiness Detection

Real-time driver drowsiness detection on a plain CPU (no NVIDIA GPU required).
The application is a small desktop window with exactly two actions on its home
screen: **Upload Video** or **Connect Webcam**. Once a video or the webcam
starts, the player screen shows the frames — plain by default, or with small
green tick marks on the facial landmarks used by the calculations (eyes, mouth,
nose tip and chin; 18 points in total, not all 478) when the **Show tick marks
on face** tick box is ticked. That tick box can be switched on and off live
during a webcam run or video playback. There is no dashboard. When drowsiness
is detected, a red **"DROWSINESS DETECTED — WAKE UP!"** alert banner appears
over the video (with the detected signs, e.g. "eyes closed 2.0s") and the tick
marks turn red, in addition to the alarm beeping and speaking a warning
("Please maintain your focus on the road.").

---

## Features

| Feature | How it is implemented |
| --- | --- |
| Simple frontend | Tkinter window: home screen with only Upload Video and Connect Webcam; player screen with Stop, the live "Show tick marks on face" tick box and a red alert banner |
| Upload a video | File picker (MP4, AVI, MOV, MKV, WMV, M4V). The chosen video plays in the window (plain, or with tick marks when ticked) and uses its own timeline for detection |
| Connect webcam | Opens camera 0 at 640x480 (mirrored), shows the live image, and stops when you click Stop or close the window |
| Clean preview | Plain frames by default. The tick box on the player screen switches small green dots on the 18 facial landmarks used by the calculations (eyes, mouth, nose tip and chin) on and off live; the dots turn red while the alarm is active. No boxes, contours, HUD or dashboard are drawn; the only overlay is the alert banner during an alarm |
| Visual alert | While the alarm is active, a red "DROWSINESS DETECTED — WAKE UP!" banner is drawn over the top of the video together with the detected signs (e.g. "eyes closed 2.0s"), and the landmark tick marks turn red; they return to green and the banner disappears when the alarm clears or the face is lost |
| Closed eyes | Eye Aspect Ratio (EAR) from 6 landmarks per eye |
| Yawning | Mouth Aspect Ratio (MAR) + sustained mouth-open timer |
| Head nod | Scale-invariant landmark ratio (eye line to nose tip / chin), calibrated per run |
| Drowsiness rules | Eyes closed 2 s, yawning 3 s, head down 3 s -> alert (banner, red tick marks and sound) |
| Audio alarm | Repeating beeps (`winsound`) plus a spoken warning (`System.Speech` via PowerShell on Windows; `say` / `spd-say` / `espeak` elsewhere) |
| CPU only | MediaPipe CPU model + OpenCV / NumPy; no YOLO, no GPU, no PyTorch / TensorFlow |

The app contains no command-line options, keyboard shortcuts, HUD/dashboard
renderer, headless mode or model-training scripts.

---

## Quick start

A ready-to-use virtual environment is already included in `.venv`
(Python 3.11.9, Windows). From PowerShell in the project folder:

```powershell
.\.venv\Scripts\python.exe main.py
```

Or activate the environment first:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

If script activation is blocked by the execution policy, use the direct
interpreter call above or allow it for the current window only:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

The window that opens has two buttons: **Upload Video** and **Connect Webcam**.
The Face Landmarker model ships with the project in
`models/face_landmarker.task`; if that file is deleted, it is downloaded
automatically on the next start (about 3.8 MB, internet connection needed).

### Recreating the environment from scratch

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` pins the three direct dependencies
(`numpy==2.4.6`, `opencv-python==5.1.0.95`, `mediapipe==1.5.0`). MediaPipe
pulls its own runtime dependencies automatically. No audio library is needed:
beeps use the standard-library `winsound` module and the voice uses Windows'
built-in `System.Speech` engine through PowerShell. The frontend uses
`tkinter`, which is part of the standard Windows Python installer — no
Node.js, browser, web server or extra package is required.

> Keep `mediapipe==1.5.0`. The older `mediapipe==0.10.x` series fails to load
> its native library on this Windows setup (`AttributeError: function 'free'
> not found`).

---

## Using the app

1. Start `main.py`. The home screen shows only **Upload Video** and
   **Connect Webcam**.
2. **Upload Video** opens a file picker. After choosing a file, the window
   switches to the player and shows the video. The alarm sounds if drowsiness
   is detected. When the file ends, the app returns to the home screen with a
   "Video finished." note.
3. **Connect Webcam** opens the webcam and shows the live, mirrored image.
   Click **Stop** to end the run and return to the home screen.
4. On the player screen (video or webcam), tick or untick **Show tick marks
   on face** in the bottom-right corner at any time. The change takes effect
   on the very next frame: ticked draws small green tick marks (dots) on the
   facial landmarks actually used in the calculations — the eye points, mouth
   points, nose tip and chin (18 points; the other 460 detected landmarks are
   not drawn) — and unticked shows the plain frame again. While the
   drowsiness alarm is active, the tick marks turn **red** and return to green
   once the alarm clears. The tick box is unticked by default and stays as you
   left it when the run ends, so the next run starts with the same choice.
5. While the alarm is active (eyes closed 2 s, yawning 3 s or head down 3 s),
   a red **DROWSINESS DETECTED — WAKE UP!** banner is drawn over the top of
   the video together with the detected signs (for example `eyes closed 2.0s`).
   It stays for the 1.2 s alarm hold and disappears as soon as the alarm
   clears, the face is lost, or you click Stop.
6. Closing the window at any time stops the alarm, releases the camera and
   exits the app.

Uploaded video files are never mirrored and never modified. Webcam frames are
mirrored by default (`Config.mirror`). The tick marks and the alert banner are
drawn only on the displayed video (webcam or upload); nothing is written to the
video file. Each new run starts with fresh timers and a fresh head-pose
calibration, so to recalibrate the nod detector simply click Stop and start the
video or webcam again.

### When is the alarm triggered?

| Rule | Condition | Result |
| --- | --- | --- |
| Microsleep | Eyes closed continuously `>= 2.0 s` | Alert |
| Yawning | Mouth open (`MAR >= 0.55`) for `>= 3.0 s` | Alert |
| Head down | Head-ratio deviation `> 0.06` for `>= 3.0 s` | Alert |

Normal blinks (under 2 s), brief mouth movements (under 3 s) and short head
dips do not sound the alarm. The neutral head pose is the median of the first
30 valid face frames of a run. If the face is not visible, the alarm stops
immediately, the alarm hold is cleared, and continuous timers restart when a
face reappears (gaps longer than 0.75 s restart the timers).

### Alarm sound

Once triggered, the alarm stays on for a 1.2 s hold period so it does not
flicker between frames. Everything runs in the background, so the video never
stalls:

- **Beeps** – a daemon thread plays three 180 ms beeps at 2400 Hz with short
  gaps, then a brief pause, repeating while the alarm is active.
- **Spoken warning** – the voice says *"Please maintain your focus on the road."*
  (configurable in `Config`) and repeats it every 8 seconds while the alarm
  stays on. On Windows this uses the built-in `System.Speech` engine started
  as a hidden PowerShell helper process, so there is no extra Python
  dependency. macOS uses `say`; Linux uses `spd-say` or `espeak` if installed.

Clicking **Stop**, losing the face, closing the window, or a beep-device
failure terminates the speech helper at once, so the voice never keeps
talking after the run is stopped. When drowsiness signs clear naturally, the
beeps stop after the hold period while a warning that is already playing is
allowed to finish its sentence. If no speech engine is available, the alarm
prints one `[alarm] Speech output unavailable (...)` message to the console
and continues beeping.

There is no mute button in the simplified window. To get beeps only, set
`alarm_speech = False` in `Config`; to silence the alarm completely for tests,
pass `alarm_speech = False` and a custom `Alarm` when creating a
`DetectionSession`.

---

## How it works

```text
frontend.py  (Tk window: Upload Video / Connect Webcam, plain frame display)
     |
     v
app.py  DetectionSession: open_capture (webcam or video file)
     |
     v
FaceLandmarker (MediaPipe VIDEO mode, 478 landmarks; 18 used/drawn) landmarks.py
     |   None -> face lost: alarm stops, hold cleared
     v
compute_raw_metrics: EAR, MAR, head ratio                   metrics.py
     |
     v
MetricsTracker: closure / mouth / head-down timers,         metrics.py
head-pose calibration, PERCLOS history
     |
     v
AlertnessEngine: threshold rules -> alert on/off +        detector.py
reasons, alarm hold latch
     |
     v
Alarm: repeating beeps + spoken warning                     alarm.py
```

### Frame metrics (`drowsiness/metrics.py`)

All geometry uses landmark pixel coordinates from the frame.

| Metric | Definition | Default threshold |
| --- | --- | --- |
| EAR | `(\|P2-P6\| + \|P3-P5\|) / (2 * \|P1-P4\|)` per eye, averaged. Right eye landmarks `(33,160,158,133,153,144)`, left eye `(362,385,387,263,373,380)` | Closed below `0.21` |
| MAR | `\|mouth top - mouth bottom\| / \|mouth left - mouth right\|` using landmarks `13, 14, 78, 308` | Mouth open at `>= 0.55` |
| Head ratio | `(nose_y - eye_mid_y) / (chin_y - eye_mid_y)` using the eye corners, nose tip `1` and chin `152`. Scale invariant and stable under roll; grows when the head pitches down | Head down when `> neutral + 0.06` |

Temporal logic:

- **Microsleep** – eyes closed continuously for 2.0 s or longer.
- **Yawning** – mouth open continuously for 3.0 s or longer.
- **Head nod** – the neutral head ratio is the median of the first 30 valid
  face frames. A deviation of more than `0.06` sustained for 3.0 s counts as
  nodding.
- **PERCLOS** – fraction of frames with closed eyes in the last 30 seconds,
  tracked internally as an informational metric (not displayed or reported);
  it never triggers the alert on its own.
- Gaps between face frames longer than 0.75 s reset the continuous timers.

### Threshold rules (`drowsiness/detector.py`)

Each frame is reduced to the indicators above and checked against explicit
thresholds; no trained model is involved. Only the three sustained conditions
in the table above trigger the alert. There are no severity levels: the alert is
simply on or off, and while several conditions hold at once all of their reasons
are listed. Normal blinks, brief mouth movements and short head dips leave the
alert off.

---

## Project structure

```text
.
├── main.py                       # entry point: python main.py opens the frontend
├── requirements.txt              # pinned dependencies
├── README.md
├── drowsiness/
│   ├── config.py                 # all tunable thresholds and paths
│   ├── landmarks.py              # model download + MediaPipe FaceLandmarker wrapper
│   ├── metrics.py                # EAR / MAR / head ratio + timers and calibration
│   ├── detector.py               # threshold rules, alert latch, reasons
│   ├── alarm.py                  # non-blocking beeps + spoken warning
│   ├── app.py                    # capture + DetectionSession pipeline (live-toggle tick marks)
│   └── frontend.py               # Tkinter window: home screen, player with tick box + alert banner
├── models/
│   └── face_landmarker.task      # MediaPipe Face Landmarker (float16, ~3.8 MB)
├── tests/
│   ├── helpers.py                # synthetic landmark / config builders
│   ├── assets/test_face.jpg      # real face photo used by integration tests
│   └── test_*.py                 # unittest suite
└── .venv/                        # pre-built virtual environment (Python 3.11.9)
```

---

## Configuration

Every threshold lives in the `Config` dataclass in `drowsiness/config.py` and
is validated on start-up. Defaults:

| Setting | Default | Description |
| --- | --- | --- |
| `camera_index` | `0` | Webcam used by Connect Webcam |
| `frame_width`, `frame_height` | `640`, `480` | Capture / display size |
| `mirror` | `True` | Mirror the webcam image (video files are never mirrored) |
| `show_landmarks` | `False` | Initial state of the **Show tick marks on face** tick box on the player screen; can be toggled live during a run. Tick marks are green normally and red while the alarm is active |
| `ear_threshold` | `0.21` | Eyes considered closed below this EAR |
| `perclos_window` | `30.0` s | Rolling PERCLOS window (informational) |
| `perclos_min_seconds` | `5.0` s | History required before PERCLOS is marked ready |
| `microsleep_seconds` | `2.0` s | Continuous eye closure that triggers the alert |
| `mar_threshold` | `0.55` | Mouth considered open above this MAR |
| `yawn_seconds` | `3.0` s | Continuous mouth opening that triggers the alert |
| `nod_delta` | `0.06` | Head-ratio rise above baseline that counts as head down |
| `nod_seconds` | `3.0` s | Time head must stay down to trigger the alert |
| `calibration_frames` | `30` | Valid face frames used to learn the neutral head pose |
| `max_sample_gap` | `0.75` s | Gap between face frames that resets continuous timers |
| `alarm_hold_seconds` | `1.2` s | Alarm stays on this long after signs clear |
| `alarm_speech_text` | `"Please maintain your focus on the road."` | Sentence spoken while the alarm is active |
| `alarm_speech` | `True` | Speak the warning during an alarm (`False` = beeps only) |
| `alarm_speech_repeat_seconds` | `8.0` s | How often the warning repeats while the alarm stays on; `0` speaks once per episode |

If the camera picture is dark, you wear glasses with strong reflections, or
your face is far from the camera, the EAR threshold may need adjusting. Every
threshold takes effect directly on the next run; there is no model to retrain.

---

## Models

- **Face Landmarker** – `models/face_landmarker.task`, the official MediaPipe
  float16 model. It ships with the project and is downloaded automatically if
  missing (or copy the file into `models/` manually on an offline machine).

There is no alertness model file: the decision logic is implemented entirely
as the threshold rules in `drowsiness/`.

---

## Tests

The suite uses the standard library `unittest` (no pytest needed) and runs
fully offline:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

99 tests, about 12–15 seconds. They cover:

- `test_metrics.py` – EAR / MAR / head-ratio geometry, PERCLOS window and
  readiness, continuous timers, calibration, gaps, microsleep flag.
- `test_detector.py` – the 2 s eye-closure, 3 s yawning and 3 s head-down
  thresholds, PERCLOS not triggering the alarm, combined reasons, alarm hold
  and face-loss behaviour, start-up blink must not alarm, end-to-end scenarios.
- `test_alarm.py` – threaded beeping, immediate wake-up on stop, failure
  handling, spoken-warning start/repeat/release/stop, fallback to beeps,
  helper-process lifecycle and per-platform speech command construction.
- `test_landmarks.py` – model download (local HTTP server), real-face
  detection ranges, blank/noise frames, VIDEO-mode tracking and close
  behaviour.
- `test_app.py` – capture opening, the detection session on scripted alert /
  microsleep / yawning / face-loss clips, webcam mirroring and resizing,
  optional green tick marks drawn only when enabled, toggled live and turning
  red while the drowsiness alarm is active (and green again after it clears),
  speech settings wiring, an end-to-end run with the real Face Landmarker on a
  generated video clip, and the Tkinter frontend: two home buttons only, the
  tick box living on the player screen and toggling tick marks live during a
  run (and persisting to the next run), the red alert banner appearing over the
  video, staying through the alarm hold and hiding when the alarm clears, plain
  unmodified frames by default, upload file selection, canceled dialogs, Stop,
  window close, and error handling.

The tests never open a real webcam or play sound; sessions and the frontend
run with lightweight fakes, and the frontend tests use a hidden Tk window.

---

## Performance

Measured on the development machine (Intel Core i5 class CPU, Windows 11,
640x480 USB webcam, single process, CPU only):

| Stage | Time per frame |
| --- | --- |
| MediaPipe Face Landmarker detection | ~55–60 ms |
| EAR / MAR / head-ratio computation | < 1 ms |
| Tracker + threshold rules | ~1–2 ms |
| Frame to Tk image (PPM conversion) | ~7 ms |
| **Total pipeline** | **~65–70 ms (roughly 14–16 frames per second)** |

Starting a video or the webcam takes a few seconds while the MediaPipe model
loads; the window shows "Starting..." during that time. Uploaded videos are
played with best-effort timing at their own frame rate: slower machines may
play high-fps videos slightly below source speed because every frame is
analyzed, but detection timers still use the video's own timeline. An i5 /
8 GB machine handles this comfortably: everything runs on the CPU and no GPU
is touched.

---

## Troubleshooting

| Problem | What to try |
| --- | --- |
| `Could not open webcam 0 ...` | Close other apps using the camera (Teams, Zoom, browser tabs), check Windows camera privacy settings, or change `camera_index` in `drowsiness/config.py`. The first DirectShow open can take a few seconds |
| `Could not open video file` | The file is corrupt or uses an unsupported codec. Try an MP4 (H.264) or AVI file |
| No alarm sound | Check the system volume and output device. The app has no mute control; the red alert banner on the video is the only visual signal, and the beep and voice are the audible signals |
| Beeps sound but there is no spoken warning | Make sure `alarm_speech` is `True` in `Config` and check the console for an `[alarm] Speech output unavailable` message. On Windows the built-in speech voices and PowerShell must be available; on Linux install `spd-say` or `espeak` |
| `[alarm] Speech output unavailable (...); continuing with beeps only.` | The speech helper could not be started (no PowerShell / no installed voice / no speech tool). The message is printed once and the beep alarm keeps working. Fix the speech engine or set `alarm_speech = False` |
| `[alarm] Audio output unavailable (...); disabling sound.` | No audio device is available. Sound is disabled once and the app keeps playing the video; the detection engine still runs |
| Drowsiness is not detected | Face the camera, improve front lighting, avoid strong backlight. The face must be visible and reasonably front-facing; detection needs a sustained sign (eyes closed 2 s, yawning 3 s or head down 3 s) |
| Head nods are missed or trigger wrongly | The neutral head pose is learned during the first 30 face frames of each run. Click Stop and start again while sitting normally, and keep the camera position fixed |
| Video plays slower than expected | Every frame is analyzed on the CPU (~15 fps max on this machine), so 30 fps videos may play below source speed; timers still follow the video timeline |
| `Could not download the Face Landmarker model` | Internet is unavailable and `models/face_landmarker.task` is missing. Copy the file into `models/` manually or retry when online |
| `AttributeError: function 'free' not found` | You have `mediapipe==0.10.x` installed. Install the pinned version: `pip install -r requirements.txt` |
| `No module named tkinter` | The Python installation was built without Tcl/Tk. Install the standard python.org Python for Windows (Tcl/Tk is included) and recreate `.venv` |
| Window does not appear | Run the app from an interactive desktop session, not a remote service or background shell |

---

## Limitations and responsible use

- **Hand-tuned thresholds.** Alertness is decided by the fixed thresholds in
  `Config`, not by a model learned from labelled recordings of real drowsy
  drivers. Real-world performance will vary with people, lighting, cameras and
  behaviour; adjust the thresholds in `drowsiness/config.py` if needed.
- **Not a safety device.** The application is a demonstration and learning
  project. It must not be relied on to keep a driver awake. Pull over and rest
  when tired.
- **Single face, frontal view.** Only one face is tracked. Sunglasses, face
  coverings, hands on the face, extreme head rotation or a camera that is far
  away can degrade landmark accuracy.
- **Head pose is a calibrated cue.** The nod detector compares against a
  neutral baseline learned during the first 30 face frames of each run.
  Changing the camera mount, seat position or posture during a run can make it
  less accurate; stop and start the run again to recalibrate.
- **Speech output depends on the operating system.** The warning is generated
  by the system's built-in text-to-speech engine (Windows `System.Speech`
  through PowerShell, macOS `say`, Linux `spd-say` / `espeak`) in a separate
  helper process, so there is a short start-up delay before the first words
  play (roughly one second on Windows). Keep the phrase short. If no engine or
  voice is installed, the alarm still beeps and reports the problem once.
  Clicking Stop or closing the window stops the voice immediately, which can
  cut off a sentence that is still playing.
- **Tested configuration.** Windows 11, Python 3.11.9, the pinned versions in
  `requirements.txt`. Other platforms or versions will probably work, but are
  not verified here. The pre-built `.venv` is tied to this folder layout; if
  the project is moved or Python is uninstalled, recreate it with the
  commands above.
