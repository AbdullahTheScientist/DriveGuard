"""MediaPipe Face Landmarker wrapper (Tasks API, CPU only).

The landmarker model (``face_landmarker.task``, ~3.8 MB) is downloaded once
into ``models/`` if missing and reused afterwards.  Detection runs on the CPU
with the lightweight "float16" model; no GPU is required.
"""
from __future__ import annotations

import contextlib
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@contextlib.contextmanager
def _silence_native_stderr():
    """Hide harmless C-level INFO logs printed by the runtime on first load.

    The inference runtime writes a dozen "INFO: [environment.cc...]" lines
    straight to file descriptor 2 when the model is created.  They are not
    errors, but they look alarming in the console.  Python-level redirection
    cannot catch them, so file descriptor 2 is briefly pointed at the null
    device.  If that is not possible the context manager does nothing.
    """
    try:
        sys.stderr.flush()
        saved_fd = os.dup(2)
    except (OSError, AttributeError, ValueError):
        yield
        return
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        os.close(saved_fd)
        yield
        return
    try:
        os.dup2(devnull_fd, 2)
        yield
    finally:
        try:
            sys.stderr.flush()
            os.dup2(saved_fd, 2)
        finally:
            os.close(saved_fd)
            os.close(devnull_fd)


def ensure_model(model_path: str | Path, url: str = MODEL_URL, verbose: bool = True) -> Path:
    """Return the local model path, downloading the model if it is missing."""
    path = Path(model_path)
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".download")
    if verbose:
        print(f"[setup] Downloading Face Landmarker model -> {path}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, open(tmp, "wb") as out:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            next_report = 0.25
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if verbose and total and done / total >= next_report:
                    print(f"[setup]   {done / total:.0%}")
                    next_report += 0.25
        tmp.replace(path)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        # urllib error objects (e.g. HTTPError) own a socket; close it.
        if hasattr(exc, "close"):
            try:
                exc.close()
            except Exception:
                pass
        raise RuntimeError(
            f"Could not download the Face Landmarker model from {url} ({exc}). "
            f"Check your internet connection or copy face_landmarker.task to {path}."
        ) from exc
    if verbose:
        print(f"[setup] Model saved ({path.stat().st_size / 1e6:.1f} MB)")
    return path


class FaceLandmarker:
    """Thin wrapper around MediaPipe's video-mode Face Landmarker.

    Pass strictly increasing timestamps in milliseconds to :meth:`detect`.
    """

    def __init__(self, model_path: str | Path):
        model_file = ensure_model(model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        with _silence_native_stderr():
            self._landmarker: vision.FaceLandmarker | None = (
                vision.FaceLandmarker.create_from_options(options)
            )

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """Return an ``(N, 3)`` array of normalised landmarks for the first face.

        Coordinates are ``x, y`` in ``[0, 1]`` (relative to frame width/height)
        and ``z`` is the relative depth. Returns ``None`` when no face is found.
        """
        if self._landmarker is None:
            raise RuntimeError("FaceLandmarker has already been closed")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, int(timestamp_ms))

        if not result.face_landmarks:
            return None

        face = result.face_landmarks[0]
        return np.array([(lm.x, lm.y, lm.z) for lm in face], dtype=np.float32)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None