"""Tests for model management and the MediaPipe Face Landmarker wrapper.

The real-face tests use the small bundled portrait in ``tests/assets`` and are
skipped automatically if the model file has not been downloaded yet.
"""
from __future__ import annotations

import contextlib
import http.server
import io
import tempfile
import threading
import unittest
from pathlib import Path

import cv2
import numpy as np

from drowsiness.config import Config
from drowsiness.landmarks import MODEL_URL, FaceLandmarker, ensure_model
from drowsiness.metrics import compute_raw_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(Config().landmark_model_path)
FACE_IMAGE = PROJECT_ROOT / "tests" / "assets" / "test_face.jpg"


class _ModelHandler(http.server.BaseHTTPRequestHandler):
    body = b"\x00model-bytes" * 12000                 # ~156 KB, several read chunks

    def do_GET(self):                                  # noqa: N802 (stdlib name)
        if self.path == "/model.task":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(self.body)))
            self.end_headers()
            self.wfile.write(self.body)
        else:
            self.send_error(404, "not found")

    def log_message(self, *args):                      # keep test output quiet
        pass


class EnsureModelTests(unittest.TestCase):
    def test_existing_model_is_reused_without_network(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            path = Path(tmp_name) / "model.task"
            path.write_bytes(b"already here")
            result = ensure_model(path, url="http://127.0.0.1:1/never-used")
            self.assertEqual(result, path)
            self.assertEqual(path.read_bytes(), b"already here")

    def test_missing_model_is_downloaded_with_progress(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/model.task"

        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            path = tmp / "nested" / "dir" / "model.task"
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                result = ensure_model(path, url=url, verbose=True)
            self.assertEqual(result, path)
            self.assertEqual(path.read_bytes(), _ModelHandler.body)
            self.assertFalse(path.with_name(path.name + ".download").exists())
            self.assertIn("Downloading", captured.getvalue())
            self.assertIn("Model saved", captured.getvalue())

    def test_failed_download_raises_helpful_error_and_leaves_no_partial_file(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ModelHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}/missing.task"

        with tempfile.TemporaryDirectory() as tmp_name:
            path = Path(tmp_name) / "model.task"
            with self.assertRaises(RuntimeError) as ctx:
                ensure_model(path, url=url, verbose=False)
            self.assertIn("Could not download", str(ctx.exception))
            self.assertFalse(path.exists())
            self.assertFalse(path.with_name(path.name + ".download").exists())

    def test_unsupported_url_scheme_is_wrapped(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            path = Path(tmp_name) / "model.task"
            with self.assertRaises(RuntimeError):
                ensure_model(path, url="not-a-valid-url", verbose=False)

    def test_empty_model_file_is_treated_as_missing(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            path = Path(tmp_name) / "model.task"
            path.write_bytes(b"")
            with self.assertRaises(RuntimeError):
                ensure_model(path, url="not-a-valid-url", verbose=False)


@unittest.skipUnless(MODEL_PATH.is_file() and FACE_IMAGE.is_file(),
                     "Face Landmarker model or test face image is not available")
class FaceLandmarkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = cv2.imread(str(FACE_IMAGE))
        assert cls.image is not None, "test face image could not be read"
        cls.face = FaceLandmarker(MODEL_PATH)
        cls._ts = 1000

    @classmethod
    def tearDownClass(cls):
        cls.face.close()

    def detect(self, image):
        FaceLandmarkerTests._ts += 33
        return self.face.detect(image, FaceLandmarkerTests._ts)

    def test_model_constants(self):
        self.assertTrue(MODEL_URL.endswith("/face_landmarker/float16/1/face_landmarker.task"))
        self.assertGreater(MODEL_PATH.stat().st_size, 1_000_000)

    def test_returns_478_normalised_landmarks(self):
        landmarks = self.detect(self.image)
        self.assertIsNotNone(landmarks)
        self.assertEqual(landmarks.shape, (478, 3))
        self.assertEqual(landmarks.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(landmarks)))
        self.assertTrue(np.all((landmarks[:, 0] > 0.0) & (landmarks[:, 0] < 1.0)))
        self.assertTrue(np.all((landmarks[:, 1] > 0.0) & (landmarks[:, 1] < 1.0)))

    def test_real_face_measurements_are_physiologically_plausible(self):
        landmarks = self.detect(self.image)
        h, w = self.image.shape[:2]
        points = landmarks[:, :2] * np.array([w, h], dtype=np.float32)
        raw = compute_raw_metrics(points)
        # Open eyes, relaxed closed mouth, upright head (portrait in test assets).
        self.assertGreater(raw.ear, 0.25)
        self.assertLess(raw.ear, 0.42)
        self.assertGreater(raw.mar, 0.02)
        self.assertLess(raw.mar, 0.35)
        self.assertGreater(raw.head_ratio, 0.30)
        self.assertLess(raw.head_ratio, 0.45)

    def test_returns_none_without_a_face(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertIsNone(self.detect(blank))
        noise = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
        self.assertIsNone(self.detect(noise))

    def test_tracks_a_sequence_with_increasing_timestamps(self):
        results = []
        video = FaceLandmarker(MODEL_PATH)
        try:
            for timestamp_ms in (0, 33, 66, 100, 133):
                landmarks = video.detect(self.image, timestamp_ms)
                self.assertIsNotNone(landmarks)
                self.assertEqual(landmarks.shape, (478, 3))
                results.append(landmarks)
        finally:
            video.close()
        # Tracking is stable on a static face.
        self.assertLess(float(np.abs(results[0] - results[-1]).max()), 0.01)
        self.assertLess(float(np.abs(results[0][:, :2] - results[1][:, :2]).max()), 0.01)

    def test_close_is_harmless_and_detect_after_close_raises(self):
        landmarker = FaceLandmarker(MODEL_PATH)
        self.assertIsNotNone(landmarker.detect(self.image, 0))
        landmarker.close()
        self.assertIsNone(landmarker._landmarker)
        with self.assertRaises(RuntimeError):
            landmarker.detect(self.image, 33)
        landmarker.close()                                 # closing twice is harmless


if __name__ == "__main__":
    unittest.main()
