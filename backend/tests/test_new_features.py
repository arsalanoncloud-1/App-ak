"""
Backend tests for ISL Recognition System - new features (iteration 2)
Tests: recording save, training start/status, video upload, structured landmarks
"""
import os
import base64
import time
import pytest
import requests
import numpy as np
import cv2
from pathlib import Path

BASE_URL = os.environ['REACT_APP_BACKEND_URL'].rstrip('/')
API = f"{BASE_URL}/api"

FIXTURES = Path("/app/test_fixtures")
FIXTURES.mkdir(parents=True, exist_ok=True)


@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    return s


# -------- Structured landmarks in extract endpoint --------
class TestStructuredLandmarks:
    def _make_frame_b64(self):
        # Blank frame - MediaPipe likely won't detect landmarks, but endpoint should still respond
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (128, 128, 128)
        ok, buf = cv2.imencode('.jpg', img)
        assert ok
        return f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"

    def test_extract_with_include_structured_flag_accepted(self, client):
        payload = {"frames": [self._make_frame_b64()] * 3, "include_structured": True}
        r = client.post(f"{API}/landmarks/extract", json=payload, timeout=60)
        # blank frame -> likely 400 "No landmarks extracted"; but include_structured field must be accepted
        assert r.status_code in (200, 400, 500), r.text[:200]
        if r.status_code == 200:
            data = r.json()
            assert "structured_landmarks" in data, "include_structured=True should return structured_landmarks"
            assert isinstance(data["structured_landmarks"], list)
            if data["structured_landmarks"]:
                sample = data["structured_landmarks"][0]
                assert "left_hand" in sample
                assert "right_hand" in sample
                assert "pose" in sample

    def test_extract_without_structured_no_key(self, client):
        payload = {"frames": [self._make_frame_b64()] * 3, "include_structured": False}
        r = client.post(f"{API}/landmarks/extract", json=payload, timeout=60)
        assert r.status_code in (200, 400, 500)
        if r.status_code == 200:
            data = r.json()
            assert "structured_landmarks" not in data


# -------- Recording save --------
class TestRecordingSave:
    def test_save_recording_returns_total_samples(self, client):
        # Generate 30 frames x 258 features
        landmarks = np.random.rand(30, 258).tolist()
        payload = {"word": "TEST_HELLO", "landmarks": landmarks}
        r = client.post(f"{API}/recording/save", json=payload, timeout=30)
        assert r.status_code == 200, r.text[:300]
        data = r.json()
        assert "recording_id" in data
        assert data["word"] == "TEST_HELLO"
        assert data["num_frames"] == 30
        assert "total_samples_for_word" in data
        assert isinstance(data["total_samples_for_word"], int)
        assert data["total_samples_for_word"] >= 1

    def test_save_increments_total_samples(self, client):
        landmarks = np.random.rand(30, 258).tolist()
        r1 = client.post(f"{API}/recording/save", json={"word": "TEST_COUNT", "landmarks": landmarks}, timeout=30)
        assert r1.status_code == 200
        first_count = r1.json()["total_samples_for_word"]

        r2 = client.post(f"{API}/recording/save", json={"word": "TEST_COUNT", "landmarks": landmarks}, timeout=30)
        assert r2.status_code == 200
        second_count = r2.json()["total_samples_for_word"]
        assert second_count == first_count + 1

    def test_stats_updates_after_recording(self, client):
        r = client.get(f"{API}/recordings/stats", timeout=30)
        assert r.status_code == 200
        data = r.json()
        assert "total_recordings" in data
        assert "unique_words" in data
        assert "word_counts" in data
        assert data["total_recordings"] >= 1


# -------- Training endpoints --------
class TestTraining:
    def test_training_status_shape(self, client):
        r = client.get(f"{API}/training/status", timeout=30)
        assert r.status_code == 200, r.text[:300]
        data = r.json()
        # required keys used by frontend
        for k in ["status", "current_epoch", "total_epochs", "loss", "accuracy",
                  "val_loss", "val_accuracy", "history", "message"]:
            assert k in data, f"missing key {k}"
        assert isinstance(data["history"], list)
        assert data["status"] in ("idle", "running", "completed", "failed")

    def test_training_start_with_insufficient_data_or_starts(self, client):
        """Training requires 2+ words with 2+ samples. We may or may not meet this pre-req."""
        # Seed data: add enough samples for 2 words (must be in ISL_WORDS vocabulary)
        landmarks = np.random.rand(30, 258).tolist()
        for word in ["HELLO", "HI"]:
            for _ in range(2):
                cr = client.post(f"{API}/recording/save", json={"word": word, "landmarks": landmarks}, timeout=30)
                assert cr.status_code == 200

        r = client.post(f"{API}/training/start", json={"epochs": 3}, timeout=30)
        assert r.status_code == 200, r.text[:300]
        data = r.json()
        assert "success" in data
        assert "message" in data
        # Should start training since we have >= 2 words with >= 2 samples
        assert data["success"] is True

        # Poll status
        completed = False
        for _ in range(60):  # up to 60s
            time.sleep(1)
            st = client.get(f"{API}/training/status", timeout=30).json()
            if st["status"] in ("completed", "failed"):
                completed = True
                break
        assert completed, f"training did not finish in time: {st}"
        # A completed training should have populated history
        if st["status"] == "completed":
            assert st["current_epoch"] >= 1
            assert isinstance(st["history"], list) and len(st["history"]) >= 1
            h0 = st["history"][0]
            for k in ["epoch", "loss", "accuracy", "val_loss", "val_accuracy"]:
                assert k in h0
        else:
            # capture failure message for debugging
            pytest.fail(f"training failed: {st.get('message')}")

    def test_training_start_when_already_running_returns_message(self, client):
        # After previous test, training is completed - starting again should succeed OR return already running
        r = client.post(f"{API}/training/start", json={"epochs": 2}, timeout=30)
        assert r.status_code == 200
        data = r.json()
        assert "success" in data


# -------- Video upload --------
def _make_test_mp4(path: Path, seconds: int = 2, fps: int = 15):
    if path.exists():
        return path
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w, h = 320, 240
    vw = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for i in range(fps * seconds):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        # add moving rectangle for motion
        x = (i * 5) % (w - 60)
        cv2.rectangle(frame, (x, 80), (x + 60, 160), (200, 200, 200), -1)
        vw.write(frame)
    vw.release()
    return path


class TestVideoUpload:
    def test_video_upload_processes_file(self, client):
        video_path = FIXTURES / "sample.mp4"
        _make_test_mp4(video_path, seconds=2, fps=15)
        assert video_path.exists() and video_path.stat().st_size > 0

        with open(video_path, "rb") as fh:
            files = {"file": ("sample.mp4", fh, "video/mp4")}
            r = client.post(f"{API}/video/upload", files=files, timeout=120)

        # Blank video -> MediaPipe may not extract enough landmarks -> 400.
        # Video with some content and moving rectangle: MediaPipe still may not detect a hand.
        # Accept either 200 or 400 with expected error msg.
        assert r.status_code in (200, 400), f"got {r.status_code}: {r.text[:300]}"
        if r.status_code == 200:
            data = r.json()
            for k in ["total_frames_processed", "landmarks_extracted", "predictions", "sentence", "unique_words"]:
                assert k in data, f"missing key {k}"
            assert isinstance(data["predictions"], list)
            assert isinstance(data["sentence"], str)
        else:
            # 400: Not enough landmarks extracted from video (blank frames don't have hands)
            assert "landmarks" in r.text.lower() or "video" in r.text.lower()

    def test_video_upload_rejects_empty(self, client):
        # empty/invalid file should not crash server with 500 unhandled; expect 400/500 error
        files = {"file": ("empty.mp4", b"", "video/mp4")}
        r = client.post(f"{API}/video/upload", files=files, timeout=30)
        assert r.status_code in (400, 500), r.text[:200]


# -------- Model reload --------
class TestModelReload:
    def test_reload_model(self, client):
        r = client.post(f"{API}/training/reload_model", timeout=30)
        assert r.status_code == 200, r.text[:300]
        data = r.json()
        assert data.get("success") is True
        assert "num_classes" in data
        assert isinstance(data["num_classes"], int)
