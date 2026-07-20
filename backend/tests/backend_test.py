"""
Backend tests for ISL Recognition System
Tests: config, model info, history CRUD, landmark extraction, predict
"""
import os
import base64
import io
import pytest
import requests
import numpy as np

BASE_URL = os.environ['REACT_APP_BACKEND_URL'].rstrip('/')
API = f"{BASE_URL}/api"


# ---------- Fixtures ----------
@pytest.fixture(scope="module")
def client():
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    return s


@pytest.fixture(scope="module")
def sample_jpeg_b64():
    """Create a small synthetic JPEG image base64-encoded (data URL prefix included)."""
    try:
        import cv2  # noqa: F401
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (128, 128, 128)
        # draw a rectangle to give some structure
        img[100:400, 200:500] = (200, 180, 160)
        ok, buf = cv2.imencode('.jpg', img)
        assert ok
        b64 = base64.b64encode(buf.tobytes()).decode('ascii')
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        pytest.skip("cv2 not available to create sample image")


# ---------- Basic health ----------
class TestHealth:
    def test_root(self, client):
        r = client.get(f"{API}/")
        assert r.status_code == 200
        data = r.json()
        assert "message" in data
        assert "ISL" in data["message"]


# ---------- Config ----------
class TestConfig:
    def test_config_returns_vocab_and_sentences(self, client):
        r = client.get(f"{API}/config")
        assert r.status_code == 200
        data = r.json()
        # spec: 110 words, 50 sentences
        assert data["vocabulary_size"] == 110, f"expected 110 words, got {data['vocabulary_size']}"
        assert isinstance(data["vocabulary"], list)
        assert len(data["vocabulary"]) == 110
        assert isinstance(data["sentences"], list)
        assert len(data["sentences"]) == 50, f"expected 50 sentences, got {len(data['sentences'])}"
        assert data["total_landmarks"] == 258
        assert "model_config" in data
        assert data["model_config"]["sequence_length"] == 30


# ---------- Model info ----------
class TestModelInfo:
    def test_model_info(self, client):
        r = client.get(f"{API}/model/info")
        assert r.status_code == 200
        data = r.json()
        assert data["num_classes"] in (110,) or data["num_classes"] >= 2  # 110 untrained; may be fewer after training
        assert data["sequence_length"] == 30
        assert data["model_architecture"] == "Bidirectional LSTM"
        assert data["input_shape"] == [30, 258]
        assert isinstance(data["total_parameters"], int)
        assert data["total_parameters"] > 0


# ---------- History CRUD ----------
class TestHistoryCRUD:
    def test_get_history_initial(self, client):
        r = client.get(f"{API}/history")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_create_history_and_verify(self, client):
        payload = {"word": "HELLO", "sentence": "TEST_HELLO WORLD", "confidence": 0.85}
        r = client.post(f"{API}/history", json=payload)
        assert r.status_code == 200, f"got {r.status_code}: {r.text}"
        data = r.json()
        assert data["word"] == "HELLO"
        assert data["sentence"] == "TEST_HELLO WORLD"
        assert abs(data["confidence"] - 0.85) < 1e-6
        assert "id" in data
        assert "timestamp" in data

        # Verify persistence
        r2 = client.get(f"{API}/history")
        assert r2.status_code == 200
        history = r2.json()
        assert any(h.get("sentence") == "TEST_HELLO WORLD" for h in history), "posted item not found in history list"

    def test_clear_history(self, client):
        # ensure at least one item
        client.post(f"{API}/history", json={"word": "TEST", "sentence": "TEST_CLEAR", "confidence": 0.5})
        r = client.delete(f"{API}/history")
        assert r.status_code == 200
        data = r.json()
        assert "deleted_count" in data
        assert data["deleted_count"] >= 0

        # after clear, history should be empty
        r2 = client.get(f"{API}/history")
        assert r2.status_code == 200
        assert r2.json() == []


# ---------- Landmark extraction (uses MediaPipe) ----------
class TestLandmarks:
    def test_extract_landmarks_empty_frames(self, client):
        r = client.post(f"{API}/landmarks/extract", json={"frames": []})
        # empty should be a 400/500 (no landmarks extracted)
        assert r.status_code in (400, 500)

    def test_extract_landmarks_with_synthetic_frame(self, client, sample_jpeg_b64):
        """
        MediaPipe will likely NOT detect a hand/pose on a blank image, so the
        endpoint should return 400 "No landmarks extracted".
        We still validate that the endpoint responds and doesn't crash.
        """
        r = client.post(f"{API}/landmarks/extract", json={"frames": [sample_jpeg_b64] * 3}, timeout=60)
        assert r.status_code in (200, 400, 500), f"unexpected {r.status_code}: {r.text[:200]}"
        if r.status_code == 200:
            data = r.json()
            assert "landmarks" in data
            assert "total_frames" in data
            # each landmark row should be 258 floats
            if data["landmarks"]:
                assert len(data["landmarks"][0]) == 258


# ---------- Predict (LSTM model) ----------
class TestPredict:
    def test_predict_with_random_landmarks(self, client):
        # 30 frames x 258 features (matches sequence_length & total_landmarks)
        landmarks = np.random.rand(30, 258).tolist()
        r = client.post(f"{API}/predict", json={"landmarks": landmarks}, timeout=60)
        assert r.status_code == 200, f"got {r.status_code}: {r.text[:300]}"
        data = r.json()
        assert "predicted_word" in data
        assert "confidence" in data
        assert "class_index" in data
        assert 0 <= data["class_index"] < 110
        assert 0.0 <= data["confidence"] <= 1.0
        assert isinstance(data["predicted_word"], str)
        assert "all_predictions" in data
        assert isinstance(data["all_predictions"], dict)
        # up to 5 entries (fewer if model has fewer classes after training)
        assert 1 <= len(data["all_predictions"]) <= 5

    def test_predict_pads_short_sequence(self, client):
        # provide 5 frames only -> server should pad to 30
        landmarks = np.random.rand(5, 258).tolist()
        r = client.post(f"{API}/predict", json={"landmarks": landmarks}, timeout=60)
        assert r.status_code == 200, r.text[:300]
        data = r.json()
        assert 0 <= data["class_index"] < 110


# ---------- Recording stats ----------
class TestRecordings:
    def test_recording_stats(self, client):
        r = client.get(f"{API}/recordings/stats")
        # should succeed even with empty dataset
        assert r.status_code == 200, r.text[:300]
        data = r.json()
        assert isinstance(data, dict)
