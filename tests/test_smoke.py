"""Smoke tests: the app starts, predicts on valid images, and refuses invalid input with a message."""
import io
import json
import os

import numpy as np
from PIL import Image


def _png(size=(200, 150), mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4, "L": 1}[mode]
    arr = rng.integers(0, 256, (size[1], size[0], channels), dtype=np.uint8).squeeze()
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, format="PNG")
    return buf.getvalue()


def _post(client, data, name="x.png", route="/api/predict"):
    return client.post(route, data={"image": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Educational prototype" in r.data


def test_valid_image_returns_probabilities(client, model_dir):
    r = _post(client, _png())
    assert r.status_code == 200
    out = r.get_json()
    classes = json.load(open(os.path.join(model_dir, "classes.json")))
    assert out["label"] in classes
    assert abs(sum(out["probabilities"].values()) - 1) < 1e-4
    assert 0 <= out["confidence"] <= 1


def test_html_result_page(client):
    r = _post(client, _png(), route="/predict")
    assert r.status_code == 200 and b"Prediction:" in r.data and b"Confidence:" in r.data


def test_rgba_and_grayscale_accepted(client):
    assert _post(client, _png(mode="RGBA")).status_code == 200
    assert _post(client, _png(mode="L")).status_code == 200


def test_jpeg_accepted(client):
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (120, 80, 40)).save(buf, format="JPEG")
    assert _post(client, buf.getvalue(), "photo.jpg").status_code == 200


def test_empty_file_rejected(client):
    r = _post(client, b"", "empty.png")
    assert r.status_code == 400 and "empty" in r.get_json()["error"]


def test_text_file_rejected(client):
    r = _post(client, b"this is not an image", "notes.txt")
    assert r.status_code == 400 and "not an image" in r.get_json()["error"]


def test_no_file_rejected(client):
    r = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and "No file" in r.get_json()["error"]


def test_html_error_message_shown(client):
    r = _post(client, b"garbage", "bad.jpg", route="/predict")
    assert r.status_code == 400 and b"not an image" in r.data


def test_oversized_upload_rejected(client):
    r = _post(client, b"0" * (11 * 1024 * 1024), "huge.png")
    assert r.status_code == 413


def test_refresh_of_result_page_redirects_home(client):
    r = client.get("/predict")
    assert r.status_code == 302 and r.headers["Location"].endswith("/")
