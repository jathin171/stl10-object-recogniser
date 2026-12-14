"""Parity: the app must reproduce the notebook's probabilities for the same inputs (brief, Milestone 3).
The notebook export writes model/parity/input_*.png and model/parity/expected.json."""
import io
import json
import os

import pytest

TOLERANCE = 1e-3   # agreement to three decimal places


def test_parity_with_notebook(client, model_dir):
    path = os.path.join(model_dir, "parity", "expected.json")
    if not os.path.exists(path):
        pytest.skip("No parity reference in model/parity/ (it is written by the final notebook's export cell)")
    expected = json.load(open(path))
    classes = json.load(open(os.path.join(model_dir, "classes.json")))
    for item in expected["inputs"]:
        data = open(os.path.join(model_dir, "parity", item["file"]), "rb").read()
        r = client.post("/api/predict", data={"image": (io.BytesIO(data), item["file"])},
                        content_type="multipart/form-data")
        assert r.status_code == 200
        got = [r.get_json()["probabilities"][c] for c in classes]
        diff = max(abs(a - b) for a, b in zip(got, item["probs"]))
        assert diff < TOLERANCE, f"{item['file']}: max difference {diff:.2e}"
