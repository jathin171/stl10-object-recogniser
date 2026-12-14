"""Print the parity table for the Milestone 3 document: notebook vs app probabilities for the same inputs.
Usage: python scripts/parity_report.py"""
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("MODEL_DIR", os.path.join(ROOT, "model"))
import app as app_module  # noqa: E402

model_dir = os.environ["MODEL_DIR"]
ref = json.load(open(os.path.join(model_dir, "parity", "expected.json")))
classes = json.load(open(os.path.join(model_dir, "classes.json")))
client = app_module.app.test_client()

print("| Input | True class | Top class (notebook) | p (notebook) | Top class (app) | p (app) | Max abs. difference (10 classes) |")
print("|---|---|---|---|---|---|---|")
worst = 0.0
for item in ref["inputs"]:
    data = open(os.path.join(model_dir, "parity", item["file"]), "rb").read()
    out = client.post("/api/predict", data={"image": (io.BytesIO(data), item["file"])},
                      content_type="multipart/form-data").get_json()
    app_p = [out["probabilities"][c] for c in classes]
    nb_p = item["probs"]
    i_nb = max(range(len(nb_p)), key=nb_p.__getitem__)
    i_app = max(range(len(app_p)), key=app_p.__getitem__)
    d = max(abs(a - b) for a, b in zip(app_p, nb_p))
    worst = max(worst, d)
    print(f"| {item['file']} | {item['true_label']} | {classes[i_nb]} | {nb_p[i_nb]:.4f} | {classes[i_app]} | {app_p[i_app]:.4f} | {d:.1e} |")
print(f"\nWorst difference: {worst:.1e} -> {'PASS' if worst < 1e-3 else 'FAIL'} (tolerance 1e-3)")
