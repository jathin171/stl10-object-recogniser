"""Flask routes only. All model code lives in src/."""
import base64
import io
import os

from flask import Flask, jsonify, redirect, render_template, request, url_for

from src.inference import Predictor
from src.preprocessing import InvalidImage

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
MAX_UPLOAD_MB = 10
LOW_CONFIDENCE = 0.5          # display rule only: below this the page warns the user

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
predictor = Predictor(MODEL_DIR)


def _read_upload():
    file = request.files.get("image")
    if file is None or file.filename == "":
        raise InvalidImage("No file was chosen. Please choose an image.")
    return file.read()


def _thumbnail(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _page(**kw):
    return render_template("index.html", info=predictor.cfg.info, classes=predictor.cfg.classes,
                           low_conf=LOW_CONFIDENCE, max_mb=MAX_UPLOAD_MB, **kw)


@app.get("/")
def index():
    return _page()


@app.get("/predict")
def predict_refresh():
    # Refreshing the result page sends a GET here; go back to the upload page instead of an error.
    return redirect(url_for("index"))


@app.post("/predict")
def predict():
    try:
        out = predictor.predict_bytes(_read_upload())
    except InvalidImage as e:
        return _page(error=str(e)), 400
    out["preview"] = _thumbnail(out.pop("model_input"))
    return _page(result=out)


@app.post("/api/predict")
def api_predict():
    try:
        out = predictor.predict_bytes(_read_upload())
    except InvalidImage as e:
        return jsonify(error=str(e)), 400
    out.pop("model_input")
    return jsonify(out)


@app.errorhandler(413)
def too_large(_):
    msg = f"The file is larger than {MAX_UPLOAD_MB} MB. Please choose a smaller image."
    if request.path.startswith("/api/"):
        return jsonify(error=msg), 413
    return _page(error=msg), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))   # 5001: macOS AirPlay Receiver already uses 5000
    print(f"Open http://127.0.0.1:{port} in your browser")
    app.run(host="127.0.0.1", port=port, debug=False)
