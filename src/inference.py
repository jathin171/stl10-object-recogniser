"""Load the model once, predict on CPU. Flask code never touches the model directly."""
import time

import torch
import torch.nn.functional as F

from .config import load_config
from .model import build_model
from .preprocessing import load_image, resize_to_input, to_tensor

torch.set_grad_enabled(False)


class Predictor:
    def __init__(self, model_dir):
        self.cfg = load_config(model_dir)
        state = torch.load(self.cfg.weights_path, map_location="cpu", weights_only=True)
        self.model = build_model(state, len(self.cfg.classes))
        self.model(torch.zeros(1, 3, self.cfg.input_size, self.cfg.input_size))   # warm-up, so timings are fair

    @torch.inference_mode()
    def predict_image(self, img, top_k=3):
        t0 = time.perf_counter()
        x = to_tensor(img, self.cfg)
        t1 = time.perf_counter()
        probs = F.softmax(self.model(x).float(), dim=1)[0]
        t2 = time.perf_counter()
        order = torch.argsort(probs, descending=True).tolist()
        return {
            "label": self.cfg.classes[order[0]],
            "confidence": float(probs[order[0]]),
            "top_k": [{"label": self.cfg.classes[i], "probability": float(probs[i])} for i in order[:top_k]],
            "probabilities": {c: float(p) for c, p in zip(self.cfg.classes, probs.tolist())},
            "preprocess_ms": round((t1 - t0) * 1000, 2),
            "model_ms": round((t2 - t1) * 1000, 2),
        }

    def predict_bytes(self, data, top_k=3):
        img = load_image(data)
        out = self.predict_image(img, top_k)
        out["original_size"] = list(img.size)
        out["model_input"] = resize_to_input(img, self.cfg.input_size)
        return out
