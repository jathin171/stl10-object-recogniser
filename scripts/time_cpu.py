"""Measure CPU time for one prediction on this machine. Usage: python scripts/time_cpu.py [image_path]"""
import os
import platform
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.inference import Predictor  # noqa: E402

predictor = Predictor(os.environ.get("MODEL_DIR", os.path.join(ROOT, "model")))
if len(sys.argv) > 1:
    data = open(sys.argv[1], "rb").read()
else:
    import io
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), (100, 140, 180)).save(buf, format="JPEG")
    data = buf.getvalue()

for _ in range(5):
    predictor.predict_bytes(data)                 # warm-up
times = []
for _ in range(50):
    t0 = time.perf_counter()
    predictor.predict_bytes(data)                 # decode + preprocess + model, as in a request
    times.append((time.perf_counter() - t0) * 1000)
times.sort()
print(f"Machine: {platform.platform()} | {platform.processor() or platform.machine()} | torch {torch.__version__} | threads {torch.get_num_threads()}")
print(f"One prediction on CPU, 50 runs: median {statistics.median(times):.1f} ms, "
      f"95th percentile {times[int(0.95 * len(times)) - 1]:.1f} ms, min {times[0]:.1f} ms")
