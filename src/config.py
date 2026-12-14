"""Load everything training decided from the exported files. Nothing here is retyped by hand."""
import json
import os
from dataclasses import dataclass, field


class ConfigError(RuntimeError):
    pass


@dataclass
class ModelConfig:
    model_dir: str
    weights_path: str
    input_size: int
    mean: list
    std: list
    classes: list
    info: dict = field(default_factory=dict)   # everything else in config.json, shown in the interface


def _first(cfg, *keys):
    for k in keys:
        if k in cfg:
            return cfg[k]
    return None


def load_config(model_dir):
    cfg_path = os.path.join(model_dir, "config.json")
    cls_path = os.path.join(model_dir, "classes.json")
    for p in (cfg_path, cls_path):
        if not os.path.exists(p):
            raise ConfigError(f"Missing {p}. Copy the exported files from Colab into {model_dir}/ (see README).")
    with open(cfg_path) as f:
        cfg = json.load(f)
    with open(cls_path) as f:
        classes = json.load(f)

    # Key names differ between the Milestone 2 export and the final notebook export; both are accepted.
    mean = _first(cfg, "normalisation_mean", "mean")
    std = _first(cfg, "normalisation_std", "std")
    size = _first(cfg, "input_size")
    missing = [n for n, v in [("normalisation mean", mean), ("normalisation std", std), ("input_size", size)] if v is None]
    if missing:
        raise ConfigError(f"config.json is missing: {', '.join(missing)}")
    if len(mean) != 3 or len(std) != 3:
        raise ConfigError("mean and std must each have 3 values (RGB)")
    if "classes" in cfg and cfg["classes"] != classes:
        raise ConfigError("config.json and classes.json disagree on the class order")

    weights = cfg.get("weights_file")
    if weights is None:
        weights = next((w for w in ("model.pt", "best_model.pt") if os.path.exists(os.path.join(model_dir, w))), None)
    if weights is None or not os.path.exists(os.path.join(model_dir, weights)):
        raise ConfigError(f"No weights file found in {model_dir}/ (expected model.pt or best_model.pt)")

    return ModelConfig(model_dir=model_dir, weights_path=os.path.join(model_dir, weights),
                       input_size=int(size), mean=[float(v) for v in mean], std=[float(v) for v in std],
                       classes=list(classes), info=cfg)
