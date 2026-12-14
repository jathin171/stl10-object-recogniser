import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MODEL_DIR = os.environ.setdefault("MODEL_DIR", os.path.join(ROOT, "model"))


@pytest.fixture(scope="session")
def client():
    from src.config import ConfigError, load_config
    try:
        load_config(MODEL_DIR)
    except ConfigError as e:
        pytest.skip(f"No exported model available: {e}")
    import app as app_module
    app_module.app.config["TESTING"] = True
    return app_module.app.test_client()


@pytest.fixture(scope="session")
def model_dir():
    return MODEL_DIR
