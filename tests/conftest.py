import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
V4 = next((p for p in (REPO / "runs" / "v4_colab", REPO / "results" / "v4_colab") if p.is_dir()),
          REPO / "runs" / "v4_colab")

# Tests run offline against the prefetched HF cache (lkv prefetch).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def pytest_collection_modifyitems(config, items):
    gpu = pytest.mark.skip(reason="needs a GPU")
    try:
        import torch
        has_gpu = torch.cuda.is_available()
    except Exception:
        has_gpu = False
    for it in items:
        if "gpu" in it.keywords and not has_gpu:
            it.add_marker(gpu)
        if "data" in it.keywords and not (V4 / "scores").is_dir():
            it.add_marker(pytest.mark.skip(reason="runs/v4_colab (with scores/) not available"))
        if "results" in it.keywords and not (V4 / "rows").is_dir():
            it.add_marker(pytest.mark.skip(reason="v4_colab rows not available in runs/ or results/"))


@pytest.fixture(scope="session")
def cfg():
    from lkv.config import load_config
    return load_config("v4_repro_fresh")


@pytest.fixture(scope="session")
def rt(cfg):
    from lkv.runtime import Runtime
    return Runtime(cfg, load_model=False)
