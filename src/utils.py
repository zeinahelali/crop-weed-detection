"""Shared helpers: configuration, paths, seeding, MLflow setup and small JSON utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]  # repository root
IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------- config
def _deep_merge(base: dict, override: dict) -> dict:
    """Return base updated with override; nested dicts are merged, other values replaced."""
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path = "configs/config.yaml") -> dict:
    """Load a YAML config. A config may name a `base` config that it overrides."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = _deep_merge(base, cfg)
    cfg["_config_path"] = str(path)
    return cfg


def path(cfg: dict, key: str) -> Path:
    """Absolute path for an entry of cfg['paths'], created if missing."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def out_dir(cfg: dict, *parts: str) -> Path:
    """A sub-folder of the outputs directory, created if missing."""
    p = path(cfg, "outputs_dir").joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- reproducibility
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- json helpers
def read_json(p: Path, default=None):
    p = Path(p)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def write_json(p: Path, data) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(data, f, indent=2, default=str)


# --------------------------------------------------------------------------- models
def register_custom_modules() -> None:
    """Make CBAM usable in model YAML files.

    Ultralytics ships a CBAM module but its YAML parser only looks up names that are
    imported in ultralytics.nn.tasks. Adding CBAM there lets our YAML files use it.
    Saved checkpoints keep a reference to the original class, so loading them needs nothing extra.
    """
    import ultralytics.nn.tasks as tasks
    from ultralytics.nn.modules.conv import CBAM

    tasks.CBAM = CBAM


def build_model(spec: dict):
    """Create a YOLO model from a model entry of the config.

    - weights only (e.g. yolov8n.pt): a standard COCO-pretrained model.
    - cfg + weights: our custom architecture, with every layer whose name and shape
      match copied from the pretrained weights (the backbone), the rest trained from scratch.
    """
    from ultralytics import YOLO

    register_custom_modules()
    if spec.get("cfg"):
        model = YOLO(str(ROOT / spec["cfg"]))
        if spec.get("weights"):
            model.load(spec["weights"])
        return model
    return YOLO(spec["weights"])


def all_model_specs(cfg: dict, include_ablation: bool = False) -> dict:
    specs = dict(cfg["models"])
    if include_ablation:
        specs.update(cfg.get("ablation_models", {}))
    return specs


# --------------------------------------------------------------------------- MLflow
def setup_mlflow(cfg: dict):
    """Point MLflow at a local SQLite database (needed for the Model Registry)."""
    import mlflow

    # Stop Ultralytics from creating its own MLflow runs: we log everything ourselves.
    from ultralytics import settings

    settings.update({"mlflow": False})

    db = ROOT / cfg["mlflow"]["tracking_db"]
    mlflow.set_tracking_uri(f"sqlite:///{db}")
    name = cfg["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = ROOT / cfg["mlflow"]["artifacts_dir"]
        artifacts.mkdir(parents=True, exist_ok=True)
        mlflow.create_experiment(name, artifact_location=artifacts.as_uri())
    mlflow.set_experiment(name)
    return mlflow


def clean_metric_name(name: str) -> str:
    """Ultralytics metric names such as 'metrics/mAP50(B)' are not valid MLflow keys."""
    name = name.strip().replace("metrics/", "val_").replace("(B)", "")
    name = name.replace("mAP50-95", "mAP50_95").replace("/", "_")
    return "".join(c if c.isalnum() or c in "_-." else "_" for c in name)
