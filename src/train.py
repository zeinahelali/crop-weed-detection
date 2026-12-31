"""D/E. Train the baseline and main models, tune on the validation set, track with MLflow.

Stages
------
tune   : for every model with `tune: true`, try each hyper-parameter combination of the
         grid once (one seed, fewer epochs) and keep the best by VALIDATION mAP50-95.
final  : train every model with its chosen settings once per seed (3 seeds), so results
         can be reported as mean +- standard deviation. The baseline keeps default settings.

The test set is never touched here: early stopping, tuning and model choice all use
the validation set only.

Every run is one MLflow run holding its parameters, per-epoch metrics, final validation
metrics, model size, plots and weights. Final runs also log an MLflow model, so the best
ones can be registered. A run index (outputs/run_index.json) lets an interrupted
pipeline resume without re-training finished runs.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import (
    ROOT,
    all_model_specs,
    build_model,
    clean_metric_name,
    out_dir,
    path,
    read_json,
    set_seed,
    setup_mlflow,
    write_json,
)


# --------------------------------------------------------------------------- run index
def _index_path(cfg):
    return out_dir(cfg) / "run_index.json"


def load_index(cfg) -> dict:
    return read_json(_index_path(cfg), default={})


def _save_entry(cfg, name: str, entry: dict) -> None:
    index = load_index(cfg)
    index[name] = entry
    write_json(_index_path(cfg), index)


# --------------------------------------------------------------------------- evaluation helper
def evaluate_split(weights: Path, cfg: dict, split: str, save_name: str, plots: bool = False) -> dict:
    """Run Ultralytics validation of a weights file on one split and return a flat metric dict."""
    from ultralytics import YOLO

    t = cfg["train"]
    model = YOLO(str(weights))
    kwargs = dict(
        data=str(path(cfg, "processed_dir") / "data.yaml"),
        split=split,
        imgsz=t["imgsz"],
        batch=t["batch"],
        plots=plots,
        verbose=False,
        project=str(path(cfg, "runs_dir") / f"eval_{split}"),
        name=save_name,
        exist_ok=True,
    )
    if t.get("device") is not None:
        kwargs["device"] = t["device"]
    m = model.val(**kwargs)

    p = f"{split}_"
    metrics = {
        p + "precision": float(m.box.mp),
        p + "recall": float(m.box.mr),
        p + "mAP50": float(m.box.map50),
        p + "mAP50_95": float(m.box.map),
        p + "inference_ms": float(m.speed.get("inference", np.nan)),
    }
    for i, cls_idx in enumerate(m.ap_class_index):
        name = cfg["classes"][int(cls_idx)]
        metrics[f"{p}AP50_{name}"] = float(m.box.ap50[i])
        metrics[f"{p}AP50_95_{name}"] = float(m.box.ap[i])
        metrics[f"{p}recall_{name}"] = float(m.box.r[i])
    metrics["_save_dir"] = str(m.save_dir)
    return metrics


def model_size(weights: Path, imgsz: int) -> dict:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    model = YOLO(str(weights)).model
    return {"params_M": get_num_params(model) / 1e6, "GFLOPs": float(get_flops(model, imgsz))}


# --------------------------------------------------------------------------- one training run
def train_one(
    cfg: dict,
    model_key: str,
    spec: dict,
    run_name: str,
    stage: str,
    seed: int,
    epochs: int,
    overrides: dict,
    log_model: bool = False,
) -> dict:
    """Train one model, log everything to MLflow and return its index entry."""
    index = load_index(cfg)
    if run_name in index and index[run_name].get("status") == "done":
        print(f"[skip] {run_name} already finished")
        return index[run_name]

    # Ultralytics ignores lr0 (and momentum) when optimizer is "auto", its default.
    # Refuse to run, so a learning-rate setting can never be silently ignored again.
    if {"lr0", "momentum"} & overrides.keys() and overrides.get("optimizer", "auto") == "auto":
        raise ValueError(f"{run_name}: lr0/momentum are ignored with optimizer=auto. Set tuning.fixed.optimizer in the config.")

    mlflow = setup_mlflow(cfg)
    set_seed(seed)
    t = cfg["train"]
    data_yaml = path(cfg, "processed_dir") / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError("Run the split first: python pipeline.py split")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"stage": stage, "model_key": model_key, "role": spec["role"]})
        params = {
            "model_key": model_key,
            "role": spec["role"],
            "architecture": spec.get("cfg") or spec["weights"],
            "pretrained_weights": spec.get("weights"),
            "seed": seed,
            "epochs": epochs,
            "imgsz": t["imgsz"],
            "batch": t["batch"],
            "patience": t["patience"],
            "split_seed": cfg["split"]["seed"],
            **{f"hp_{k}": v for k, v in overrides.items()},
        }
        mlflow.log_params(params)

        model = build_model(spec)
        train_kwargs = dict(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=t["imgsz"],
            batch=t["batch"],
            patience=t["patience"],
            workers=t["workers"],
            seed=seed,
            deterministic=True,
            project=str(path(cfg, "runs_dir")),
            name=run_name,
            exist_ok=True,
            plots=True,
            verbose=False,
            **overrides,
        )
        if t.get("device") is not None:
            train_kwargs["device"] = t["device"]
        model.train(**train_kwargs)
        save_dir = Path(model.trainer.save_dir)

        # Per-epoch curves (losses on train, metrics on validation).
        results_csv = save_dir / "results.csv"
        if results_csv.exists():
            hist = pd.read_csv(results_csv)
            hist.columns = [c.strip() for c in hist.columns]
            for _, row in hist.iterrows():
                step = int(row["epoch"])
                for col, val in row.items():
                    if col != "epoch" and pd.notna(val):
                        mlflow.log_metric(clean_metric_name(col), float(val), step=step)
            mlflow.log_metric("epochs_trained", int(hist["epoch"].max()))

        weights = save_dir / "weights" / "best.pt"
        if not weights.exists():
            weights = save_dir / "weights" / "last.pt"

        # Final validation metrics of the best checkpoint (used for tuning and model choice).
        val = evaluate_split(weights, cfg, "val", run_name)
        size = model_size(weights, t["imgsz"])
        mlflow.log_metrics({k: v for k, v in val.items() if not k.startswith("_")})
        mlflow.log_metrics(size)

        for f in sorted(save_dir.glob("*.png")) + sorted(save_dir.glob("*.jpg")):
            mlflow.log_artifact(str(f), artifact_path="plots")
        for f in ("results.csv", "args.yaml"):
            if (save_dir / f).exists():
                mlflow.log_artifact(str(save_dir / f))
        mlflow.log_artifact(str(weights), artifact_path="weights")

        model_uri = None
        if log_model:
            import logging

            from .mlflow_model import YoloDetector, model_signature

            # MLflow warns that pickled models can run code when loaded; ours are our own files.
            logging.getLogger("mlflow.pyfunc").setLevel(logging.ERROR)
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=YoloDetector(),
                signature=model_signature(),
                artifacts={"weights": str(weights)},
                code_paths=[str(ROOT / "src")],
                pip_requirements=["ultralytics", "pandas"],
            )
            model_uri = info.model_uri  # used by the registry step

        entry = {
            "status": "done",
            "run_id": run.info.run_id,
            "model_key": model_key,
            "role": spec["role"],
            "stage": stage,
            "seed": seed,
            "overrides": overrides,
            "weights": str(weights),
            "save_dir": str(save_dir),
            "logged_model": log_model,
            "model_uri": model_uri,
            **{k: v for k, v in val.items() if not k.startswith("_")},
            **size,
        }
    _save_entry(cfg, run_name, entry)
    print(f"[done] {run_name}: val mAP50={entry['val_mAP50']:.3f}  mAP50-95={entry['val_mAP50_95']:.3f}")
    return entry


# --------------------------------------------------------------------------- E. tuning
def run_tuning(cfg: dict) -> dict:
    tun = cfg["tuning"]
    grid_keys = list(tun["grid"])
    fixed = tun.get("fixed", {})  # e.g. optimizer: AdamW, the same for every combination
    best = {}
    rows = []
    for key, spec in all_model_specs(cfg).items():
        if not spec.get("tune"):
            continue
        for values in itertools.product(*(tun["grid"][k] for k in grid_keys)):
            grid_values = dict(zip(grid_keys, values))
            overrides = {**fixed, **grid_values}
            suffix = "_".join(f"{k}{v}" for k, v in grid_values.items())
            entry = train_one(
                cfg, key, spec, f"tune_{key}_{suffix}", "tuning", tun["seed"], tun["epochs"], overrides
            )
            rows.append({"model_key": key, **overrides, "val_mAP50": entry["val_mAP50"], "val_mAP50_95": entry["val_mAP50_95"]})
        table = pd.DataFrame([r for r in rows if r["model_key"] == key])
        winner = table.sort_values("val_mAP50_95", ascending=False).iloc[0]
        best[key] = {**fixed, **{k: winner[k].item() if hasattr(winner[k], "item") else winner[k] for k in grid_keys}}
        print(f"Best settings for {key} (by validation mAP50-95): {best[key]}")

    out = out_dir(cfg, "tuning")
    pd.DataFrame(rows).to_csv(out / "tuning_results.csv", index=False)
    write_json(out / "best_params.json", best)
    return best


# --------------------------------------------------------------------------- final training
def run_final(cfg: dict, include_ablation: bool = False) -> pd.DataFrame:
    best = read_json(out_dir(cfg, "tuning") / "best_params.json", default={})
    specs = all_model_specs(cfg, include_ablation)
    for key, spec in specs.items():
        source = spec.get("params_from", key)
        if spec.get("tune") or "params_from" in spec:
            if source not in best:
                raise RuntimeError(f"No tuned settings for {source}: run `python pipeline.py tune` first")
            overrides = best[source]
        else:
            overrides = {}  # baseline: library defaults, never tuned
        for seed in cfg["train"]["seeds"]:
            train_one(
                cfg,
                key,
                spec,
                f"final_{key}_seed{seed}",
                "final",
                seed,
                cfg["train"]["epochs"],
                overrides,
                log_model=spec["role"] in ("baseline", "main"),
            )
    return summarize_validation(cfg)


def final_runs(cfg: dict) -> pd.DataFrame:
    index = load_index(cfg)
    rows = [dict(run_name=k, **v) for k, v in index.items() if v.get("stage") == "final"]
    if not rows:
        raise RuntimeError("No final runs yet: run `python pipeline.py final` first")
    return pd.DataFrame(rows)


def mean_std_table(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """mean +- std across seeds for every metric that starts with prefix."""
    cols = [c for c in df.columns if c.startswith(prefix)] + ["params_M", "GFLOPs"]
    g = df.groupby(["model_key", "role"])[cols]
    table = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).join(g.size().rename("n_seeds"))
    return table.reset_index()


def summarize_validation(cfg: dict) -> pd.DataFrame:
    df = final_runs(cfg)
    table = mean_std_table(df, "val_").sort_values("val_mAP50_95_mean", ascending=False)
    out = out_dir(cfg, "final")
    table.to_csv(out / "val_summary.csv", index=False)

    # Model choice uses VALIDATION results only (the test set is still unseen).
    candidates = table[table["role"].isin(["baseline", "main"])]
    ranking = candidates["model_key"].tolist()
    write_json(out / "selection.json", {"criterion": "mean validation mAP50-95 over seeds", "ranking": ranking})
    print("\n=== Validation summary (mean over seeds) ===")
    print(table[["model_key", "val_mAP50_mean", "val_mAP50_95_mean", "val_mAP50_95_std", "params_M_mean"]].to_string(index=False))
    print("Ranking by validation mAP50-95:", ranking)
    return table
