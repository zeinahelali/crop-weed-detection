"""F. Test once: final evaluation on the held-out test set, plus an error analysis.

* Every final run (each model x each seed) is evaluated on the test set exactly once.
  A lock file records this; running the step again needs --force and is recorded too,
  so nobody can quietly tune on the test set.
* Results are reported as mean +- standard deviation over the seeds.
* The error analysis looks at the individual test images the chosen model gets wrong:
  missed plants, false alarms and crop/weed mix-ups, and whether misses are small objects.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .train import evaluate_split, final_runs, load_index, mean_std_table, _save_entry
from .utils import out_dir, path, read_json, setup_mlflow, write_json


# --------------------------------------------------------------------------- helpers
def read_gt(label_file: Path, w: int, h: int) -> np.ndarray:
    """Ground-truth boxes of one image as rows (class, x1, y1, x2, y2) in pixels."""
    rows = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                c, xc, yc, bw, bh = int(float(p[0])), *map(float, p[1:])
                rows.append([c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h])
    return np.array(rows, dtype=float).reshape(-1, 5)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N,4) and every box in b (M,4), format x1 y1 x2 y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(gt: np.ndarray, pred: np.ndarray, iou_thr: float):
    """Greedy matching of predictions to ground truth (highest IoU first).

    Returns a list of (gt_index or None, pred_index or None, kind) with kind in
    TP (right class), CONFUSION (box found, wrong class), FN (missed), FP (false alarm).
    """
    iou = box_iou(gt[:, 1:], pred[:, 1:5])
    pairs = sorted(((iou[i, j], i, j) for i in range(len(gt)) for j in range(len(pred)) if iou[i, j] >= iou_thr), reverse=True)
    used_g, used_p, out = set(), set(), []
    for _, i, j in pairs:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        out.append((i, j, "TP" if int(gt[i, 0]) == int(pred[j, 0]) else "CONFUSION"))
    out += [(i, None, "FN") for i in range(len(gt)) if i not in used_g]
    out += [(None, j, "FP") for j in range(len(pred)) if j not in used_p]
    return out


# --------------------------------------------------------------------------- test once
def run_test(cfg: dict, force: bool = False) -> pd.DataFrame:
    test_out = out_dir(cfg, "test")
    lock = test_out / "TEST_LOCK.json"
    history = read_json(lock, default={"evaluations": []})
    if history["evaluations"] and not force:
        raise RuntimeError(
            "The test set has already been used (see outputs/test/TEST_LOCK.json). "
            "Re-running is only allowed with --force and is recorded in the lock file."
        )

    mlflow = setup_mlflow(cfg)
    runs = final_runs(cfg)
    index = load_index(cfg)
    for _, r in runs.iterrows():
        test = evaluate_split(Path(r["weights"]), cfg, "test", r["run_name"], plots=True)
        save_dir = Path(test.pop("_save_dir"))
        with mlflow.start_run(run_id=r["run_id"]):
            mlflow.log_metrics(test)
            for f in sorted(save_dir.glob("*.png")):
                mlflow.log_artifact(str(f), artifact_path="test_plots")
        entry = index[r["run_name"]]
        entry.update(test)
        _save_entry(cfg, r["run_name"], entry)
        print(f"[test] {r['run_name']}: mAP50={test['test_mAP50']:.3f}  mAP50-95={test['test_mAP50_95']:.3f}")

    runs = final_runs(cfg)
    table = mean_std_table(runs, "test_").sort_values("test_mAP50_95_mean", ascending=False)
    table.to_csv(test_out / "test_summary.csv", index=False)
    (test_out / "test_summary.md").write_text(pretty_table(table))
    runs.to_csv(test_out / "all_final_runs.csv", index=False)
    print("\n=== Test results (mean +- std over seeds) ===")
    print(pretty_table(table))

    # Error analysis of the model chosen on the validation set.
    selection = read_json(out_dir(cfg, "final") / "selection.json")
    chosen_key = selection["ranking"][0]
    chosen = runs[runs["model_key"] == chosen_key].sort_values("val_mAP50_95", ascending=False).iloc[0]
    errors = error_analysis(cfg, Path(chosen["weights"]), chosen["run_name"])

    with mlflow.start_run(run_name="test_summary"):
        mlflow.set_tags({"stage": "test_summary"})
        mlflow.log_artifact(str(test_out / "test_summary.csv"))
        mlflow.log_artifact(str(test_out / "test_summary.md"))
        for f in (test_out / "error_analysis").glob("*"):
            mlflow.log_artifact(str(f), artifact_path="error_analysis")
        for _, row in table.iterrows():
            mlflow.log_metric(f"{row['model_key']}_test_mAP50_mean", row["test_mAP50_mean"])
            mlflow.log_metric(f"{row['model_key']}_test_mAP50_95_mean", row["test_mAP50_95_mean"])

    history["evaluations"].append({"time": dt.datetime.now().isoformat(timespec="seconds"), "forced": force})
    write_json(lock, history)
    return table


def pretty_table(table: pd.DataFrame) -> str:
    metrics = ["test_precision", "test_recall", "test_mAP50", "test_mAP50_95"]
    names = {"test_precision": "Precision", "test_recall": "Recall", "test_mAP50": "mAP@0.5", "test_mAP50_95": "mAP@0.5:0.95"}
    extra = [c[:-5] for c in table.columns if c.startswith("test_AP50_") and c.endswith("_mean") and "_95_" not in c]
    lines = [
        "| Model | Role | " + " | ".join(names[m] for m in metrics) + " | " + " | ".join(f"AP@0.5 {e.split('_')[-1]}" for e in extra) + " | Params (M) | GFLOPs | Seeds |",
        "|" + "---|" * (len(metrics) + len(extra) + 5),
    ]
    for _, r in table.iterrows():
        cells = [f"{r[m + '_mean']:.3f} ± {0 if pd.isna(r[m + '_std']) else r[m + '_std']:.3f}" for m in metrics + extra]
        lines.append(
            f"| {r['model_key']} | {r['role']} | " + " | ".join(cells) + f" | {r['params_M_mean']:.2f} | {r['GFLOPs_mean']:.1f} | {int(r['n_seeds'])} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- error analysis
def error_analysis(cfg: dict, weights: Path, run_name: str) -> pd.DataFrame:
    from ultralytics import YOLO

    out = out_dir(cfg, "test", "error_analysis")
    classes = cfg["classes"]
    tcfg = cfg["test"]
    small_px = cfg["audit"]["small_box_px"]
    model = YOLO(str(weights))
    test_dir = path(cfg, "processed_dir") / "test"

    per_image, missed = [], []
    for img_path in sorted((test_dir / "images").iterdir()):
        with Image.open(img_path) as im:
            w, h = im.size
        gt = read_gt(test_dir / "labels" / f"{img_path.stem}.txt", w, h)
        r = model.predict(str(img_path), conf=tcfg["conf"], imgsz=cfg["train"]["imgsz"], verbose=False)[0]
        pred = np.column_stack([r.boxes.cls.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()]).reshape(-1, 6)
        matches = match(gt, pred, tcfg["iou_match"])
        counts = {k: sum(1 for m in matches if m[2] == k) for k in ("TP", "CONFUSION", "FN", "FP")}
        row = {"image": str(img_path), "n_gt": len(gt), "n_pred": len(pred), **counts}
        row["errors"] = counts["CONFUSION"] + counts["FN"] + counts["FP"]
        for k, c in enumerate(classes):
            row[f"FN_{c}"] = sum(1 for g, _, kind in matches if kind == "FN" and int(gt[g, 0]) == k)
            row[f"FP_{c}"] = sum(1 for _, p, kind in matches if kind == "FP" and int(pred[p, 0]) == k)
            row[f"{c}_called_other"] = sum(1 for g, _, kind in matches if kind == "CONFUSION" and int(gt[g, 0]) == k)
        per_image.append(row)
        for g, _, kind in matches:
            if g is not None:
                side = np.sqrt((gt[g, 3] - gt[g, 1]) * (gt[g, 4] - gt[g, 2]))
                missed.append({"class": classes[int(gt[g, 0])], "missed": kind == "FN", "small": side < small_px})

    df = pd.DataFrame(per_image).sort_values("errors", ascending=False)
    df.to_csv(out / "errors_per_image.csv", index=False)
    md = pd.DataFrame(missed)
    by_size = md.groupby("small")["missed"].mean() if len(md) else pd.Series(dtype=float)
    summary = {
        "model_run": run_name,
        "confidence_threshold": tcfg["conf"],
        "iou_threshold": tcfg["iou_match"],
        "ground_truth_objects": int(df["n_gt"].sum()),
        "correct (TP)": int(df["TP"].sum()),
        "missed (FN)": {c: int(df[f"FN_{c}"].sum()) for c in classes},
        "false alarms (FP)": {c: int(df[f"FP_{c}"].sum()) for c in classes},
        "crop/weed mix-ups": {f"{c} predicted as other class": int(df[f"{c}_called_other"].sum()) for c in classes},
        "miss rate of small objects": float(by_size.get(True, np.nan)),
        "miss rate of other objects": float(by_size.get(False, np.nan)),
        "images with no error": int((df["errors"] == 0).sum()),
        "images": int(len(df)),
    }
    write_json(out / "error_summary.json", summary)
    print("\n=== Error analysis on the test set ===")
    for k, v in summary.items():
        print(f"{k:32s} {v}")

    worst = df[df["errors"] > 0].head(tcfg["gallery_size"])
    if len(worst):
        draw_gallery(cfg, model, worst["image"].tolist(), out / "worst_test_images.png", "Test images with the most errors")
    best = df[(df["errors"] == 0) & (df["n_gt"] > 0)].sort_values("n_gt", ascending=False).head(6)
    if len(best):
        draw_gallery(cfg, model, best["image"].tolist(), out / "correct_test_images.png", "Test images with no errors")
    return df


def draw_gallery(cfg: dict, model, images: list[str], save_path: Path, title: str) -> None:
    """Ground truth as dashed boxes, predictions as solid boxes with confidence."""
    colors = {0: "#2E9E4F", 1: "#F28C28"}
    classes = cfg["classes"]
    test_dir = path(cfg, "processed_dir") / "test"
    n = len(images)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img_path in zip(axes.flat, images):
        im = Image.open(img_path).convert("RGB")
        w, h = im.size
        ax.imshow(im)
        for c, x1, y1, x2, y2 in read_gt(test_dir / "labels" / f"{Path(img_path).stem}.txt", w, h):
            ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ls="--", lw=1.5, ec=colors[int(c)]))
        r = model.predict(img_path, conf=cfg["test"]["conf"], imgsz=cfg["train"]["imgsz"], verbose=False)[0]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, ec=colors[int(c)]))
            ax.text(x1, y1, f"{classes[int(c)]} {s:.2f}", color="white", fontsize=7, bbox=dict(fc=colors[int(c)], lw=0, pad=1))
        ax.set_title(Path(img_path).name, fontsize=8)
    handles = [mpatches.Patch(color=colors[k], label=c) for k, c in enumerate(classes)]
    handles += [mpatches.Patch(fill=False, ls="--", label="ground truth"), mpatches.Patch(fill=False, label="prediction")]
    fig.legend(handles=handles, loc="lower center", ncol=4)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
