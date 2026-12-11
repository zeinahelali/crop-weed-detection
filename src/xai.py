"""G. Explainable AI: EigenCAM on the backbone of the champion detector.

Why EigenCAM: it needs no gradients and no class score, so it works on any detector.
It takes the activations of one layer (here the last backbone layer), finds their first
principal component, and shows where in the image that dominant pattern is strong.

The step produces:
  * a GLOBAL view over all test images: how much of the attention falls on crop boxes,
    weed boxes, bare background and the image border (a possible shortcut), plus the
    average attention map;
  * a LOCAL view: individual test images the model gets right and wrong;
  * two SANITY CHECKS:
      1. model randomisation: with random weights the map should change a lot, otherwise
         the map shows the image, not the model;
      2. stability: a tiny amount of noise should barely change the map.

Limits: EigenCAM is class-agnostic (it does not say "this is why it said weed") and it
shows what the model looked at, not whether its decision is correct.
"""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr

from .mlflow_model import load_registered_yolo
from .utils import out_dir, path, read_json, register_custom_modules, set_seed, setup_mlflow, write_json

COLORS = {0: "#2E9E4F", 1: "#F28C28"}


# --------------------------------------------------------------------------- EigenCAM
class EigenCAM:
    """Hooks one layer of a torch model and turns its activations into a heat map."""

    def __init__(self, torch_model: torch.nn.Module, layer: torch.nn.Module, imgsz: int):
        self.model = torch_model.eval()
        self.imgsz = imgsz
        self._acts = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._acts = (output[0] if isinstance(output, (list, tuple)) else output).detach()

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            self.model(x)
        return eigencam_from_activations(self._acts[0].float().cpu().numpy(), self.imgsz)

    def close(self):
        self._handle.remove()


def eigencam_from_activations(acts: np.ndarray, size: int) -> np.ndarray:
    """First principal component of a (C, h, w) activation tensor, as a (size, size) map in [0, 1]."""
    c, h, w = acts.shape
    a = acts.reshape(c, -1).T.astype(np.float64)  # one row per position, one column per channel
    a_centered = a - a.mean(axis=0)
    _, _, vt = np.linalg.svd(a_centered, full_matrices=False)
    projection = a_centered @ vt[0]
    # An SVD component has no fixed sign: orient it so it agrees with the overall activation strength.
    strength = a.mean(axis=1)
    if np.std(strength) > 0 and np.corrcoef(projection, strength)[0, 1] < 0:
        projection = -projection
    cam = np.maximum(projection.reshape(h, w), 0)
    cam = cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    return cam / cam.max() if cam.max() > 0 else cam


def to_tensor(img: Image.Image, imgsz: int, device) -> tuple[torch.Tensor, np.ndarray]:
    """Resize to the training size and scale to [0, 1] (the same fixed scaling used in training)."""
    arr = np.array(img.convert("RGB").resize((imgsz, imgsz), Image.BILINEAR))
    x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    return x, arr


def backbone_last_layer(yolo) -> tuple[int, torch.nn.Module]:
    idx = len(yolo.model.yaml["backbone"]) - 1
    return idx, yolo.model.model[idx]


# --------------------------------------------------------------------------- data helpers
def gt_boxes(label_file: Path, size: int) -> np.ndarray:
    rows = []
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                c, xc, yc, w, h = int(float(p[0])), *map(float, p[1:])
                rows.append([c, (xc - w / 2) * size, (yc - h / 2) * size, (xc + w / 2) * size, (yc + h / 2) * size])
    return np.array(rows, dtype=float).reshape(-1, 5)


def region_masks(boxes: np.ndarray, size: int, border_frac: float, n_classes: int) -> dict:
    masks = {}
    any_box = np.zeros((size, size), bool)
    for k in range(n_classes):
        m = np.zeros((size, size), bool)
        for _, x1, y1, x2, y2 in boxes[boxes[:, 0] == k]:
            m[int(max(y1, 0)) : int(np.ceil(min(y2, size))), int(max(x1, 0)) : int(np.ceil(min(x2, size)))] = True
        masks[k] = m
        any_box |= m
    masks["background"] = ~any_box
    b = max(1, int(round(border_frac * size)))
    border = np.zeros((size, size), bool)
    border[:b, :] = border[-b:, :] = border[:, :b] = border[:, -b:] = True
    masks["border"] = border
    return masks


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation between two maps (compared at 64 x 64)."""
    a = cv2.resize(a, (64, 64)).ravel()
    b = cv2.resize(b, (64, 64)).ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(spearmanr(a, b).statistic)


def randomize_weights(model: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """A copy of the model with every learnable layer re-initialised (sanity check 1)."""
    torch.manual_seed(seed)
    rnd = copy.deepcopy(model)
    for m in rnd.modules():
        if hasattr(m, "reset_parameters") and isinstance(m, (torch.nn.Conv2d, torch.nn.BatchNorm2d, torch.nn.Linear)):
            m.reset_parameters()
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
    return rnd.eval()


# --------------------------------------------------------------------------- drawing
def overlay(arr: np.ndarray, cam: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return cv2.addWeighted(arr, 0.55, heat, 0.45, 0)


def draw_boxes(ax, boxes, preds, classes):
    for c, x1, y1, x2, y2 in boxes:
        ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ls="--", lw=1.5, ec=COLORS[int(c)]))
    for c, x1, y1, x2, y2, s in preds:
        ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=2, ec=COLORS[int(c)]))
        ax.text(x1, y1, f"{classes[int(c)]} {s:.2f}", color="white", fontsize=7, bbox=dict(fc=COLORS[int(c)], lw=0, pad=1))


# --------------------------------------------------------------------------- main
def run_xai(cfg: dict) -> dict:
    set_seed(0)
    register_custom_modules()
    mlflow = setup_mlflow(cfg)
    name = cfg["mlflow"]["registered_model"]
    yolo, weights_path = load_registered_yolo(f"models:/{name}@champion")
    registry = read_json(out_dir(cfg, "registry") / "registry.json", default={})
    champion = registry.get("champion", "champion")

    imgsz = cfg["train"]["imgsz"]
    classes = cfg["classes"]
    xcfg = cfg["xai"]
    out = out_dir(cfg, "xai")
    test_dir = path(cfg, "processed_dir") / "test"
    images = sorted((test_dir / "images").iterdir())

    torch_model = yolo.model.float().eval()
    device = next(torch_model.parameters()).device
    layer_idx, layer = backbone_last_layer(yolo)
    layer_name = type(layer).__name__
    cam_fn = EigenCAM(torch_model, layer, imgsz)
    print(f"EigenCAM on layer {layer_idx} ({layer_name}) of {champion}, {len(images)} test images")

    # ---------------------------------------------------------------- global view
    cams, stats = {}, []
    mean_cam = np.zeros((imgsz, imgsz), np.float64)
    for img_path in images:
        x, _ = to_tensor(Image.open(img_path), imgsz, device)
        cam = cam_fn(x)
        cams[img_path.name] = cam
        mean_cam += cam
        boxes = gt_boxes(test_dir / "labels" / f"{img_path.stem}.txt", imgsz)
        masks = region_masks(boxes, imgsz, cfg["audit"]["border_fraction"], len(classes))
        total = cam.sum() + 1e-9
        row = {"image": img_path.name}
        for key, m in masks.items():
            label = classes[key] if isinstance(key, int) else key
            area = m.mean()
            if area > 0:
                share = cam[m].sum() / total
                row[f"{label}_attention_share"] = share
                row[f"{label}_enrichment"] = share / area  # >1: more attention than its size alone explains
        stats.append(row)
    mean_cam /= max(len(images), 1)
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(out / "attention_per_image.csv", index=False)

    regions = classes + ["background", "border"]
    global_view = {}
    for r in regions:
        if f"{r}_enrichment" in stats_df:
            global_view[r] = {
                "mean_attention_share": float(stats_df[f"{r}_attention_share"].mean()),
                "mean_enrichment": float(stats_df[f"{r}_enrichment"].mean()),
                "images": int(stats_df[f"{r}_enrichment"].notna().sum()),
            }
    _plot_global(global_view, mean_cam, regions, out / "global_view.png", champion, layer_name)

    # ---------------------------------------------------------------- local view
    err_csv = out_dir(cfg, "test", "error_analysis") / "errors_per_image.csv"
    n_local = xcfg["n_local_examples"]
    if err_csv.exists():
        err = pd.read_csv(err_csv)
        err["name"] = err["image"].map(lambda p: Path(p).name)
        correct = err[(err["errors"] == 0) & (err["n_gt"] > 0)].sort_values("n_gt", ascending=False)["name"].head(n_local).tolist()
        wrong = err[err["errors"] > 0].sort_values("errors", ascending=False)["name"].head(n_local).tolist()
    else:
        names = [p.name for p in images]
        correct, wrong = names[:n_local], names[n_local : 2 * n_local]
    for label, names in (("correct", correct), ("errors", wrong)):
        if names:
            _plot_local(yolo, cams, names, test_dir, imgsz, classes, cfg["test"]["conf"], out / f"local_{label}.png",
                        "Correct detections" if label == "correct" else "Images with errors (missed, false or mixed-up plants)")

    # ---------------------------------------------------------------- sanity checks
    sample = images[: min(len(images), 30)]
    rnd_model = randomize_weights(torch_model)
    rnd_cam_fn = EigenCAM(rnd_model, rnd_model.model[layer_idx], imgsz)
    gen = torch.Generator(device="cpu").manual_seed(0)
    rand_corr, noise_corr, examples = [], [], []
    for img_path in sample:
        x, arr = to_tensor(Image.open(img_path), imgsz, device)
        base = cams[img_path.name]
        r_cam = rnd_cam_fn(x)
        noise = torch.randn(x.shape, generator=gen).to(device) * xcfg["noise_std"]
        n_cam = cam_fn((x * 1.05 + noise).clamp(0, 1))
        rand_corr.append(rank_corr(base, r_cam))
        noise_corr.append(rank_corr(base, n_cam))
        if len(examples) < 3:
            examples.append((img_path.name, arr, base, r_cam, n_cam))
    rnd_cam_fn.close()
    cam_fn.close()

    sanity = {
        "model_randomisation": {
            "mean_spearman_with_original": float(np.mean(rand_corr)),
            "expectation": "low (< 0.5): the map depends on the learned weights",
            "passed": bool(np.mean(rand_corr) < 0.5),
        },
        "stability_under_noise": {
            "noise_std": xcfg["noise_std"],
            "brightness_factor": 1.05,
            "mean_spearman_with_original": float(np.mean(noise_corr)),
            "expectation": "high (> 0.8): tiny changes to the image do not change the explanation",
            "passed": bool(np.mean(noise_corr) > 0.8),
        },
        "images_used": len(sample),
    }
    _plot_sanity(examples, out / "sanity_checks.png", sanity)

    # ---------------------------------------------------------------- report
    border = global_view.get("border", {}).get("mean_enrichment", 0)
    background = global_view.get("background", {}).get("mean_enrichment", 0)
    plant = {c: global_view.get(c, {}).get("mean_enrichment", 0) for c in classes}
    checks = []
    for c, e in plant.items():
        checks.append(f"{c} boxes receive {e:.2f}x the attention their area alone would get" + (" (focus on plants, as expected)." if e > 1 else " (less than expected: the model may rely on context around the plants)."))
    checks.append(
        f"Background enrichment {background:.2f}: " + ("soil gets less attention than its size, as expected." if background < 1 else "soil gets as much or more attention than plants; check whether soil texture is used as a cue.")
    )
    checks.append(
        f"Border enrichment {border:.2f}: " + ("no sign of an image-border shortcut." if border < 1 else "the border receives extra attention; inspect for a border or frame shortcut.")
    )
    report = {
        "method": "EigenCAM (first principal component of backbone activations)",
        "model": champion,
        "weights": weights_path,
        "layer": f"{layer_idx} ({layer_name}), the last backbone layer",
        "global_view": global_view,
        "domain_checks": checks,
        "sanity_checks": sanity,
        "local_examples": {"correct": correct, "errors": wrong},
        "limits": [
            "EigenCAM is class-agnostic: it shows the dominant pattern in the backbone, not why one box was called crop or weed.",
            "The map comes from one layer at stride 32 (16 x 16 cells at 512 px), so it is coarse and cannot resolve very small weeds.",
            "An explanation shows what the model used, not whether the decision was right.",
            "Attention on a plant does not prove the model uses plant shape; it may use colour or texture inside the box.",
        ],
    }
    write_json(out / "xai_report.json", report)
    print("\n=== XAI (EigenCAM) ===")
    for k, v in global_view.items():
        print(f"{k:12s} attention share {v['mean_attention_share']:.2f}, enrichment {v['mean_enrichment']:.2f}")
    for c in checks:
        print("-", c)
    print("Sanity:", {k: v["passed"] for k, v in sanity.items() if isinstance(v, dict)})

    with mlflow.start_run(run_name="xai_eigencam"):
        mlflow.set_tags({"stage": "xai", "model_key": champion, "method": "EigenCAM"})
        mlflow.log_param("registered_model_uri", f"models:/{name}@champion")
        mlflow.log_param("target_layer", report["layer"])
        mlflow.log_metric("randomisation_spearman", sanity["model_randomisation"]["mean_spearman_with_original"])
        mlflow.log_metric("noise_stability_spearman", sanity["stability_under_noise"]["mean_spearman_with_original"])
        for r, v in global_view.items():
            mlflow.log_metric(f"{r}_enrichment", v["mean_enrichment"])
        mlflow.log_artifacts(str(out), artifact_path="xai")
    return report


# --------------------------------------------------------------------------- figures
def _plot_global(global_view, mean_cam, regions, save_path, champion, layer_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
    names = [r for r in regions if r in global_view]
    vals = [global_view[r]["mean_enrichment"] for r in names]
    colors = ["#2E9E4F", "#F28C28", "#8C7B6B", "#7A7A7A"][: len(names)]
    axes[0].bar(names, vals, color=colors)
    axes[0].axhline(1, color="black", ls="--", lw=1)
    axes[0].text(-0.45, 1.02, "1 = attention equal to area", ha="left", va="bottom", fontsize=8)
    for i, v in enumerate(vals):
        axes[0].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    axes[0].set_ylabel("Attention share / area share")
    axes[0].set_title("Where the backbone looks (all test images)")
    im = axes[1].imshow(mean_cam, cmap="jet", vmin=0, vmax=max(mean_cam.max(), 1e-6))
    axes[1].set_title("Average EigenCAM map (position bias check)")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.suptitle(f"EigenCAM global view: {champion}, layer {layer_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_local(yolo, cams, names, test_dir, imgsz, classes, conf, save_path, title):
    fig, axes = plt.subplots(len(names), 2, figsize=(8, 4 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        img = Image.open(test_dir / "images" / name).convert("RGB").resize((imgsz, imgsz), Image.BILINEAR)
        arr = np.asarray(img)
        boxes = gt_boxes(test_dir / "labels" / f"{Path(name).stem}.txt", imgsz)
        r = yolo.predict(img, conf=conf, imgsz=imgsz, verbose=False)[0]
        preds = [(c, *b, s) for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        axes[row, 0].imshow(arr)
        draw_boxes(axes[row, 0], boxes, preds, classes)
        axes[row, 0].set_title(f"{name}: ground truth (dashed) and predictions", fontsize=8)
        axes[row, 1].imshow(overlay(arr, cams[name]))
        draw_boxes(axes[row, 1], boxes, [], classes)
        axes[row, 1].set_title("EigenCAM", fontsize=8)
        for ax in axes[row]:
            ax.axis("off")
    handles = [mpatches.Patch(color=COLORS[k], label=c) for k, c in enumerate(classes)]
    fig.legend(handles=handles, loc="lower center", ncol=len(classes))
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def _plot_sanity(examples, save_path, sanity):
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 3, figsize=(10, 3.4 * len(examples)), squeeze=False)
    r = sanity["model_randomisation"]["mean_spearman_with_original"]
    n = sanity["stability_under_noise"]["mean_spearman_with_original"]
    titles = ["Trained model", f"Random weights (mean ρ = {r:.2f})", f"Image + small noise (mean ρ = {n:.2f})"]
    for row, (name, arr, base, rnd, noisy) in enumerate(examples):
        for col, cam in enumerate((base, rnd, noisy)):
            axes[row, col].imshow(overlay(arr, cam))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=9)
    fig.suptitle("Sanity checks: the map should change with random weights and stay with small noise")
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
