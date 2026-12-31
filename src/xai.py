"""G. Explainable AI: EigenCAM on the champion detector (version 2, corrected).

Why EigenCAM: it needs no gradients and no class score, so it works on any detector.
It takes the activations of one layer, finds their first principal component, and shows
where in the image that dominant pattern is strong.

What was wrong in version 1, and what this version changes
----------------------------------------------------------
1. Sign. A principal component has no natural sign: the same component can mark
   "plants high, soil low" or the reverse. Version 1 picked the sign that agreed with the
   average activation strength, and on cracked soil (many strong edges) that picked the
   soil side, so the plants came out blue and the soil around them red.
   Now the sign is chosen with the model's own detections: the side that is stronger inside
   the boxes the model predicted is shown as attention. Images where the model predicts
   nothing fall back to the old rule; the report counts how often each rule was used and
   how many maps the new rule turned around.
2. Resolution. Version 1 used the last backbone layer (stride 32: a 16 x 16 grid at 512 px),
   which blurs into rings around plants. The default layer is now the neck feature map that
   feeds the highest-resolution detection head (stride 8: 64 x 64 at 512 px).
3. Measurement. Version 1 measured attention inside whole ground-truth boxes, which also
   contain soil, so a ring of attention around a plant still counted as "on the box".
   Now plant pixels are found with the Excess Green index (2G - R - B) and attention is
   measured separately on crop plant pixels, weed plant pixels, the soil inside the boxes
   (the immediate surroundings), the area outside the boxes and the image border.

Outputs
  * GLOBAL view: enrichment of each region over all test images, and the average map;
  * LOCAL view: correct and wrong test images, with plant outlines drawn on the map, and
    (for comparison) the version-1 map;
  * SANITY CHECKS:
      1. model randomisation: random weights must change the map (|rho| < 0.5);
      2. stability: small noise and a brightness change must not (rho > 0.8);
      3. deletion (faithfulness): hiding the most-attended 20 % of the image must lower the
         detector's confidence more than hiding a random 20 %.

Limits: EigenCAM is class-agnostic (it does not say "this is why it said weed"), the sign
convention uses the model's detections, and the map shows what the model used, not whether
its decision is correct.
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
REGION_COLORS = {
    "crop plants": "#2E9E4F",
    "weed plants": "#F28C28",
    "soil inside boxes": "#B08D6E",
    "outside boxes": "#8C7B6B",
    "border": "#7A7A7A",
}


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

    def __call__(self, x: torch.Tensor, orient_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        with torch.no_grad():
            self.model(x)
        return eigencam_from_activations(self._acts[0].float().cpu().numpy(), self.imgsz, orient_mask)

    def close(self):
        self._handle.remove()


def eigencam_from_activations(acts: np.ndarray, size: int, orient_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """First principal component of a (C, h, w) activation tensor, as a (size, size) map in [0, 1].

    orient_mask: (size, size) boolean mask of the model's predicted boxes. If given (and it
    covers part of the image), the sign is chosen so the map is higher inside the boxes.
    Otherwise the sign follows the mean activation strength (the version-1 rule).
    """
    c, h, w = acts.shape
    a = acts.reshape(c, -1).T.astype(np.float64)  # one row per position, one column per channel
    a_centered = a - a.mean(axis=0)
    _, _, vt = np.linalg.svd(a_centered, full_matrices=False)
    projection = a_centered @ vt[0]

    strength = a.mean(axis=1)
    strength_sign = 1.0
    if np.std(strength) > 0 and np.corrcoef(projection, strength)[0, 1] < 0:
        strength_sign = -1.0

    sign, rule = strength_sign, "activation strength (no detections)"
    if orient_mask is not None:
        m = cv2.resize(orient_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).ravel()
        if 0.01 < m.mean() < 0.95:  # need enough of both sides to compare
            inside = (projection * m).sum() / m.sum()
            outside = (projection * (1 - m)).sum() / (1 - m).sum()
            sign = 1.0 if inside >= outside else -1.0
            rule = "model detections"
    projection = projection * sign

    cam = np.maximum(projection.reshape(h, w), 0)
    cam = cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam, {"rule": rule, "flipped_vs_v1": bool(sign != strength_sign), "grid": f"{h}x{w}"}


def to_tensor(img: Image.Image, imgsz: int, device) -> tuple[torch.Tensor, np.ndarray]:
    """Resize to the training size and scale to [0, 1] (the same fixed scaling used in training)."""
    arr = np.array(img.convert("RGB").resize((imgsz, imgsz), Image.BILINEAR))
    x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    return x, arr


def target_layer(yolo, which: str) -> tuple[int, torch.nn.Module, str]:
    """'neck_p3': the feature map feeding the highest-resolution detection head.
    'backbone': the last backbone layer (version 1)."""
    if which == "backbone":
        idx = len(yolo.model.yaml["backbone"]) - 1
        desc = "last backbone layer"
    else:
        detect = yolo.model.model[-1]
        idx = int(detect.f[0])
        desc = "neck output feeding the highest-resolution detection head"
    return idx, yolo.model.model[idx], desc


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


def box_mask(boxes, size: int) -> np.ndarray:
    m = np.zeros((size, size), bool)
    for x1, y1, x2, y2 in boxes:
        m[int(max(y1, 0)) : int(np.ceil(min(y2, size))), int(max(x1, 0)) : int(np.ceil(min(x2, size)))] = True
    return m


def plant_mask(arr: np.ndarray) -> np.ndarray:
    """Vegetation pixels with the Excess Green index on chromatic coordinates, Otsu threshold."""
    rgb = arr.astype(np.float32)
    s = rgb.sum(axis=2) + 1e-6
    r, g, b = rgb[..., 0] / s, rgb[..., 1] / s, rgb[..., 2] / s
    exg = 2 * g - r - b  # about -1 .. 2; soil is near 0, leaves are clearly positive
    u8 = np.clip((exg + 1) / 3 * 255, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu / 255 * 3 - 1, 0.05)  # never call soil-coloured pixels "plant"
    m = (exg > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m.astype(bool)


def region_masks(arr: np.ndarray, boxes: np.ndarray, size: int, border_frac: float, classes: list) -> dict:
    plants = plant_mask(arr)
    any_box = np.zeros((size, size), bool)
    masks = {}
    for k, name in enumerate(classes):
        m = box_mask(boxes[boxes[:, 0] == k][:, 1:], size)
        any_box |= m
        masks[f"{name} plants"] = m & plants
    masks["soil inside boxes"] = any_box & ~plants
    masks["outside boxes"] = ~any_box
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


def predict(yolo, arr: np.ndarray, imgsz: int, conf: float) -> list:
    r = yolo.predict(Image.fromarray(arr), conf=conf, imgsz=imgsz, verbose=False)[0]
    return [(int(c), *b, float(s)) for b, c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def hide_blocks(arr: np.ndarray, blocks: np.ndarray, cell: int) -> np.ndarray:
    """Replace the chosen grid cells with the image's mean colour."""
    out = arr.copy()
    fill = arr.reshape(-1, 3).mean(axis=0).astype(np.uint8)
    for by, bx in blocks:
        out[by * cell : (by + 1) * cell, bx * cell : (bx + 1) * cell] = fill
    return out


# --------------------------------------------------------------------------- drawing
def overlay(arr: np.ndarray, cam: np.ndarray, plants: np.ndarray | None = None) -> np.ndarray:
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    out = cv2.addWeighted(arr, 0.55, heat, 0.45, 0)
    if plants is not None:
        contours, _ = cv2.findContours(plants.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = np.ascontiguousarray(out)
        cv2.drawContours(out, contours, -1, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    return out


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
    conf = cfg["test"]["conf"]
    xcfg = cfg["xai"]
    out = out_dir(cfg, "xai")
    test_dir = path(cfg, "processed_dir") / "test"
    images = sorted((test_dir / "images").iterdir())

    # Predictions first: Ultralytics may fuse layers on the first predict call, so every map
    # below is computed with the same (fused) model.
    arrays, preds = {}, {}
    for img_path in images:
        arr = np.array(Image.open(img_path).convert("RGB").resize((imgsz, imgsz), Image.BILINEAR))
        arrays[img_path.name] = arr
        preds[img_path.name] = predict(yolo, arr, imgsz, conf)

    torch_model = yolo.model.float().eval()
    device = next(torch_model.parameters()).device
    layer_idx, layer, layer_desc = target_layer(yolo, xcfg.get("layer", "neck_p3"))
    layer_name = type(layer).__name__
    cam_fn = EigenCAM(torch_model, layer, imgsz)
    old_idx, old_layer, _ = target_layer(yolo, "backbone")
    old_fn = EigenCAM(torch_model, old_layer, imgsz) if xcfg.get("compare_v1", True) else None

    # ---------------------------------------------------------------- global view
    cams, old_cams, plant_masks, infos, stats = {}, {}, {}, [], []
    mean_cam = np.zeros((imgsz, imgsz), np.float64)
    for img_path in images:
        arr = arrays[img_path.name]
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        det_mask = box_mask([p[1:5] for p in preds[img_path.name]], imgsz)
        cam, info = cam_fn(x, det_mask)
        if old_fn is not None:
            old_cams[img_path.name], _ = old_fn(x, None)  # version-1 map, for comparison
        cams[img_path.name] = cam
        infos.append(info)
        mean_cam += cam
        boxes = gt_boxes(test_dir / "labels" / f"{img_path.stem}.txt", imgsz)
        masks = region_masks(arr, boxes, imgsz, cfg["audit"]["border_fraction"], classes)
        plant_masks[img_path.name] = plant_mask(arr)
        total = cam.sum() + 1e-9
        row = {"image": img_path.name, "orientation": info["rule"], "flipped_vs_v1": info["flipped_vs_v1"]}
        for key, m in masks.items():
            area = m.mean()
            if area > 0.001:  # skip regions too small to measure
                share = cam[m].sum() / total
                row[f"{key}_attention_share"] = share
                row[f"{key}_enrichment"] = share / area  # >1: more attention than its size alone explains
        in_box_plants = masks["soil inside boxes"].sum() > 0 and any(masks[f"{c} plants"].sum() > 0 for c in classes)
        if in_box_plants:
            plant_px = np.zeros_like(cam, bool)
            for c in classes:
                plant_px |= masks[f"{c} plants"]
            row["plant_vs_surrounding_soil"] = float(cam[plant_px].mean() / (cam[masks["soil inside boxes"]].mean() + 1e-9))
        stats.append(row)
    mean_cam /= max(len(images), 1)
    stats_df = pd.DataFrame(stats)
    stats_df.to_csv(out / "attention_per_image.csv", index=False)

    regions = [f"{c} plants" for c in classes] + ["soil inside boxes", "outside boxes", "border"]
    global_view = {}
    for r in regions:
        col = f"{r}_enrichment"
        if col in stats_df:
            # median over images: a few images where a region is tiny can give huge ratios
            global_view[r] = {
                "mean_attention_share": float(stats_df[f"{r}_attention_share"].mean()),
                "median_enrichment": float(stats_df[col].median()),
                "mean_enrichment": float(stats_df[col].mean()),
                "images": int(stats_df[col].notna().sum()),
            }
    pvs = stats_df["plant_vs_surrounding_soil"].dropna() if "plant_vs_surrounding_soil" in stats_df else pd.Series(dtype=float)
    plant_vs_soil = {
        "median_ratio": float(pvs.median()) if len(pvs) else None,
        "share_of_images_above_1": float((pvs > 1).mean()) if len(pvs) else None,
        "images": int(len(pvs)),
        "meaning": "mean attention on plant pixels / mean attention on the soil inside the same boxes; above 1 = the model looks at the plant itself more than at its surroundings",
    }
    orientation = {
        "by_model_detections": int(sum(i["rule"] == "model detections" for i in infos)),
        "by_activation_strength": int(sum(i["rule"] != "model detections" for i in infos)),
        "maps_turned_around_vs_v1": int(sum(i["flipped_vs_v1"] for i in infos)),
        "images": len(infos),
    }
    _plot_global(global_view, mean_cam, regions, out / "global_view.png", champion, f"{layer_idx} ({layer_name})")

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
        names = [n for n in names if n in cams]
        if names:
            _plot_local(names, arrays, preds, cams, old_cams, plant_masks, test_dir, imgsz, classes,
                        out / f"local_{label}.png",
                        "Correct detections" if label == "correct" else "Images with errors (missed, false or mixed-up plants)")

    # ---------------------------------------------------------------- sanity checks
    n_sample = int(xcfg.get("sanity_images", 30))
    sample = [p.name for p in images[: min(len(images), n_sample)]]
    rnd_model = randomize_weights(torch_model)
    rnd_cam_fn = EigenCAM(rnd_model, rnd_model.model[layer_idx], imgsz)
    gen = torch.Generator(device="cpu").manual_seed(0)
    rand_corr, noise_corr, examples = [], [], []
    for nm in sample:
        arr = arrays[nm]
        x = torch.from_numpy(arr).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        det_mask = box_mask([p[1:5] for p in preds[nm]], imgsz)
        base = cams[nm]
        r_cam, _ = rnd_cam_fn(x, None)  # a random model has no detections of its own
        noise = torch.randn(x.shape, generator=gen).to(device) * xcfg["noise_std"]
        n_cam, _ = cam_fn((x * 1.05 + noise).clamp(0, 1), det_mask)
        rand_corr.append(abs(rank_corr(base, r_cam)))
        noise_corr.append(rank_corr(base, n_cam))
        if len(examples) < 3:
            examples.append((nm, arr, base, r_cam, n_cam))
    rnd_cam_fn.close()

    # Deletion test: hide the most-attended cells, or the same number of random cells.
    cell = imgsz // 16
    frac = float(xcfg.get("deletion_fraction", 0.2))
    repeats = int(xcfg.get("deletion_random_repeats", 3))
    rng = np.random.default_rng(0)
    del_rows = []
    for nm in sample:
        before = sum(p[5] for p in preds[nm])
        if before <= 0:
            continue
        cam = cams[nm]
        grid = cv2.resize(cam, (16, 16), interpolation=cv2.INTER_AREA)
        k = max(1, int(round(frac * grid.size)))
        order = np.argsort(grid.ravel())[::-1][:k]
        top = np.stack(np.unravel_index(order, grid.shape), axis=1)
        after_top = sum(p[5] for p in predict(yolo, hide_blocks(arrays[nm], top, cell), imgsz, conf))
        rand_drops = []
        for _ in range(repeats):
            pick = rng.choice(grid.size, size=k, replace=False)
            blocks = np.stack(np.unravel_index(pick, grid.shape), axis=1)
            after = sum(p[5] for p in predict(yolo, hide_blocks(arrays[nm], blocks, cell), imgsz, conf))
            rand_drops.append(1 - after / before)
        del_rows.append({"image": nm, "drop_top_attention": 1 - after_top / before, "drop_random": float(np.mean(rand_drops))})
    del_df = pd.DataFrame(del_rows)
    if len(del_df):
        del_df.to_csv(out / "deletion_test.csv", index=False)
    cam_fn.close()
    if old_fn is not None:
        old_fn.close()

    drop_top = float(del_df["drop_top_attention"].mean()) if len(del_df) else float("nan")
    drop_rand = float(del_df["drop_random"].mean()) if len(del_df) else float("nan")
    sanity = {
        "model_randomisation": {
            "mean_abs_spearman_with_original": float(np.mean(rand_corr)),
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
        "deletion": {
            "hidden_fraction": frac,
            "mean_confidence_drop_top_attention": drop_top,
            "mean_confidence_drop_random": drop_rand,
            "images": int(len(del_df)),
            "expectation": "hiding the most-attended regions lowers the detector's total confidence more than hiding random regions",
            "passed": bool(len(del_df) and drop_top > drop_rand),
        },
        "images_used": len(sample),
    }
    _plot_sanity(examples, out / "sanity_checks.png", sanity)

    # ---------------------------------------------------------------- report
    g = {r: global_view.get(r, {}).get("median_enrichment") for r in regions}
    checks = []
    for c in classes:
        e = g.get(f"{c} plants")
        if e is not None:
            checks.append(f"{c} plant pixels receive {e:.2f}x (median) the attention their area alone would get" +
                          (" (the model looks at the plants)." if e > 1 else " (less than their area: the plants themselves are not the focus)."))
    if plant_vs_soil["median_ratio"] is not None:
        r = plant_vs_soil["median_ratio"]
        checks.append(f"Inside the boxes, plant pixels get {r:.2f}x the attention of the surrounding soil (median over images; above 1 in "
                      f"{plant_vs_soil['share_of_images_above_1']:.0%} of images)" +
                      (": the focus is on the plant, not its surroundings." if r > 1 else ": the surroundings get as much or more attention than the plant."))
    if g.get("outside boxes") is not None:
        e = g["outside boxes"]
        checks.append(f"Area outside the boxes: enrichment {e:.2f} " + ("(less than its size, as expected)." if e < 1 else "(as much or more than its size: soil or unlabeled plants attract attention)."))
    if g.get("border") is not None:
        e = g["border"]
        checks.append(f"Border enrichment {e:.2f}: " + ("no sign of an image-border shortcut." if e < 1 else "the border receives extra attention; inspect for a border or frame shortcut."))
    checks.append(f"Map orientation: {orientation['by_model_detections']} of {orientation['images']} maps oriented by the model's detections; "
                  f"{orientation['maps_turned_around_vs_v1']} maps are the reverse of the version-1 map.")

    report = {
        "version": 2,
        "method": "EigenCAM (first principal component of layer activations), sign set by the model's detections",
        "model": champion,
        "weights": weights_path,
        "layer": f"{layer_idx} ({layer_name}), {layer_desc}",
        "version_1_layer": f"{old_idx} ({type(old_layer).__name__}), last backbone layer",
        "orientation": orientation,
        "global_view": global_view,
        "plant_vs_surrounding_soil": plant_vs_soil,
        "domain_checks": checks,
        "sanity_checks": sanity,
        "local_examples": {"correct": correct, "errors": wrong},
        "what_changed_from_version_1": [
            "Sign of the map chosen with the model's detections instead of the mean activation strength (version 1 often showed the soil side).",
            "Layer: neck output feeding the stride-8 head (64 x 64 grid) instead of the last backbone layer (16 x 16 grid).",
            "Attention measured on plant pixels (Excess Green) and on the soil inside boxes separately, instead of on whole boxes.",
            "Added a deletion test of faithfulness.",
        ],
        "limits": [
            "EigenCAM is class-agnostic: it shows the dominant pattern in the layer, not why one box was called crop or weed.",
            "The sign convention uses the model's own detections, so the map is defined relative to what the model found; images without detections use the version-1 rule.",
            "Even at stride 8 the map is coarser than thin weed leaves; the plant mask (Excess Green) can also include unlabeled green plants.",
            "An explanation shows what the model used, not whether the decision was right.",
        ],
    }
    write_json(out / "xai_report.json", report)
    print("\n=== XAI (EigenCAM v2) ===")
    print("Layer:", report["layer"])
    for k, v in global_view.items():
        print(f"{k:18s} attention share {v['mean_attention_share']:.2f}, enrichment (median) {v['median_enrichment']:.2f}")
    for c in checks:
        print("-", c)
    print("Sanity:", {k: v["passed"] for k, v in sanity.items() if isinstance(v, dict)})

    with mlflow.start_run(run_name="xai_eigencam_v2"):
        mlflow.set_tags({"stage": "xai", "model_key": champion, "method": "EigenCAM", "xai_version": "2"})
        mlflow.log_param("registered_model_uri", f"models:/{name}@champion")
        mlflow.log_param("target_layer", report["layer"])
        mlflow.log_metric("randomisation_abs_spearman", sanity["model_randomisation"]["mean_abs_spearman_with_original"])
        mlflow.log_metric("noise_stability_spearman", sanity["stability_under_noise"]["mean_spearman_with_original"])
        if len(del_df):
            mlflow.log_metric("deletion_drop_top", drop_top)
            mlflow.log_metric("deletion_drop_random", drop_rand)
        if plant_vs_soil["median_ratio"] is not None:
            mlflow.log_metric("plant_vs_surrounding_soil", plant_vs_soil["median_ratio"])
        for r, v in global_view.items():
            mlflow.log_metric(f"{r.replace(' ', '_')}_enrichment", v["median_enrichment"])
        mlflow.log_artifacts(str(out), artifact_path="xai")
    return report


# --------------------------------------------------------------------------- figures
def _plot_global(global_view, mean_cam, regions, save_path, champion, layer_name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    names = [r for r in regions if r in global_view]
    vals = [global_view[r]["median_enrichment"] for r in names]
    axes[0].bar(names, vals, color=[REGION_COLORS.get(n, "#999999") for n in names])
    axes[0].axhline(1, color="black", ls="--", lw=1)
    axes[0].text(-0.45, 1.02, "1 = attention equal to area", ha="left", va="bottom", fontsize=8)
    for i, v in enumerate(vals):
        axes[0].text(i, v, f"{v:.2f}", ha="center", va="bottom")
    axes[0].set_ylabel("Attention share / area share (median)")
    axes[0].set_title("Where the model looks (all test images)")
    axes[0].tick_params(axis="x", labelsize=9)
    im = axes[1].imshow(mean_cam, cmap="jet", vmin=0, vmax=max(mean_cam.max(), 1e-6))
    axes[1].set_title("Average EigenCAM map (position bias check)")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.suptitle(f"EigenCAM global view: {champion}, layer {layer_name}")
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def _plot_local(names, arrays, preds, cams, old_cams, plant_masks, test_dir, imgsz, classes, save_path, title):
    ncol = 3 if old_cams else 2
    fig, axes = plt.subplots(len(names), ncol, figsize=(4 * ncol, 4 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        arr = arrays[name]
        boxes = gt_boxes(test_dir / "labels" / f"{Path(name).stem}.txt", imgsz)
        axes[row, 0].imshow(arr)
        draw_boxes(axes[row, 0], boxes, preds[name], classes)
        axes[row, 0].set_title(f"{name}: ground truth (dashed), predictions", fontsize=8)
        axes[row, 1].imshow(overlay(arr, cams[name], plant_masks[name]))
        axes[row, 1].set_title("EigenCAM v2 (white = plant outlines)", fontsize=8)
        if old_cams:
            axes[row, 2].imshow(overlay(arr, old_cams[name]))
            axes[row, 2].set_title("Version 1 (backbone, old sign rule)", fontsize=8)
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
    r = sanity["model_randomisation"]["mean_abs_spearman_with_original"]
    n = sanity["stability_under_noise"]["mean_spearman_with_original"]
    titles = ["Trained model", f"Random weights (mean |ρ| = {r:.2f})", f"Image + small noise (mean ρ = {n:.2f})"]
    for row, (name, arr, base, rnd, noisy) in enumerate(examples):
        for col, cam in enumerate((base, rnd, noisy)):
            axes[row, col].imshow(overlay(arr, cam))
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=9)
    d = sanity["deletion"]
    fig.suptitle("Sanity checks: the map should change with random weights and stay with small noise\n"
                 f"Deletion test: hiding the top {d['hidden_fraction']:.0%} attention lowers confidence by "
                 f"{d['mean_confidence_drop_top_attention']:.0%} vs {d['mean_confidence_drop_random']:.0%} for random regions",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=110)
    plt.close(fig)
