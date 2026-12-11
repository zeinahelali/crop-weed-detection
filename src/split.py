"""B. Split first: a seeded, stratified, grouped train/validation/test split.

* Stratified: each split keeps the same mix of images with crops only, weeds only, or both.
* Grouped: all images in a near-duplicate group go to the same split, so the model is
  never tested on a photo it has (almost) seen during training.
* Seeded: the same seed always gives the same split.

The split is made BEFORE anything learns from the data. Augmentation is then applied
by Ultralytics to the training set only, and image normalisation is a fixed division
by 255, so no statistic is ever computed from validation or test images.

Outputs: data/processed/{train,val,test}/{images,labels}, data/processed/data.yaml,
outputs/split/split_report.json and a figure.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedGroupKFold

from .data_audit import min_cross_distance
from .utils import out_dir, path, write_json


def stratified_group_holdout(df: pd.DataFrame, fraction: float, seed: int):
    """Hold out about `fraction` of the images, stratified by category and grouped by group_id."""
    n_splits = max(2, round(1 / fraction))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, hold_idx = next(sgkf.split(df, df["category"], groups=df["group_id"]))
    return df.iloc[rest_idx], df.iloc[hold_idx]


def run_split(cfg: dict) -> dict:
    audit = out_dir(cfg, "audit")
    index_csv = audit / "image_index.csv"
    if not index_csv.exists():
        raise FileNotFoundError("Run the audit first: python pipeline.py audit")
    df = pd.read_csv(index_csv, keep_default_na=False)
    usable = df[df["usable"]].reset_index(drop=True)
    print(f"Splitting {len(usable)} usable images (of {len(df)} found).")

    s = cfg["split"]
    seed = s["seed"]
    rest, test = stratified_group_holdout(usable, s["test_fraction"], seed)
    val_share = s["val_fraction"] / (1 - s["test_fraction"])  # 0.1 of all = 0.111 of the rest
    train, val = stratified_group_holdout(rest.reset_index(drop=True), val_share, seed)
    splits = {"train": train, "val": val, "test": test}

    # ---------------------------------------------------------------- leakage checks
    checks = {}
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            A, B = splits[a], splits[b]
            checks[f"{a}-{b}"] = {
                "shared_images": len(set(A["image"]) & set(B["image"])),
                "shared_md5": len(set(A["md5"]) & set(B["md5"])),
                "shared_groups": len(set(A["group_id"]) & set(B["group_id"])),
                "min_phash_distance": min_cross_distance(A["phash"].tolist(), B["phash"].tolist()),
            }
            assert checks[f"{a}-{b}"]["shared_images"] == 0, "Leakage: an image is in two splits"
            assert checks[f"{a}-{b}"]["shared_md5"] == 0, "Leakage: duplicate image across splits"
            assert checks[f"{a}-{b}"]["shared_groups"] == 0, "Leakage: near-duplicate group across splits"

    # ---------------------------------------------------------------- copy files
    processed = path(cfg, "processed_dir")
    for name, part in splits.items():
        img_dir = processed / name / "images"
        lbl_dir = processed / name / "labels"
        if img_dir.parent.exists():
            shutil.rmtree(img_dir.parent)  # start clean so an old split cannot leak in
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for _, r in part.iterrows():
            src = Path(r["image"])
            shutil.copy2(src, img_dir / src.name)
            shutil.copy2(r["label"], lbl_dir / f"{src.stem}.txt")
        # The file list of each split is saved with the outputs (committed), so anyone can check it.
        (out_dir(cfg, "split") / f"{name}_files.txt").write_text("\n".join(sorted(Path(p).name for p in part["image"])) + "\n")

    data_yaml = {
        "path": str(processed),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {i: n for i, n in enumerate(cfg["classes"])},
    }
    with open(processed / "data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    # ---------------------------------------------------------------- report
    classes = cfg["classes"]
    report = {"seed": seed, "leakage_checks": checks, "splits": {}}
    for name, part in splits.items():
        report["splits"][name] = {
            "images": int(len(part)),
            "share": round(len(part) / len(usable), 3),
            "boxes": {c: int(part[f"n_{c}"].sum()) for c in classes},
            "categories": part["category"].value_counts().to_dict(),
        }
    out = out_dir(cfg, "split")
    write_json(out / "split_report.json", report)
    _plot_split(report, classes, out)

    print("\n=== Split ===")
    for name, info in report["splits"].items():
        print(f"{name:5s} {info['images']:5d} images ({info['share']:.0%})  boxes {info['boxes']}")
    print("Leakage checks passed:", checks)
    return report


def _plot_split(report: dict, classes: list[str], out: Path) -> None:
    names = list(report["splits"])
    fig, ax = plt.subplots(figsize=(7, 4))
    width = 0.35
    colors = ["#3F7D4E", "#E3A23B"]
    for k, c in enumerate(classes):
        totals = [sum(report["splits"][n]["boxes"].values()) for n in names]
        shares = [report["splits"][n]["boxes"][c] / t if t else 0 for n, t in zip(names, totals)]
        xs = [i + (k - 0.5) * width for i in range(len(names))]
        ax.bar(xs, shares, width, label=c, color=colors[k % 2])
        for x, v in zip(xs, shares):
            ax.text(x, v, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([f"{n}\n({report['splits'][n]['images']} images)" for n in names])
    ax.set_ylabel("Share of boxes in the split")
    ax.set_title("Class balance is similar in every split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "split_class_balance.png", dpi=120)
    plt.close(fig)
