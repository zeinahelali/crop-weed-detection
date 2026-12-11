"""A. Data audit: know the data before any modelling.

Checks every image/label pair for:
  * unreadable images and missing, empty or invalid label files;
  * class counts (boxes and images) and boxes per image;
  * box sizes, including how many objects are "small" (< 32 x 32 px);
  * exact duplicates (same file bytes, MD5) and near-duplicates (perceptual hash).

There are no patients or subjects in this dataset, so the risk of leakage comes from
duplicate or near-duplicate photos. Near-duplicates are joined into groups, and the
split step keeps every group inside a single split.

Outputs (outputs/audit/): image_index.csv, audit_report.json and figures.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .utils import IMG_EXTENSIONS, out_dir, path, write_json


# --------------------------------------------------------------------------- reading
def find_image_label_pairs(raw_dir: Path) -> list[tuple[Path, Path | None]]:
    """Every image under raw_dir with its YOLO label file (same name, .txt), if any.

    Labels are looked for next to the image and in a sibling 'labels' folder.
    """
    pairs = []
    for img in sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in IMG_EXTENSIONS):
        candidates = [img.with_suffix(".txt")]
        if img.parent.name == "images":
            candidates.append(img.parent.parent / "labels" / f"{img.stem}.txt")
        label = next((c for c in candidates if c.exists()), None)
        pairs.append((img, label))
    return pairs


def read_yolo_labels(label_path: Path | None, n_classes: int):
    """Parse a YOLO label file. Returns (boxes, problems).

    Each box is (class_id, x_center, y_center, width, height), coordinates in [0, 1].
    """
    boxes, problems = [], []
    if label_path is None:
        return boxes, ["missing_label_file"]
    for i, line in enumerate(label_path.read_text().splitlines()):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"line{i}_wrong_field_count")
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"line{i}_not_a_number")
            continue
        if not 0 <= cls < n_classes:
            problems.append(f"line{i}_unknown_class_{cls}")
            continue
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
            problems.append(f"line{i}_coords_out_of_range")
            continue
        boxes.append((cls, xc, yc, w, h))
    return boxes, problems


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- near-duplicates
def near_duplicate_groups(phashes: list[str], threshold: int) -> np.ndarray:
    """Group images whose perceptual hashes differ by <= threshold bits.

    Uses union-find so that if A~B and B~C, then A, B and C share one group.
    Returns one group id per image.
    """
    n = len(phashes)
    bits = np.array([int(h, 16) for h in phashes], dtype=np.uint64)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        # Hamming distance from image i to every later image, in one vectorised step.
        dist = np.bitwise_count(bits[i] ^ bits[i + 1 :])
        for j in np.nonzero(dist <= threshold)[0] + i + 1:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    _, group_ids = np.unique(roots, return_inverse=True)
    return group_ids


def min_cross_distance(phashes_a: list[str], phashes_b: list[str]) -> int:
    """Smallest perceptual-hash distance between any image in A and any image in B."""
    a = np.array([int(h, 16) for h in phashes_a], dtype=np.uint64)
    b = np.array([int(h, 16) for h in phashes_b], dtype=np.uint64)
    if len(a) == 0 or len(b) == 0:
        return 64
    return int(min(np.bitwise_count(x ^ b).min() for x in a))


def category(n_crop: int, n_weed: int) -> str:
    """Image-level label used to stratify the split."""
    if n_crop and n_weed:
        return "crop+weed"
    if n_crop:
        return "crop_only"
    if n_weed:
        return "weed_only"
    return "no_objects"


# --------------------------------------------------------------------------- main
def run_audit(cfg: dict) -> pd.DataFrame:
    raw_dir = path(cfg, "raw_dir")
    classes = cfg["classes"]
    small_px = cfg["audit"]["small_box_px"]
    out = out_dir(cfg, "audit")

    pairs = find_image_label_pairs(raw_dir)
    if not pairs:
        raise FileNotFoundError(
            f"No images found under {raw_dir}. Download the Kaggle dataset there first (see README)."
        )

    # The dataset ships a classes.txt; make sure its order matches the config (0 = crop, 1 = weed).
    for classes_file in raw_dir.rglob("classes.txt"):
        found = [c.strip().lower() for c in classes_file.read_text().splitlines() if c.strip()]
        if found and found != [c.lower() for c in classes]:
            raise ValueError(f"{classes_file} lists classes {found}, but the config says {classes}. Fix `classes` in the config.")
    # A classes.txt is not an image label: remove it from the pairs if a stray image shares its name.
    pairs = [(i, l) for i, l in pairs if l is None or l.name != "classes.txt"]

    rows, box_rows = [], []
    for img_path, label_path in pairs:
        row = {"image": str(img_path), "label": str(label_path) if label_path else "", "issues": []}
        try:
            with Image.open(img_path) as im:
                im.load()
                row["width"], row["height"] = im.size
                row["phash"] = str(imagehash.phash(im.convert("RGB")))
        except Exception as e:  # corrupt or unreadable image
            row.update(width=0, height=0, phash="0" * 16)
            row["issues"].append(f"unreadable_image:{type(e).__name__}")
        row["md5"] = md5(img_path)

        boxes, problems = read_yolo_labels(label_path, len(classes))
        row["issues"] += problems
        if label_path is not None and not boxes and not problems:
            row["issues"].append("empty_label_file")
        row["n_boxes"] = len(boxes)
        for k, name in enumerate(classes):
            row[f"n_{name}"] = sum(1 for b in boxes if b[0] == k)
        for cls, xc, yc, w, h in boxes:
            w_px, h_px = w * row["width"], h * row["height"]
            box_rows.append(
                {
                    "image": str(img_path),
                    "class": classes[cls],
                    "w_px": w_px,
                    "h_px": h_px,
                    "area_frac": w * h,
                    "small": w_px * h_px < small_px**2,
                }
            )
        rows.append(row)

    df = pd.DataFrame(rows)
    boxes_df = pd.DataFrame(box_rows, columns=["image", "class", "w_px", "h_px", "area_frac", "small"])

    # Exact duplicates: identical bytes. Only the first copy is kept by the split step.
    df["exact_duplicate_of"] = ""
    first_seen = {}
    for i, h in enumerate(df["md5"]):
        if h in first_seen:
            df.loc[i, "exact_duplicate_of"] = df.loc[first_seen[h], "image"]
            df.at[i, "issues"] = df.at[i, "issues"] + ["exact_duplicate"]
        else:
            first_seen[h] = i

    # Near-duplicates: same scene photographed twice, resized or slightly edited.
    df["group_id"] = near_duplicate_groups(df["phash"].tolist(), cfg["audit"]["phash_threshold"])
    group_sizes = df["group_id"].map(df["group_id"].value_counts())
    df["group_size"] = group_sizes

    n_crop_col, n_weed_col = f"n_{classes[0]}", f"n_{classes[1]}"
    df["category"] = [category(c, w) for c, w in zip(df[n_crop_col], df[n_weed_col])]
    df["usable"] = df["issues"].apply(
        lambda issues: not any(
            i.startswith(("unreadable_image", "missing_label_file", "line")) or i == "exact_duplicate"
            for i in issues
        )
    )
    df["issues"] = df["issues"].apply(lambda x: ";".join(x))
    df.to_csv(out / "image_index.csv", index=False)
    boxes_df.to_csv(out / "boxes.csv", index=False)

    report = {
        "n_images_found": int(len(df)),
        "n_usable_images": int(df["usable"].sum()),
        "image_sizes": df.groupby(["width", "height"]).size().rename("count").reset_index().to_dict("records"),
        "missing_label_files": int(df["issues"].str.contains("missing_label_file").sum()),
        "empty_label_files": int(df["issues"].str.contains("empty_label_file").sum()),
        "invalid_label_lines": int(df["issues"].str.contains("line").sum()),
        "unreadable_images": int(df["issues"].str.contains("unreadable_image").sum()),
        "exact_duplicates_removed": int((df["exact_duplicate_of"] != "").sum()),
        "near_duplicate_groups (size>1)": int((df.groupby("group_id").size() > 1).sum()),
        "images_in_near_duplicate_groups": int((df["group_size"] > 1).sum()),
        "boxes_per_class": boxes_df["class"].value_counts().to_dict(),
        "images_per_category": df["category"].value_counts().to_dict(),
        "boxes_per_image": {
            "mean": float(df["n_boxes"].mean()),
            "median": float(df["n_boxes"].median()),
            "max": int(df["n_boxes"].max()),
        },
        "small_boxes_per_class (<%dpx^2)" % small_px: boxes_df.groupby("class")["small"].sum().astype(int).to_dict(),
        "median_box_side_px_per_class": boxes_df.assign(side=np.sqrt(boxes_df.w_px * boxes_df.h_px))
        .groupby("class")["side"]
        .median()
        .round(1)
        .to_dict(),
    }
    write_json(out / "audit_report.json", report)
    make_audit_figures(df, boxes_df, classes, out)
    print_report(report)
    return df


def print_report(report: dict) -> None:
    print("\n=== Data audit ===")
    for k, v in report.items():
        print(f"{k:40s} {v}")


def make_audit_figures(df: pd.DataFrame, boxes_df: pd.DataFrame, classes: list[str], out: Path) -> None:
    colors = {"crop": "#3F7D4E", "weed": "#E3A23B"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    counts = boxes_df["class"].value_counts().reindex(classes, fill_value=0)
    axes[0].bar(counts.index, counts.values, color=[colors.get(c, "gray") for c in counts.index])
    for x, v in enumerate(counts.values):
        axes[0].text(x, v, str(v), ha="center", va="bottom")
    axes[0].set_title("Boxes per class")
    axes[0].set_ylabel("Number of boxes")

    axes[1].hist(df["n_boxes"], bins=range(0, int(df["n_boxes"].max()) + 2), color="#4A5246")
    axes[1].set_title("Boxes per image")
    axes[1].set_xlabel("Boxes in one image")
    axes[1].set_ylabel("Images")

    side = np.sqrt(boxes_df["w_px"] * boxes_df["h_px"])
    for c in classes:
        axes[2].hist(side[boxes_df["class"] == c], bins=30, alpha=0.6, label=c, color=colors.get(c))
    axes[2].axvline(32, color="black", ls="--", lw=1, label="32 px (small)")
    axes[2].set_title("Box size (square root of area)")
    axes[2].set_xlabel("Pixels")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out / "class_and_box_distribution.png", dpi=120)
    plt.close(fig)

    # Near-duplicate groups: show a few so a person can confirm they really are duplicates.
    groups = df[df["group_size"] > 1].groupby("group_id")["image"].apply(list).head(4)
    if len(groups):
        fig, axes = plt.subplots(len(groups), 2, figsize=(6, 3 * len(groups)), squeeze=False)
        for r, imgs in enumerate(groups):
            for c in range(2):
                ax = axes[r, c]
                ax.axis("off")
                if c < len(imgs):
                    ax.imshow(Image.open(imgs[c]).convert("RGB"))
                    ax.set_title(Path(imgs[c]).name, fontsize=8)
        fig.suptitle("Examples of near-duplicate groups (kept in the same split)")
        fig.tight_layout()
        fig.savefig(out / "near_duplicate_examples.png", dpi=110)
        plt.close(fig)
