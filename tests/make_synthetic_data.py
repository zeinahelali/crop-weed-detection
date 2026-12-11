"""Make a tiny fake dataset in the same format as the Kaggle data, to test the pipeline.

Crops are drawn as clusters of round green leaves, weeds as thin dark-green blades, on a
brown soil background. A few exact and near duplicates are added on purpose so the
audit and the grouped split can be checked.

    python tests/make_synthetic_data.py --out data/raw_synthetic --n 80
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance


def make_image(rng, size=512):
    soil = rng.integers(95, 140)
    img = Image.new("RGB", (size, size), (soil + 25, soil, soil - 40))
    d = ImageDraw.Draw(img)
    for _ in range(300):  # soil texture
        x, y = rng.integers(0, size, 2)
        g = int(rng.integers(-30, 30))
        d.point((int(x), int(y)), fill=(soil + 25 + g, soil + g, soil - 40 + g))
    labels = []
    for _ in range(rng.integers(1, 5)):
        cls = int(rng.integers(0, 2))
        s = int(rng.integers(24, 110))
        x0, y0 = (int(v) for v in rng.integers(0, size - s, 2))
        if cls == 0:  # crop: round leaves
            for _ in range(5):
                r = s // 4
                cx, cy = x0 + int(rng.integers(r, s - r)), y0 + int(rng.integers(r, s - r))
                d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(60, 150, 60))
        else:  # weed: thin blades
            for _ in range(6):
                x1, y1 = x0 + int(rng.integers(0, s)), y0 + int(rng.integers(0, s))
                d.line((x0 + s // 2, y0 + s // 2, x1, y1), fill=(30, 100, 40), width=3)
        labels.append(f"{cls} {(x0 + s / 2) / size:.6f} {(y0 + s / 2) / size:.6f} {s / size:.6f} {s / size:.6f}")
    return img, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/raw_synthetic")
    p.add_argument("--n", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out) / "agri_data" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "classes.txt").write_text("crop\nweed\n")
    for i in range(a.n):
        img, labels = make_image(rng)
        img.save(out / f"agri_0_{i}.jpeg", quality=92)
        (out / f"agri_0_{i}.txt").write_text("\n".join(labels) + "\n")
    for i in range(3):  # exact duplicates (same bytes)
        (out / f"agri_dup_{i}.jpeg").write_bytes((out / f"agri_0_{i}.jpeg").read_bytes())
        (out / f"agri_dup_{i}.txt").write_text((out / f"agri_0_{i}.txt").read_text())
    for i in range(3, 6):  # near duplicates (slightly brighter copy)
        im = ImageEnhance.Brightness(Image.open(out / f"agri_0_{i}.jpeg")).enhance(1.08)
        im.save(out / f"agri_near_{i}.jpeg", quality=85)
        (out / f"agri_near_{i}.txt").write_text((out / f"agri_0_{i}.txt").read_text())
    print(f"Wrote {a.n + 6} synthetic images to {out}")


if __name__ == "__main__":
    main()
