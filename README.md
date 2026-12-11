# Lightweight Crop and Weed Detection in Sesame Fields

Selected Topics in AI, Phase 2 (Code, MLOps and Explainable AI) · Newgiza University

**Team:** Zeina Helali (202302006) · Jodie Ehab (2023006270)

We detect sesame plants (`crop`) and weeds (`weed`) in field photos with YOLO object detectors.
The pipeline goes from the raw Kaggle images to a tested, registered and explained model, without
data leakage. Every run is tracked in MLflow.

| Role | Model | Why |
|---|---|---|
| Baseline | YOLOv8n, default settings | the bar every model must beat |
| Main model 1 | YOLO11n, tuned | newer standard lightweight detector |
| Main model 2 (ours) | YOLO11n + CBAM + P2 head, tuned | attention to separate look-alike plants, and an extra high-resolution head for small weeds (Phase 1 research gap) |

Dataset: [Crop and Weed Detection Data with Bounding Boxes](https://www.kaggle.com/datasets/ravirajsinh45/crop-and-weed-detection-data-with-bounding-boxes)
(1,300 images of sesame fields, 512 × 512 px, YOLO-format boxes, classes `0 = crop`, `1 = weed`).

---

## Where each requirement is met

| # | Grading criterion | Where |
|---|---|---|
| 1 | Data audit and leakage-safe split | `src/data_audit.py`, `src/split.py`, notebook 01 |
| 2 | Baseline and main models | `configs/config.yaml`, `models/*.yaml`, `src/train.py`, notebook 02 |
| 3 | Evaluation | `src/evaluate.py`, notebook 03 (test once, mean ± std over 3 seeds, error analysis) |
| 4 | MLflow experiment tracking | `src/train.py` (one run per training), `src/export_runs.py` |
| 5 | MLflow Model Registry | `src/mlflow_model.py`, `src/registry.py` (aliases `champion`, `challenger`) |
| 6 | GitHub repository | this repository: code, notebooks saved with outputs, README |
| 7 | Explainable AI | `src/xai.py`, notebook 04 (EigenCAM: global view, local view, sanity checks, limits) |
| 8 | Updated paper | separate PDF, using the tables and figures in `outputs/` |

## Repository layout

```
configs/config.yaml        all settings (paths, split, training, tuning grid, models, MLflow)
configs/smoke.yaml         tiny settings to check the code runs (results are meaningless)
models/                    YOLO11n + CBAM + P2 (ours) and the two ablation variants
src/
  data_audit.py            A. class counts, invalid labels, exact and near duplicates
  split.py                 B. stratified, grouped, seeded split + leakage checks
  train.py                 D/E. tuning on validation, final training over 3 seeds, MLflow logging
  evaluate.py              F. test once (locked), mean ± std, error analysis
  mlflow_model.py          wraps YOLO weights as an MLflow model
  registry.py              registers models, sets champion / challenger
  xai.py                   G. EigenCAM on the champion's backbone
  export_runs.py           MLflow run table and registry as CSV
  utils.py                 config, seeding, MLflow setup, model building
notebooks/                 01 audit & split · 02 training · 03 test & registry · 04 XAI
pipeline.py                command-line entry point for every stage
tests/make_synthetic_data.py  fake data for the smoke test
outputs/                   reports, tables and figures produced by the pipeline (committed)
```

## How to run

### On Google Colab (recommended: free GPU)

1. In Colab, mount Google Drive and clone the repository into it, so results survive a disconnect:
   ```python
   from google.colab import drive; drive.mount("/content/drive")
   %cd /content/drive/MyDrive
   !git clone https://github.com/<your-account>/crop-weed-detection.git
   ```
2. Open the notebooks from Drive in order: **01 → 02 → 03 → 04**. Set *Runtime → Change runtime
   type → T4 GPU* for notebooks 02–04. The first cell of each notebook installs the requirements.
3. Notebook 01 downloads the dataset with `kagglehub`. If it asks for credentials, download the zip
   from Kaggle and unzip it into `data/raw/`.
4. Training (notebook 02) is the long step: 8 tuning runs (30 epochs) and 9 final runs
   (60 epochs). Expect about 3.5–4 hours on a free T4, so start early. Finished runs are skipped when you run it again,
   so a disconnect only loses the run in progress. To shorten it, lower `tuning.epochs`, the grid or
   `train.epochs` in `configs/config.yaml`, and say so in the paper.
5. Save each notebook **with its outputs** (*File → Save*) and commit it.

### On your own computer

```bash
pip install -r requirements.txt
python pipeline.py all            # audit, split, tune, final, test, register, xai, export
python pipeline.py ablation       # optional: CBAM-only and P2-only models
```

Each stage can also be run alone, for example `python pipeline.py audit`.

### Check the code without the dataset (a few minutes on a CPU)

```bash
python tests/make_synthetic_data.py
python pipeline.py all --config configs/smoke.yaml
```

## The pipeline in detail

**A. Data audit** (`outputs/audit/`). Reads every image and label. Reports unreadable images,
missing, empty or invalid label lines, boxes per class, boxes per image and box sizes (including
objects under 32 × 32 px). It finds **exact duplicates** (same MD5 hash), which are removed, and
**near-duplicates** (perceptual hash within 6 bits), which are joined into groups. The dataset has
no patients or subjects; repeated photos are its leakage risk. Check `near_duplicate_examples.png`
by eye.

**B. Split first** (`outputs/split/`). About 80 / 10 / 10 with `StratifiedGroupKFold`: stratified by
image type (crop only / weed only / both), grouped by near-duplicate group, seed 42. The code
asserts that no image, file hash or group appears in two splits, and reports the smallest
perceptual-hash distance between splits.

**C. Pre-processing without leakage.** Pixels are scaled by a fixed 1/255, so nothing is learned
from the data. Augmentation (mosaic, flips, HSV colour shifts) runs on the training set only.
Early stopping and tuning use the validation set.

**D/E. Models** (`outputs/tuning/`, `outputs/final/`). Every model uses the same split, image size
(512), epochs (60), batch size and early stopping (patience 20). The baseline keeps library
defaults. Each main model uses the AdamW optimizer and is tuned on the validation set over
`lr0 ∈ {0.002, 0.001}` and `mosaic ∈ {1.0, 0.5}` (30 epochs per tuning run). The optimizer is
set explicitly because Ultralytics' default `optimizer=auto` ignores the given learning rate;
the code refuses to run if that combination is configured. Then every model is trained with seeds 0, 1 and 2. The models are ranked by
**mean validation mAP@0.5:0.95**.

**F. Test once** (`outputs/test/`). Every final run is evaluated on the test set one time.
`TEST_LOCK.json` records this; a second evaluation needs `--force` and is recorded too. We report
precision, recall, mAP@0.5, mAP@0.5:0.95, per-class AP and recall, parameters and GFLOPs as
mean ± std over seeds. The error analysis uses the best model from validation. It counts correct
boxes, missed plants, false alarms and crop/weed mix-ups, compares miss rates of small and larger
objects, and saves galleries of the worst and best test images.

**Model Registry.** The best seed of each model type is registered as a version of
`crop-weed-detector`. The model first on validation gets the alias `champion`, the second
`challenger`. The champion is never switched based on test results. If the test ranking differs,
it is reported in `outputs/registry/registry.json`.

**G. Explainability** (`outputs/xai/`). EigenCAM on the last backbone layer of the champion, loaded
from `models:/crop-weed-detector@champion`.
* *Global view:* the share of attention on crop boxes, weed boxes, soil and a 5 % image border,
  divided by their share of the image area ("enrichment"), plus the average map, to spot position
  bias or a border shortcut.
* *Local view:* correct and wrong test images, with ground truth, predictions and the map.
* *Sanity checks:* (1) random weights should change the map (Spearman ρ < 0.5); (2) small noise
  and a 5 % brightness change should not (ρ > 0.8).
* *Limits:* EigenCAM is class-agnostic and coarse (stride 32), and it shows what the model used,
  not whether the decision was right.

## MLflow

Everything is stored locally in `mlflow.db` (runs and registry) and `mlruns/` (artifacts).
Each training run logs its parameters, per-epoch losses and validation metrics, final validation
and test metrics, model size, plots and weights. Final runs also log an MLflow model for the registry.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000    # then open http://localhost:5000
```

Screenshots for the submission:
1. the experiment's run table (all tuning and final runs);
2. one final run: parameters, metrics and the mAP charts;
3. a *Compare* view of the final runs;
4. the Model Registry page of `crop-weed-detector`, showing the `champion` and `challenger` aliases.

`python pipeline.py export` writes the run table to `outputs/mlflow/mlflow_runs.csv` and the
registry to `outputs/mlflow/model_registry.csv`.

## Reproducibility

All settings are in `configs/config.yaml`. The split seed is fixed (42), training seeds are fixed
(0, 1, 2) with `deterministic=True`, and the exact files in each split are listed in
`outputs/split/{train,val,test}_files.txt`. GPU training can still differ slightly between
machines.

## Team contributions

Each member commits their own work from their own GitHub account. Our split:

| Member | Parts |
|---|---|
| Zeina Helali | data audit, split, test evaluation and error analysis, XAI (`data_audit.py`, `split.py`, `evaluate.py`, `xai.py`, notebooks 01 and 04) |
| Jodie Ehab | model architectures, training and tuning, MLflow tracking and registry (`models/`, `train.py`, `mlflow_model.py`, `registry.py`, `export_runs.py`, notebooks 02 and 03) |
| Both | `utils.py`, `pipeline.py`, configuration, README, paper |

## Results

*Fill in after running notebooks 02 and 03 (copy from `outputs/test/test_summary.md`).*
