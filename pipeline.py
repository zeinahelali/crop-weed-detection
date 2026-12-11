"""Run the project pipeline, one stage at a time or all at once.

    python pipeline.py audit      # A. data audit
    python pipeline.py split      # B. leakage-safe split
    python pipeline.py tune       # E. tune main models on the validation set
    python pipeline.py final      # D/E. baseline + main models, 3 seeds each
    python pipeline.py ablation   # optional: CBAM-only and P2-only models
    python pipeline.py test       # F. test once + error analysis
    python pipeline.py register   # MLflow Model Registry: champion / challenger
    python pipeline.py xai        # G. EigenCAM explanations of the champion
    python pipeline.py export     # MLflow run table for the report
    python pipeline.py all        # every stage above except ablation, in order

Add --config configs/smoke.yaml for a quick test run.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

from src.utils import load_config

STAGES = ["audit", "split", "tune", "final", "test", "register", "xai", "export"]


def run_stage(stage: str, cfg: dict, force: bool = False) -> None:
    print(f"\n######## {stage} ########")
    if stage == "audit":
        from src.data_audit import run_audit

        run_audit(cfg)
    elif stage == "split":
        from src.split import run_split

        run_split(cfg)
    elif stage == "tune":
        from src.train import run_tuning

        run_tuning(cfg)
    elif stage == "final":
        from src.train import run_final

        run_final(cfg)
    elif stage == "ablation":
        from src.train import run_final

        run_final(cfg, include_ablation=True)
    elif stage == "test":
        from src.evaluate import run_test

        run_test(cfg, force=force)
    elif stage == "register":
        from src.registry import run_registry

        run_registry(cfg)
    elif stage == "xai":
        from src.xai import run_xai

        run_xai(cfg)
    elif stage == "export":
        from src.export_runs import run_export

        run_export(cfg)
    else:
        raise ValueError(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES + ["ablation", "all"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--force", action="store_true", help="allow a second use of the test set (recorded)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    for stage in STAGES if args.stage == "all" else [args.stage]:
        run_stage(stage, cfg, force=args.force)


if __name__ == "__main__":
    main()
