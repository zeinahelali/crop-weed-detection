"""Export the MLflow run table (a deliverable) to outputs/mlflow/mlflow_runs.csv."""

from __future__ import annotations

from .utils import out_dir, setup_mlflow


def run_export(cfg: dict):
    mlflow = setup_mlflow(cfg)
    runs = mlflow.search_runs(experiment_names=[cfg["mlflow"]["experiment"]], order_by=["start_time ASC"])
    keep = ["run_id", "tags.mlflow.runName", "tags.stage", "tags.model_key", "status", "start_time", "end_time"]
    keep += sorted(c for c in runs.columns if c.startswith("params."))
    metric_cols = [
        c
        for c in runs.columns
        if c.startswith("metrics.") and (c.startswith(("metrics.val_", "metrics.test_")) or c in ("metrics.params_M", "metrics.GFLOPs", "metrics.epochs_trained"))
    ]
    keep += sorted(metric_cols)
    table = runs[[c for c in keep if c in runs.columns]]
    out = out_dir(cfg, "mlflow")
    table.to_csv(out / "mlflow_runs.csv", index=False)

    client = mlflow.MlflowClient()
    name = cfg["mlflow"]["registered_model"]
    lines = ["version,alias,model_key,seed,val_mAP50_95,test_mAP50_95,run_id"]
    try:
        model = client.get_registered_model(name)
        aliases = {v: a for a, v in model.aliases.items()}
        for mv in client.search_model_versions(f"name='{name}'"):
            t = mv.tags
            lines.append(
                f"{mv.version},{aliases.get(mv.version, '')},{t.get('model_key', '')},{t.get('seed', '')},"
                f"{t.get('val_mAP50_95', '')},{t.get('test_mAP50_95', '')},{mv.run_id}"
            )
    except mlflow.exceptions.MlflowException:
        pass
    (out / "model_registry.csv").write_text("\n".join(lines) + "\n")
    print(f"Exported {len(table)} runs to {out / 'mlflow_runs.csv'} and the registry to {out / 'model_registry.csv'}")
    return table
