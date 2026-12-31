"""Register the best models in the MLflow Model Registry and mark champion / challenger.

For each model type (baseline and main models), the seed with the best validation
mAP50-95 is registered as a new version of one registered model. The model type
ranked first on mean validation mAP50-95 gets the alias `champion`, the second
`challenger`. Later steps (XAI) load `models:/<name>@champion`.

The ranking comes from the validation set, decided before the test set was used. If
the test ranking disagrees, it is reported, but the champion is not switched, because
choosing by test results would leak the test set into model selection.
"""

from __future__ import annotations

import pandas as pd

from .train import final_runs
from .utils import out_dir, read_json, setup_mlflow, write_json


def run_registry(cfg: dict) -> dict:
    mlflow = setup_mlflow(cfg)
    client = mlflow.MlflowClient()
    name = cfg["mlflow"]["registered_model"]
    selection = read_json(out_dir(cfg, "final") / "selection.json")
    ranking = selection["ranking"]
    runs = final_runs(cfg)

    try:
        client.create_registered_model(name, description="Sesame crop and weed detector (YOLO). Champion chosen on validation mAP50-95.")
    except mlflow.exceptions.MlflowException:
        pass  # already exists

    registered = {}
    for rank, key in enumerate(ranking):
        best_seed = runs[runs["model_key"] == key].sort_values("val_mAP50_95", ascending=False).iloc[0]
        uri = best_seed.get("model_uri")
        if not isinstance(uri, str) or not uri:
            uri = f"runs:/{best_seed['run_id']}/model"
        version = mlflow.register_model(uri, name)
        tags = {
            "model_key": key,
            "seed": str(best_seed["seed"]),
            "rank_on_validation": str(rank + 1),
            "val_mAP50_95": f"{best_seed['val_mAP50_95']:.4f}",
        }
        if "test_mAP50_95" in best_seed and pd.notna(best_seed["test_mAP50_95"]):
            tags["test_mAP50_95"] = f"{best_seed['test_mAP50_95']:.4f}"
        for k, v in tags.items():
            client.set_model_version_tag(name, version.version, k, v)
        registered[key] = {"version": version.version, "run_id": best_seed["run_id"], **tags}
        print(f"Registered {key} (seed {best_seed['seed']}) as {name} version {version.version}")

    client.set_registered_model_alias(name, "champion", registered[ranking[0]]["version"])
    if len(ranking) > 1:
        client.set_registered_model_alias(name, "challenger", registered[ranking[1]]["version"])
    print(f"champion = {ranking[0]} (v{registered[ranking[0]]['version']})")
    if len(ranking) > 1:
        print(f"challenger = {ranking[1]} (v{registered[ranking[1]]['version']})")

    # Report (but do not act on) any disagreement between validation and test rankings.
    test_summary = out_dir(cfg, "test") / "test_summary.csv"
    note = None
    if test_summary.exists():
        t = pd.read_csv(test_summary)
        t = t[t["model_key"].isin(ranking)].sort_values("test_mAP50_95_mean", ascending=False)
        test_ranking = t["model_key"].tolist()
        if test_ranking and test_ranking[0] != ranking[0]:
            note = f"On the test set {test_ranking[0]} scored highest, but the champion stays {ranking[0]} because it was chosen on validation."
            print("NOTE:", note)

    result = {"registered_model": name, "champion": ranking[0], "challenger": ranking[1] if len(ranking) > 1 else None, "versions": registered, "note": note}
    write_json(out_dir(cfg, "registry") / "registry.json", result)
    return result
