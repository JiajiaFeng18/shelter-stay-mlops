"""Train on legacy dog intakes, evaluate against the fixed rule and register in MLflow."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

from flaml import AutoML
import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.modeling.evaluation import cohort, ranking_metrics
from src.modeling.features import INPUTS, baseline_score, preprocessor
from src.modeling.report import make_report
from src.modeling.serving import IntakeRisk, signature

NAME = "shelter-stay-risk"
SEED = 42
ARTIFACTS = Path("mlruns")


def legacy_events(path):
    rows = pd.read_parquet(path)
    return rows[rows["source"].eq("legacy")].copy()


def compare(rows, scores, split):
    return [dict(split=split, model=name, **ranking_metrics(rows, values))
            for name, values in [("age_condition_rule", baseline_score(rows)), ("flaml", scores)]]


def publish(final, refit, dest, run_id, semver, champion, estimator, config):
    dependencies = ["mlflow", "pandas", "numpy", "scikit-learn", "lightgbm", "cloudpickle", "scipy"]
    example = refit.loc[:, INPUTS].iloc[[0]].copy()
    example["intake_time"] = example.intake_time.dt.strftime("%Y-%m-%dT%H:%M:%S")
    example = pd.DataFrame(example.dropna(axis=1).to_dict('records'))
    mlflow.pyfunc.log_model("model", python_model=IntakeRisk(final), signature=signature(),
                            input_example=example, code_paths=["src"],
                            pip_requirements=[f"{d}=={version(d)}" for d in dependencies])
    uri = f"runs:/{run_id}/model"
    loaded = mlflow.pyfunc.load_model(uri)
    np.testing.assert_allclose(loaded.predict(example), final.predict_proba(example)[:, 1])
    mv = mlflow.register_model(uri, NAME)
    client = MlflowClient()
    client.set_model_version_tag(NAME, mv.version, "semver", semver)
    model_uri = f"models:/{NAME}/{mv.version}"
    if champion:
        client.set_registered_model_alias(NAME, "champion", mv.version)
        model_uri = f"models:/{NAME}@champion"
    np.testing.assert_allclose(mlflow.pyfunc.load_model(model_uri).predict(example), loaded.predict(example))
    receipt = dict(run_id=run_id, registered_name=NAME, registry_version=mv.version, semver=semver,
                   model_uri=model_uri, best_estimator=estimator, best_config=config,
                   sample_request=example.to_dict("records")[0], sample_score=float(loaded.predict(example)[0]))
    (dest / "model.json").write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    mlflow.log_artifacts(str(dest), "evaluation")
    return model_uri


def run(interim, results, budget, semver, champion):
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", semver) or budget < 1:
        raise ValueError("Supply a positive budget and a MAJOR.MINOR.PATCH version")
    paths = [interim / f"{kind}_clean.parquet" for kind in ("intakes", "outcomes")]
    intakes, outcomes = [legacy_events(path) for path in paths]
    train, tr = cohort(intakes, outcomes, "2021-01-01", "2023-01-01", "2023-01-01")
    valid, va = cohort(intakes, outcomes, "2023-01-01", "2024-01-01", "2024-01-01")
    # Recompute even the old training labels: at final fit, Dec 2023 outcomes are available.
    refit, rf = cohort(intakes, outcomes, "2021-01-01", "2024-01-01", "2024-01-01")
    tr_x, va_x = train[INPUTS], valid[INPUTS]
    prep = preprocessor()
    x = prep.fit_transform(tr_x)
    xv = prep.transform(va_x)
    ARTIFACTS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/registry.db"))
    mlflow.set_experiment("shelter-stay-modeling")
    with mlflow.start_run() as active:
        run_id = active.info.run_id
        dest = results / run_id
        dest.mkdir(parents=True, exist_ok=False)
        mlflow.log_params(dict(seed=SEED, budget_seconds=budget, semver=semver, objective="average_precision",
                               candidates="lgbm,rf", test_start="2024-01-01", test_end_exclusive="2025-04-01"))
        for path in paths:
            with path.open("rb") as file:
                mlflow.set_tag(path.stem + "_sha256", hashlib.file_digest(file, "sha256").hexdigest())
        automl = AutoML()
        automl.fit(X_train=x, y_train=train.label.astype(int).to_numpy(),
                   X_val=xv, y_val=valid.label.astype(int).to_numpy(), metric="ap",
                   eval_method="holdout", task="classification", estimator_list=["lgbm", "rf"],
                   retrain_full=False, sample=False, auto_augment=False, skip_transform=True,
                   time_budget=budget, seed=SEED, n_jobs=2, mlflow_logging=False,
                   log_file_name=str(dest / "flaml.log"), log_type="all", verbose=0)
        val_scores = automl.predict_proba(xv)[:, 1]
        comparison = compare(valid, val_scores, "validation")
        # Freeze the selected estimator/config before constructing the held-out test cohort.
        final = Pipeline([("features", preprocessor()), ("classifier", clone(automl.model.estimator))])
        final.fit(refit[INPUTS], refit.label.astype(int))
        test, te = cohort(intakes, outcomes, "2024-01-01", "2025-04-01", "2025-05-06")
        risk = final.predict_proba(test[INPUTS])[:, 1]
        comparison.extend(compare(test, risk, "test"))
        table = pd.DataFrame(comparison)
        table.to_csv(dest / "comparison.csv", index=False)
        pd.DataFrame([tr, va, rf, te], index=["training", "validation", "final_fit", "test"]).to_csv(
            dest / "cohorts.csv", index_label="cohort")
        scored = test[["source", "animal_id", "intake_time", "label", "label_status"]].copy()
        scored["risk_score"] = risk
        scored["baseline_score"] = baseline_score(test)
        scored.to_parquet(dest / "test_scores.parquet", index=False)
        make_report(dest)
        for row in comparison:
            prefix = row["split"] + "_" + row["model"] + "_"
            mlflow.log_metrics({prefix+k: row[k] for k in ("pr_auc_ap", "recall_at_20")})
        mlflow.log_param("best_estimator", automl.best_estimator)
        mlflow.log_dict(automl.best_config, "best_config.json")
        model_uri = publish(final, refit, dest, run_id, semver, champion, automl.best_estimator, automl.best_config)
        print(table.to_string(index=False))
        print(f"Saved {dest}; registered {model_uri}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim", type=Path, default=Path("data/interim"))
    parser.add_argument("--results", type=Path, default=Path("reports/modeling"))
    parser.add_argument("--budget", type=int, default=120)
    parser.add_argument("--semver", default="1.0.0")
    parser.add_argument("--champion", action="store_true", help="Point the serving alias to this version")
    args = parser.parse_args()
    run(args.interim, args.results, args.budget, args.semver, args.champion)


if __name__ == "__main__":
    main()
