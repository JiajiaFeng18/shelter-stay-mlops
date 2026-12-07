"""Register a model in the MLflow registry and point the serving alias at it.

Two uses:
    # Copy an exported MLflow model directory (e.g. the extracted shelter-stay-risk-1.0.0.zip)
    # from a local registry into the shared one used by docker compose.
    MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -m scripts.publish_model --model-dir path/to/model --semver 1.0.0

    # Fit a tiny model on synthetic intakes. Only for CI and smoke tests of the serving stack;
    # its scores mean nothing.
    MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -m scripts.publish_model --synthetic --semver 0.0.1

Normal training (python -m src.modeling.train --champion) registers directly and does not need this.
"""
import argparse
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling.features import INPUTS, preprocessor
from src.modeling.serving import IntakeRisk, signature

NAME = "shelter-stay-risk"


def synthetic_intakes(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Plausible intake rows where older and sick or injured dogs are more often long stays."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        "intake_time": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 365 * 24, n), unit="h"),
        "age_days": rng.integers(30, 15 * 365, n).astype(float),
        "intake_type": rng.choice(["Stray", "Owner Surrender", "Public Assist"], n),
        "intake_condition": rng.choice(["Normal", "Sick", "Injured", "Nursing"], n, p=[.7, .1, .1, .1]),
        "sex": rng.choice(["Male", "Female", "Unknown"], n, p=[.48, .48, .04]),
        "neutered": rng.choice([True, False], n),
        "breed": rng.choice(["Pit Bull Mix", "Labrador Retriever Mix", "Chihuahua Shorthair", "Mixed Breed"], n),
        "color": rng.choice(["Black/White", "Brown", "Tan", "Black"], n),
    })
    logit = -1.5 + data["age_days"] / 2000 + data["intake_condition"].isin(["Sick", "Injured"]) * 1.2
    data["label"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    data["intake_time"] = data["intake_time"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return data


def fit_synthetic(seed: int = 0, C: float = 1.0) -> Pipeline:
    data = synthetic_intakes(seed=seed)
    model = Pipeline([("features", preprocessor()), ("classifier", LogisticRegression(C=C, max_iter=1000))])
    return model.fit(data[INPUTS], data["label"])


def register(run_id: str, semver: str, alias: str | None, name: str = NAME, purpose: str | None = None) -> str:
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    client = MlflowClient()
    client.set_model_version_tag(name, mv.version, "semver", semver)
    if purpose:
        client.set_model_version_tag(name, mv.version, "purpose", purpose)
    if alias:
        client.set_registered_model_alias(name, alias, mv.version)
    return str(mv.version)


def publish_synthetic(semver: str, alias: str | None, name: str = NAME, C: float = 1.0) -> str:
    pipeline = fit_synthetic(C=C)
    example = synthetic_intakes(n=1)[INPUTS]
    mlflow.set_experiment("shelter-stay-smoke-test")
    with mlflow.start_run() as run:
        mlflow.pyfunc.log_model("model", python_model=IntakeRisk(pipeline), signature=signature(),
                                input_example=example, code_paths=["src"])
    return register(run.info.run_id, semver, alias, name, purpose="smoke-test")


def publish_directory(model_dir: Path, semver: str, alias: str | None, name: str = NAME) -> str:
    if not (model_dir / "MLmodel").exists():
        raise FileNotFoundError(f"{model_dir} is not an MLflow model directory (no MLmodel file)")
    mlflow.set_experiment("shelter-stay-modeling")
    with mlflow.start_run() as run:
        mlflow.set_tag("imported_from", str(model_dir))
        mlflow.log_artifacts(str(model_dir), "model")
    return register(run.info.run_id, semver, alias, name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path, help="exported MLflow model directory")
    source.add_argument("--synthetic", action="store_true", help="fit a throwaway model for smoke tests")
    parser.add_argument("--semver", required=True)
    parser.add_argument("--alias", default="champion", help="alias to move; pass '' to leave aliases alone")
    args = parser.parse_args()

    print("Tracking URI:", os.getenv("MLFLOW_TRACKING_URI", mlflow.get_tracking_uri()))
    alias = args.alias or None
    version = (publish_synthetic(args.semver, alias) if args.synthetic
               else publish_directory(args.model_dir, args.semver, alias))
    print(f"Registered {NAME} version {version} (semver {args.semver})" + (f", alias @{alias}" if alias else ""))


if __name__ == "__main__":
    main()
