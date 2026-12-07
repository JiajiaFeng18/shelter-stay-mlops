"""Load the serving model from the MLflow registry by alias.

The API always asks for `models:/shelter-stay-risk@champion`, so publishing a new model only means
moving the alias in the registry; the API code and image stay the same. `MODEL_URI=stub` swaps in a
fixed-score model so the API, CI and monitoring can run without a registry.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import re
import time
from typing import Callable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

STUB_SCORE = 0.3
REGISTRY_URI = re.compile(r"^models:/(?P<name>[^/@]+)(?:@(?P<alias>[^/]+)|/(?P<version>\d+))$")


@dataclass
class LoadedModel:
    predict: Callable[[pd.DataFrame], np.ndarray]
    info: dict
    # Category values seen in training, used by monitoring to count unseen values. Empty for the stub.
    vocabulary: dict = field(default_factory=dict)


def _stub() -> LoadedModel:
    return LoadedModel(predict=lambda frame: np.full(len(frame), STUB_SCORE),
                       info=dict(model_uri="stub", name="stub", version="stub", semver=None, run_id=None))


def _registry_info(model_uri: str) -> dict:
    """Resolve the alias to a concrete registry version so every prediction can be traced."""
    from mlflow import MlflowClient

    info = dict(model_uri=model_uri, name=None, version=None, semver=None, run_id=None)
    match = REGISTRY_URI.match(model_uri)
    if not match:
        return info
    client = MlflowClient()
    name = match["name"]
    mv = (client.get_model_version_by_alias(name, match["alias"]) if match["alias"]
          else client.get_model_version(name, match["version"]))
    info.update(name=name, version=str(mv.version), semver=mv.tags.get("semver"), run_id=mv.run_id)
    return info


def load_model(model_uri: str, tracking_uri: str | None, retries: int = 1, wait_seconds: float = 3) -> LoadedModel:
    """Load a pyfunc model, retrying while the tracking server starts up."""
    if model_uri == "stub":
        model = _stub()
    else:
        import mlflow

        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        for attempt in range(1, retries + 1):
            try:
                # Resolve the version first so the alias cannot move between the two calls.
                info = _registry_info(model_uri)
                uri = f"models:/{info['name']}/{info['version']}" if info["version"] else model_uri
                pyfunc = mlflow.pyfunc.load_model(uri)
                from src.api.metrics import training_vocabulary

                model = LoadedModel(predict=lambda frame: np.asarray(pyfunc.predict(frame), dtype=float),
                                    info=info, vocabulary=training_vocabulary(pyfunc))
                break
            except Exception as err:  # registry not up yet, alias missing, artifact unreachable
                if attempt == retries:
                    raise
                log.warning("Model load attempt %d/%d failed: %s", attempt, retries, err)
                time.sleep(wait_seconds)
    model.info["loaded_at"] = datetime.now(timezone.utc)
    log.info("Loaded %s (version %s, semver %s)", model.info["model_uri"], model.info["version"],
             model.info["semver"])
    return model
