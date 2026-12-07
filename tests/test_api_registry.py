"""Integration tests: the API loads a real pyfunc model from an MLflow registry by its alias.

A throwaway registry (SQLite in a temp folder) gets a small model built with the same preprocessing
and serving wrapper as the production model, so these tests cover the registry lookup, MLflow schema
enforcement and the request-to-DataFrame conversion without needing the real training data.
"""
import mlflow
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from scripts.publish_model import NAME, publish_synthetic
from src.api.main import app, model_frame
from src.api.schemas import IntakeRecord
from src.modeling.evaluation import top_indices

DAY = "2024-03-05"


def day_of_intakes(n=12):
    rng = np.random.default_rng(7)
    return [dict(source="legacy", animal_id=f"A{i:04d}", intake_time=f"{DAY}T{8 + i % 10:02d}:{i:02d}:00",
                 age_days=float(rng.integers(30, 5000)), intake_type=str(rng.choice(["Stray", "Owner Surrender"])),
                 intake_condition=str(rng.choice(["Normal", "Sick", "Injured"])), sex="Female",
                 neutered=bool(i % 2), breed="Pit Bull Mix", color="Brown")
            for i in range(n)]


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    uri = f"sqlite:///{tmp_path_factory.mktemp('registry') / 'registry.db'}"
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    version = publish_synthetic("9.9.9", "champion")
    yield uri, version
    mlflow.set_tracking_uri(previous)


@pytest.fixture()
def client(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry[0])
    monkeypatch.setenv("MODEL_URI", f"models:/{NAME}@champion")
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    with TestClient(app) as test_client:
        yield test_client


def test_alias_resolves_to_registry_version(client, registry):
    info = client.get("/model").json()
    assert info["version"] == registry[1] and info["semver"] == "9.9.9" and info["run_id"]


def test_api_scores_match_the_registered_model(client):
    rows = day_of_intakes()
    api = [p["risk_score"] for p in client.post("/predict/batch", json={"intakes": rows}).json()["predictions"]]
    direct = mlflow.pyfunc.load_model(f"models:/{NAME}@champion").predict(
        model_frame([IntakeRecord(**r) for r in rows]))
    np.testing.assert_allclose(api, direct, rtol=0, atol=1e-12)
    assert len(set(np.round(api, 6))) > 1          # a real model, not a constant


def test_single_and_batch_agree(client):
    rows = day_of_intakes(5)
    batch = client.post("/predict/batch", json={"intakes": rows}).json()["predictions"]
    single = [client.post("/predict", json=r).json()["risk_score"] for r in rows]
    np.testing.assert_allclose(single, [p["risk_score"] for p in batch], atol=1e-12)


def test_missing_optional_fields_pass_mlflow_schema(client):
    rows = [dict(animal_id="x1", intake_time=f"{DAY}T09:00:00"),
            dict(animal_id="x2", intake_time=f"{DAY}T10:00:00", neutered=None, breed=None, age_days=None),
            dict(animal_id="x3", intake_time=f"{DAY}T11:00:00", neutered=False, sex="Unknown")]
    response = client.post("/predict/batch", json={"intakes": rows})
    assert response.status_code == 200
    assert all(0 <= p["risk_score"] <= 1 for p in response.json()["predictions"])


def test_watchlist_matches_offline_ranking_rule(client):
    rows = day_of_intakes(12)
    body = client.post("/watchlist", json={"date": DAY, "intakes": rows}).json()
    scores = np.array([e["risk_score"] for e in sorted(body["ranked"], key=lambda e: e["animal_id"])])
    keys = pd.DataFrame(rows)[["source", "animal_id", "intake_time"]]
    keys["intake_time"] = pd.to_datetime(keys["intake_time"])
    expected = set(keys.animal_id.iloc[top_indices(keys, scores)])
    assert {e["animal_id"] for e in body["ranked"] if e["on_watch_list"]} == expected
    assert body["capacity"] == 3
    ranked_scores = [e["risk_score"] for e in body["ranked"]]
    assert ranked_scores == sorted(ranked_scores, reverse=True)


def test_reload_picks_up_new_champion(client, registry):
    mlflow.set_tracking_uri(registry[0])
    new_version = publish_synthetic("9.9.10", "champion", C=0.01)
    assert client.get("/model").json()["version"] == registry[1]
    assert client.post("/model/reload").json()["version"] == new_version
    assert client.post("/predict", json=day_of_intakes(1)[0]).json()["model_version"] == new_version
