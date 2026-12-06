"""API contract tests against the fixed-score stub model (no registry needed)."""
import json
import math

from fastapi.testclient import TestClient
import pytest

from src.api.main import app

GOOD = dict(source="new", animal_id="7022", intake_time="2025-06-02T10:30:00", age_days=2555,
            intake_type="Stray", intake_condition="Injured", sex="Male", neutered=True,
            breed="Labrador Retriever", color="Black")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_URI", "stub")
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    with TestClient(app) as test_client:
        yield test_client


def read_log(tmp_path):
    return [json.loads(line) for line in (tmp_path / "predictions.jsonl").read_text().splitlines()]


def test_health_ready_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert client.get("/ready").status_code == 200
    assert client.get("/model").json()["model_uri"] == "stub"


def test_single_prediction_echoes_key_and_logs_it(client, tmp_path):
    response = client.post("/predict", json=GOOD, headers={"X-Request-ID": "abc123"})
    assert response.status_code == 200
    body = response.json()
    assert body["risk_score"] == pytest.approx(0.3)
    assert (body["source"], body["animal_id"], body["intake_time"]) == ("new", "7022", "2025-06-02T10:30:00")
    assert body["request_id"] == response.headers["X-Request-ID"] == "abc123"
    [entry] = read_log(tmp_path)
    assert entry["animal_id"] == "7022" and entry["breed"] == "Labrador Retriever"
    assert entry["risk_score"] == pytest.approx(0.3) and entry["request_id"] == "abc123"


def test_only_intake_time_and_animal_id_are_required(client):
    response = client.post("/predict", json=dict(animal_id="1", intake_time="2025-06-02T08:00:00"))
    assert response.status_code == 200


def test_unseen_category_is_scored_not_rejected(client):
    assert client.post("/predict", json={**GOOD, "breed": "Never Seen Before"}).status_code == 200


def test_timezone_offset_is_converted_to_austin_local_time(client):
    body = client.post("/predict", json={**GOOD, "intake_time": "2025-06-02T15:30:00+00:00"}).json()
    assert body["intake_time"] == "2025-06-02T10:30:00"


@pytest.mark.parametrize("change", [
    {"age_days": -5},                         # impossible age
    {"age_days": 40 * 365},                   # older than the data contract allows
    {"sex": "M"},                             # category outside the contract
    {"source": "other_system"},
    {"intake_time": "2099-01-01T00:00:00"},   # future intake
    {"intake_time": "not a date"},
    {"animal_id": ""},
    {"label": 1},                             # outcome information must never reach the model
    {"stay_days": 45.0},
])
def test_bad_records_are_rejected(client, change):
    assert client.post("/predict", json={**GOOD, **change}).status_code == 422


def test_missing_intake_time_is_rejected(client):
    record = {k: v for k, v in GOOD.items() if k != "intake_time"}
    assert client.post("/predict", json=record).status_code == 422


def test_nan_age_is_rejected(client):
    payload = json.dumps(GOOD).replace("2555", "NaN")
    response = client.post("/predict", content=payload, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_batch_keeps_input_order(client, tmp_path):
    rows = [{**GOOD, "animal_id": str(i)} for i in range(25)]
    body = client.post("/predict/batch", json={"intakes": rows}).json()
    assert [p["animal_id"] for p in body["predictions"]] == [str(i) for i in range(25)]
    assert len(read_log(tmp_path)) == 25


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"intakes": []}).status_code == 422


def test_watchlist_capacity_is_top_20_percent(client):
    rows = [{**GOOD, "animal_id": str(i), "intake_time": f"2025-06-02T{8 + i % 10:02d}:00:00"} for i in range(11)]
    body = client.post("/watchlist", json={"date": "2025-06-02", "intakes": rows}).json()
    assert body["n_intakes"] == 11 and body["capacity"] == math.ceil(0.2 * 11) == 3
    assert [e["rank"] for e in body["ranked"]] == list(range(1, 12))
    assert sum(e["on_watch_list"] for e in body["ranked"]) == 3
    assert all(e["on_watch_list"] for e in body["ranked"][:3])


def test_watchlist_rejects_other_days_and_duplicates(client):
    other_day = {"date": "2025-06-03", "intakes": [GOOD]}
    assert client.post("/watchlist", json=other_day).status_code == 422
    duplicate = {"date": "2025-06-02", "intakes": [GOOD, GOOD]}
    assert client.post("/watchlist", json=duplicate).status_code == 422


def test_log_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_URI", "stub")
    monkeypatch.setenv("PREDICTION_LOG_PATH", "")
    with TestClient(app) as test_client:
        assert test_client.post("/predict", json=GOOD).status_code == 200
    assert not list(tmp_path.iterdir())


def test_missing_model_returns_503_instead_of_crashing(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'empty.db'}")
    monkeypatch.setenv("MODEL_URI", "models:/does-not-exist@champion")
    monkeypatch.setenv("MODEL_LOAD_RETRIES", "1")
    with TestClient(app) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.get("/ready").status_code == 503
        assert test_client.post("/predict", json=GOOD).status_code == 503


def test_reload_requires_token_when_configured(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "secret")
    assert client.post("/model/reload").status_code == 403
    assert client.post("/model/reload", headers={"X-Admin-Token": "secret"}).status_code == 200
