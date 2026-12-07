"""Monitoring (role D): API metrics, the changed/dirty test sets, and the batch monitoring job."""
import json

import mlflow
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from scripts.make_changed_test import make
from scripts.publish_model import NAME, publish_synthetic, synthetic_intakes
from src.api.main import app
from src.monitoring.job import read_log, run

DAY = "2024-03-05"


def metric(client, name, **labels) -> float:
    """Value of one sample from /metrics (0 if absent)."""
    from prometheus_client.parser import text_string_to_metric_families

    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == name and all(sample.labels.get(k) == v for k, v in labels.items()):
                return sample.value
    return 0.0


def intake(i, **changes):
    row = dict(source="legacy", animal_id=f"M{i:04d}", intake_time=f"{DAY}T09:{i % 60:02d}:00", age_days=900.0,
               intake_type="Stray", intake_condition="Normal", sex="Female", neutered=True,
               breed="Pit Bull Mix", color="Brown")
    row.update(changes)
    return row


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    uri = f"sqlite:///{tmp_path_factory.mktemp('registry') / 'registry.db'}"
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)
    publish_synthetic("9.9.9", "champion")
    yield uri
    mlflow.set_tracking_uri(previous)


@pytest.fixture()
def client(registry, tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", registry)
    monkeypatch.setenv("MODEL_URI", f"models:/{NAME}@champion")
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    with TestClient(app) as test_client:
        yield test_client


def test_metrics_endpoint_reports_model_and_scores(client):
    before = metric(client, "shelter_records_scored_total", endpoint="predict_batch")
    client.post("/predict/batch", json={"intakes": [intake(i) for i in range(5)]})
    assert metric(client, "shelter_records_scored_total", endpoint="predict_batch") == before + 5
    assert metric(client, "shelter_model_info", semver="9.9.9") == 1
    assert metric(client, "shelter_risk_score_count") >= 5


def test_unseen_categories_and_missing_values_are_counted(client):
    unseen = metric(client, "shelter_feature_unseen_total", feature="intake_type")
    missing = metric(client, "shelter_feature_missing_total", feature="color")
    rows = [intake(1, intake_type="Normal"), intake(2, intake_type="Injured"), intake(3, color=None)]
    assert client.post("/predict/batch", json={"intakes": rows}).status_code == 200   # still scored
    assert metric(client, "shelter_feature_unseen_total", feature="intake_type") == unseen + 2
    assert metric(client, "shelter_feature_missing_total", feature="color") == missing + 1


def test_rejections_are_counted_once_per_record(client):
    before = metric(client, "shelter_records_rejected_any_total")
    age = metric(client, "shelter_records_rejected_total", field="age_days", reason="greater_than_equal")
    rows = [intake(1, age_days=-30), intake(2, age_days=-1, sex="Neutered Male"), intake(3)]
    assert client.post("/predict/batch", json={"intakes": rows}).status_code == 422
    assert metric(client, "shelter_records_rejected_any_total") == before + 2
    assert metric(client, "shelter_records_rejected_total", field="age_days", reason="greater_than_equal") == age + 2


def test_changed_test_set_changes_two_or_more_features():
    rows = synthetic_intakes(300).assign(source="legacy", animal_id=[f"C{i}" for i in range(300)])
    out, summary = make(rows, "changed")
    assert {"age_days", "intake_type", "intake_condition"} <= set(summary["changes"])
    assert (out["intake_type"] == rows["intake_condition"]).all()
    pd.testing.assert_series_equal(out["label"], rows["label"])          # labels and keys untouched
    pd.testing.assert_series_equal(out["animal_id"], rows["animal_id"])


def test_dirty_test_set_has_values_the_api_must_refuse():
    rows = synthetic_intakes(300).assign(source="legacy", animal_id=[f"D{i}" for i in range(300)])
    out, summary = make(rows, "dirty")
    assert "color" not in out and summary["changes"]["color"] == "column removed"
    assert (out["age_days"] < 0).any() and (out["age_days"] > 30 * 365).any()
    assert (out["sex"] == "Neutered Male").any()


def test_monitoring_job_flags_drift_and_performance_drop(client, tmp_path):
    rows = synthetic_intakes(1500, seed=3)
    rows = rows.assign(source="legacy", animal_id=[f"J{i:05d}" for i in range(len(rows))])
    changed, _ = make(rows, "changed")
    for tag, data in [("clean", rows), ("changed", changed)]:
        records = data.drop(columns="label").astype(object).where(data.notna(), None).to_dict("records")
        resp = client.post("/predict/batch", json={"intakes": records}, headers={"X-Request-ID": f"{tag}-batch0"})
        assert resp.status_code == 200
    log = tmp_path / "predictions.jsonl"
    assert len(read_log(log, "changed")) == len(rows)

    labels = tmp_path / "labels.parquet"
    rows.to_parquet(labels)
    clean = run(log, "clean", reference_tag="clean", labels_file=labels, out_dir=tmp_path / "out")
    drifted = run(log, "changed", reference_tag="clean", labels_file=labels, out_dir=tmp_path / "out")

    assert clean["drift"]["drifted_features"] == 0
    flagged = {c for c, info in drifted["drift"]["columns"].items() if info["drifted"]}
    assert {"age_days", "intake_type", "intake_condition"} <= flagged
    assert drifted["unseen_share"]["intake_type"] > 0.5
    assert drifted["performance"]["pr_auc_ap"] < clean["performance"]["pr_auc_ap"]
    assert (tmp_path / "out" / "changed" / "drift_report.html").stat().st_size > 10_000
    assert json.loads((tmp_path / "out" / "changed" / "summary.json").read_text())["records"] == len(rows)
