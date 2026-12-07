# Monitoring Guide

Monitoring answers three questions about the deployed model: is the service healthy, does the traffic still look like the data the model was built on, and is the model still ranking long stays well once the outcomes are known. It has two parts that feed the same Prometheus and Grafana:

```
api :8000 ── GET /metrics every 5 s ──▶ prometheus :9090 ──▶ grafana :3000
   │                                     (alert rules)        (dashboard, firing alerts)
   │                                          ▲
   └─ logs/predictions.jsonl                  │ scrape
            │                                 │
            ▼                                 │
   src/monitoring/job.py ──── push ────▶ pushgateway :9091
   (Evidently drift, backfilled labels)
```

## Run it

Start the serving stack first ([DEPLOYMENT.md](DEPLOYMENT.md)), rebuilding the API image so it includes `/metrics`. Then install the monitoring requirements and run the demo:

```bash
docker compose up -d --build mlflow api
pip install -r requirements-monitoring.txt
bash scripts/monitoring_demo.sh            # clean, changed, dirty and migration replays
```

| Service | URL | Notes |
| --- | --- | --- |
| Grafana | <http://127.0.0.1:3000> | Opens on "Shelter Stay Risk: Model Monitoring". Anonymous view; `admin`/`admin` to edit |
| Prometheus alerts | <http://127.0.0.1:9090/alerts> | Pending and firing alerts |
| Pushgateway | <http://127.0.0.1:9091> | Latest monitoring-job result per dataset |
| API metrics | <http://127.0.0.1:8000/metrics> | Raw Prometheus text |

`docker compose down` stops everything. `docker compose down -v` also deletes the registry, Prometheus history and Grafana settings.

## Live metrics from the API

`src/api/metrics.py` records these on every request. Monitoring code never blocks scoring: if it fails, the error is logged and the score is still returned.

| Metric | What it shows |
| --- | --- |
| `shelter_http_requests_total`, `shelter_http_request_seconds` | Traffic and latency by endpoint and status |
| `shelter_model_info{version,semver}` | Which registry version is serving |
| `shelter_records_scored_total` | Records scored, by endpoint |
| `shelter_records_rejected_total{field,reason}`, `shelter_records_rejected_any_total` | Records refused with 422, by field |
| `shelter_feature_unseen_total{feature}` | Category values the trained encoder never saw. They are scored, but the model ignores them |
| `shelter_feature_missing_total{feature}` | Optional fields that arrived empty |
| `shelter_age_days`, `shelter_intake_category_total` | Input distributions |
| `shelter_risk_score` | Output score distribution |

The training vocabulary for the unseen-category check is read from the fitted `OneHotEncoder` inside the registered model, so it always matches the model being served.

## Batch monitoring job

`src/monitoring/job.py` reads one slice of `logs/predictions.jsonl`, picked by the request-ID tag that `scripts/replay.py` sets (`--name clean_test` gives request IDs `clean_test-...`).

1. **Drift.** Evidently `DataDriftPreset` compares the slice with a reference slice on the eight model inputs (with `month` and `weekday` derived from `intake_time` as the model does) and on the risk score. With more than 1,000 rows Evidently uses Wasserstein distance for numeric columns and Jensen-Shannon distance for categorical ones, with drift at 0.1 or more. The HTML report goes to `reports/monitoring/<tag>/drift_report.html`.
2. **Backfilled performance.** Outcome labels arrive 30 or more days after intake. The job joins them to the logged scores on the episode key (`source`, `animal_id`, `intake_time`) and computes PR-AUC and recall at top 20% with `ranking_metrics` from `src/modeling/evaluation.py`, the same function as the offline evaluation.
3. **Push.** Results go to the Pushgateway labelled by dataset, so Grafana shows them next to the live metrics and alert rules can fire on them. `summary.json` keeps the same numbers.

```bash
python -m src.monitoring.job --tag changed_test --reference-tag clean_test \
    --labels data/processed/test_set_changed.parquet --pushgateway 127.0.0.1:9091
```

## Alerts

Defined in `monitoring/prometheus/alert_rules.yml` and validated in CI with `promtool`. Live rules look at the last 2 minutes and keep firing for 5 minutes after the condition clears.

| Alert | Fires when | Catches |
| --- | --- | --- |
| `ShelterApiDown` | Prometheus cannot scrape the API for 30 s | Crashed or stopped container |
| `ShelterApiSlow` | p95 latency of `/predict` above 0.5 s | Overload |
| `HighRejectionRate` | More than 1% of incoming records rejected | Out-of-range values, invalid categories, outcome fields sent as inputs |
| `UnseenCategorySpike` | More than 5% of records have an unseen `intake_type`, `intake_condition` or `sex` | Swapped or renamed fields, new upstream codes |
| `MissingFeatureSpike` | A field is empty in more than 50% of records | Dropped or renamed column |
| `RiskScoreShift` | Mean score more than 0.05 from the clean-test reference of 0.222 | Output drift |
| `FeatureDriftDetected` | Evidently flags 30% or more of inputs | Input drift |
| `ModelRecallDrop` | Backfilled recall at top 20% below 30% (reference 35.1%) | Lost ranking quality |
| `ModelPrAucDrop` | Backfilled PR-AUC below 0.40 (reference 0.469) | Lost ranking quality |

## Test-set experiments

`scripts/make_changed_test.py` writes modified copies of the test set. Every copy keeps the episode key and the label, so it is replayed and scored exactly like the clean set.

| Scenario | Change | Expected signal |
| --- | --- | --- |
| `clean_test` | None | Matches offline metrics; no drift, no alerts |
| `changed_test` (assignment step 8) | `age_days` replaced by uniform random ages from 0 to 20 years, and `intake_type` and `intake_condition` swapped | All records still scored. Drift on `age_days`, `intake_type`, `intake_condition` and the risk score; unseen-category alerts; lower PR-AUC and recall |
| `dirty_test` | 3% impossible ages (−30 or 40,000 days), 2% `sex` = "Neutered Male", `color` column removed | Bad rows rejected with 422 and counted by field; `HighRejectionRate` and `MissingFeatureSpike` fire |
| `migration` | Real ShelterBuddy intakes after May 2025 (`scripts/make_migration_set.py`) | Real-world drift from the system change, and performance on labels known so far |
| `migration_mapped` | The same intakes with ShelterBuddy values mapped onto the legacy vocabulary (`src/data/harmonize.py`, see [DATA.md](DATA.md)) | Fewer unseen categories and less drift than `migration`; shows how much of the loss the mapping recovers |

The `random_age` and `swap` scenarios apply one change each, to show which change costs more.

### Results

Fill in from `reports/deployment/<name>/metrics.json` and `reports/monitoring/<name>/summary.json` after running the demo against the real model.

| Dataset | Rows scored / rejected | PR-AUC | Recall at top 20% | Inputs drifted | Alerts fired |
| --- | --- | ---: | ---: | --- | --- |
| clean_test | 6,575 / 0 | 0.4692 | 35.12% | 0 of 9 | none |
| changed_test | | | | | |
| dirty_test | | | | | |
| migration | | | | | |
| migration_mapped | | | | | |

## Tests and CI

`tests/test_monitoring.py` checks the metrics endpoint, unseen-category, missing-value and rejection counting, the changed and dirty generators, and that the job flags drift and a performance drop on a changed slice. The CI Docker job also checks that `/metrics` reports the smoke-test predictions and that the Prometheus config and alert rules load.

The Grafana dashboard is generated by `monitoring/grafana/make_dashboard.py`. Edit that script rather than the JSON, then regenerate.
