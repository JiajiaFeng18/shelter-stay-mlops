# Deployment Guide

The registered model is served by a FastAPI container that always loads `models:/shelter-stay-risk@champion` from the MLflow registry. Training publishes a new version and moves the alias; the API picks it up on restart or through `POST /model/reload`, without code or image changes.

```
python -m src.modeling.train --champion
        │  logs the run, registers a version, moves @champion
        ▼
┌────────────────────────────┐  models:/shelter-stay-risk@champion  ┌────────────────────────────┐
│ mlflow (host port 5001)    │ ───────────────────────────────────▶ │ api (host port 8000)       │
│ tracking server + registry │                                      │ FastAPI + pydantic         │
│ SQLite, proxied artifacts  │                                      │ writes logs/predictions    │
└────────────────────────────┘                                      └────────────────────────────┘
```

## Run the stack

Requires Docker and the Python environment from [MODELING.md](MODELING.md) (`requirements-model.txt`). Commands are for macOS/Linux, run from the repository root.

```bash
mkdir -p logs   # on Linux, also chmod 777 logs so the container user can write to it
docker compose up -d --build mlflow
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -m src.modeling.train --budget 120 --semver 1.0.0 --champion
docker compose up -d --build api
python scripts/smoke_test.py --url http://127.0.0.1:8000
```

- API docs (Swagger): <http://127.0.0.1:8000/docs>
- MLflow UI: <http://127.0.0.1:5001>
- The registry persists in the `mlflow-data` Docker volume. `docker compose down -v` deletes it.

To serve an already exported model directory (for example the extracted `shelter-stay-risk-1.0.0.zip`) instead of retraining:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5001 python -m scripts.publish_model --model-dir path/to/model --semver 1.0.0
```

Without a registry, `MODEL_URI=stub uvicorn src.api.main:app` starts the API with a fixed score of 0.3, which is enough for front-end or monitoring work.

## API contract

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness. Always 200 while the process is up |
| GET | `/ready` | Readiness. 503 until a model is loaded; used by the Docker healthcheck |
| GET | `/model` | Registry name, version, `semver` tag and run ID being served |
| POST | `/model/reload` | Reload `MODEL_URI` after the alias moves. Needs `X-Admin-Token` when `ADMIN_TOKEN` is set. If loading fails, the current model keeps serving |
| POST | `/predict` | Score one intake |
| POST | `/predict/batch` | Score up to 10,000 intakes, returned in input order |
| POST | `/watchlist` | Rank one day's intakes and flag the top 20% |

### Request fields

| Field | Type | Required | Rule |
| --- | --- | --- | --- |
| `source` | `legacy` or `new` | no, default `new` | Part of the episode key |
| `animal_id` | string | yes | 1 to 64 characters |
| `intake_time` | ISO timestamp | yes | Austin local time. Offsets such as `+00:00` are converted. Must be between 2013-10-01 and tomorrow |
| `age_days` | number | no | 0 to 10,950 (30 years). NaN and infinity are rejected |
| `intake_type`, `intake_condition`, `breed`, `color` | string | no | Free text. Unseen values are scored; the encoder ignores them |
| `sex` | string | no | `Male`, `Female` or `Unknown` |
| `neutered` | boolean | no | |

Any other field returns 422. This blocks outcome fields such as `label`, `stay_days` or `outcome_type` from reaching the model, and catches renamed columns. The limits come from the Pandera contract in `src/data/schemas.py`, so the API rejects the same values the data pipeline does. Missing optional fields are imputed by the model's own preprocessing.

### Example

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "source": "new", "animal_id": "7022", "intake_time": "2025-06-02T10:30:00",
  "age_days": 2555, "intake_type": "Stray", "intake_condition": "Injured",
  "sex": "Male", "neutered": true, "breed": "Labrador Retriever", "color": "Black"}'
```

```json
{"source": "new", "animal_id": "7022", "intake_time": "2025-06-02T10:30:00",
 "risk_score": 0.48012611928943466, "model_version": "1", "request_id": "37d0ab59bb754e12ad63b84905480805"}
```

A rejected record lists every problem at once:

```json
{"detail": [{"loc": ["body", "age_days"], "msg": "Input should be greater than or equal to 0", "type": "greater_than_equal"},
            {"loc": ["body", "label"], "msg": "Extra inputs are not permitted", "type": "extra_forbidden"}]}
```

`risk_score` is a ranking score from 0 to 1, not a calibrated probability. Every response carries an `X-Request-ID` header, and a client can send its own.

### Daily watch list

`POST /watchlist` takes `{"date": "2025-06-02", "intakes": [...]}`. Every intake must fall on that date and each episode key may appear once. The response ranks all intakes by score and sets `on_watch_list` for the top `ceil(0.2 * n)`. Ranking and tie-breaking call `top_indices` from `src/modeling/evaluation.py`, the same function used for the offline recall@20% metric.

## Prediction log for monitoring

Each scored record is appended to `logs/predictions.jsonl` (mounted from the host) with the time, endpoint, request ID, model version and semver, the episode key, all model inputs and the score. Monitoring can read it for drift reports and join it to later outcomes on (`source`, `animal_id`, `intake_time`) to backfill labels. Set `PREDICTION_LOG_PATH=""` to turn it off.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_URI` | `models:/shelter-stay-risk@champion` | Registry URI, or `stub` |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` in compose | Registry location |
| `MODEL_LOAD_RETRIES` | `10` (`20` in compose) | Startup attempts, 3 seconds apart, while the registry starts |
| `PREDICTION_LOG_PATH` | `/app/logs/predictions.jsonl` | Empty string disables logging |
| `ADMIN_TOKEN` | unset | Protects `/model/reload` |
| `API_PORT`, `MLFLOW_PORT` | `8000`, `5001` | Host ports in compose |

## Tests and CI

`python -m pytest -q` runs the data and modeling tests plus two API suites:

- `tests/test_api.py` checks the contract against the stub model: required fields, value limits, rejected outcome fields, NaN, timezone conversion, batch order, watch-list capacity, the prediction log and 503 behavior when no model loads.
- `tests/test_api_registry.py` registers a small model in a temporary SQLite registry and checks alias resolution, agreement with direct `mlflow.pyfunc` scoring, missing optional fields under MLflow schema enforcement, the watch-list ranking rule and reloading after the alias moves.

`.github/workflows/ci.yml` runs on pushes to `main` and `feature/**` and on pull requests:

1. **test**: install `requirements-model.txt` and `requirements-api.txt`, run pytest.
2. **docker**: build the API image, start the MLflow service, register a synthetic smoke-test model as `@champion`, start the API, run `scripts/smoke_test.py` and check that the prediction log was written. On pushes to `main`, the image is pushed to `ghcr.io/<owner>/shelter-stay-mlops-api` with `latest` and commit tags.

## Replaying the test set through the API

```bash
python -m scripts.make_test_set
python -m scripts.replay --input data/processed/test_set.parquet --name clean_test \
    --reference reports/modeling/<run_id>/test_scores.parquet --daily
```

`make_test_set` exports the held-out cohort with the same window and label cutoff as training. `replay` sends it to `/predict/batch`, computes PR-AUC and recall@20% with `src/modeling/evaluation.py`, compares each score with the offline `test_scores.parquet`, and with `--daily` calls `/watchlist` once per intake day. Rows the API rejects are counted by reason and left out. The same command works on a modified copy of the test set. Results go to `reports/deployment/<name>/metrics.json`.

### Results on the clean test set

Served model: `shelter-stay-risk` version 1, `semver=1.0.0`, retrained with `src.modeling.train --budget 120 --semver 1.0.0 --champion` against the compose registry. It selected the same LightGBM configuration and returned the same `sample_score` (0.161114) as the run in [MODELING.md](MODELING.md).

| Check | Result |
| --- | --- |
| Rows sent / scored / rejected | 6,575 / 6,575 / 0 |
| PR-AUC through the API | 0.4692 (offline: 0.4692) |
| Recall at top 20% through the API | 35.12%, 688 of 1,959 long stays in 1,315 slots (offline: same) |
| Largest per-episode difference from offline scores | 1.1e-16 |
| Daily `/watchlist`, 454 intake days | 743 of 1,959 long stays in 1,499 slots, recall 37.93% |
| Latency, single `/predict` (300 requests, local Docker) | p50 25 ms, p95 43 ms |
| Latency, `/predict/batch` with 2,000 rows | 0.21 s |

The daily lists use more slots than the overall list (1,499 vs 1,315) because each day rounds its 20% capacity up, so the two recall figures are not directly comparable. The full output is in [reports/deployment/clean_test/metrics.json](reports/deployment/clean_test/metrics.json).

