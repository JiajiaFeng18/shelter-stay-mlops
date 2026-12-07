"""Shelter stay risk API.

Endpoints
    GET  /health          liveness: the process is up
    GET  /ready           readiness: a model is loaded (503 otherwise)
    GET  /model           which registry version is being served
    GET  /metrics         Prometheus metrics for monitoring (see src/api/metrics.py)
    POST /model/reload    reload MODEL_URI, e.g. after the champion alias moved
    POST /predict         score one intake
    POST /predict/batch   score up to 10,000 intakes, returned in input order
    POST /watchlist       rank one day's intakes and flag the top 20%

Configuration (environment variables)
    MODEL_URI             default models:/shelter-stay-risk@champion; "stub" returns a fixed 0.3
    MLFLOW_TRACKING_URI   registry location, e.g. http://mlflow:5000 inside docker compose
    MODEL_LOAD_RETRIES    attempts at startup while the registry comes up (default 10)
    PREDICTION_LOG_PATH   JSON-lines prediction log for monitoring (default logs/predictions.jsonl;
                          set to an empty string to turn it off)
    ADMIN_TOKEN           if set, /model/reload requires the header X-Admin-Token

Run locally:  uvicorn src.api.main:app --reload
"""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
import time
import uuid

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import numpy as np
import pandas as pd

from src.api import metrics
from src.api.model_loader import LoadedModel, load_model
from src.api.schemas import (BatchRequest, BatchResponse, IntakeRecord, ModelInfo, Prediction,
                             PredictResponse, WatchListEntry, WatchListRequest, WatchListResponse)
from src.modeling.evaluation import top_indices
from src.modeling.features import INPUTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("shelter_api")

DEFAULT_MODEL_URI = "models:/shelter-stay-risk@champion"
KEY = ["source", "animal_id", "intake_time"]


class PredictionLog:
    """Append-only JSON lines: episode key, model inputs, score and model version per prediction.

    Monitoring reads this file for drift reports, and joins it to later outcomes on the episode key
    to backfill labels.
    """

    def __init__(self, path: str):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, endpoint: str, request_id: str, model: dict, records: list[IntakeRecord], scores):
        if not self.path:
            return
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        lines = [json.dumps(dict(logged_at=now, endpoint=endpoint, request_id=request_id,
                                 model_version=model["version"], model_semver=model["semver"],
                                 **rec.model_dump(mode="json"), risk_score=float(score)))
                 for rec, score in zip(records, scores)]
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as file:
                file.write("\n".join(lines) + "\n")
        except OSError as err:
            # A full disk or bad mount should not stop scoring, but it must be visible in the logs.
            log.error("Could not write prediction log %s: %s", self.path, err)


def model_frame(records: list[IntakeRecord]) -> pd.DataFrame:
    """Build the model input exactly as the training pipeline saw it (see MODELING.md)."""
    frame = pd.DataFrame([r.model_dump(include=set(INPUTS)) for r in records]).reindex(columns=INPUTS)
    frame["intake_time"] = [r.intake_time.strftime("%Y-%m-%dT%H:%M:%S") for r in records]
    frame["age_days"] = pd.to_numeric(frame["age_days"], errors="coerce").astype(float)
    # The MLflow signature marks every field except intake_time as optional. A column that is null for
    # every row is dropped so schema enforcement treats it as missing; the pipeline fills it back in.
    return frame.dropna(axis=1, how="all")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.prediction_log = PredictionLog(os.getenv("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))
    app.state.model = None
    app.state.load_error = None
    try:
        app.state.model = load_model(os.getenv("MODEL_URI", DEFAULT_MODEL_URI),
                                     os.getenv("MLFLOW_TRACKING_URI"),
                                     retries=int(os.getenv("MODEL_LOAD_RETRIES", "10")))
    except Exception as err:
        # Stay up so /health and /ready can report the problem instead of crash-looping.
        app.state.load_error = f"{type(err).__name__}: {err}"
        log.error("Model failed to load: %s", app.state.load_error)
    metrics.set_model(app.state.model.info if app.state.model else None)
    yield


app = FastAPI(title="Shelter Stay Risk API", version="1.0.0", lifespan=lifespan,
              description="Ranks dogs at intake by their risk of staying more than 30 days at the "
                          "Austin Animal Center.")


@app.middleware("http")
async def request_id(request: Request, call_next):
    request.state.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    route = request.scope.get("route")
    endpoint = getattr(route, "path", "unmatched")
    if endpoint != "/metrics":
        metrics.HTTP_REQUESTS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
        metrics.HTTP_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - started)
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    # Echoing the rejected input back can fail (NaN is not valid JSON) and bloats batch responses,
    # so only say where and why.
    errors = [dict(loc=list(e["loc"]), msg=e["msg"], type=e["type"]) for e in exc.errors()]
    metrics.observe_rejection(errors)
    return JSONResponse(status_code=422, content={"detail": errors})


def serving_model(request: Request) -> LoadedModel:
    model = request.app.state.model
    if model is None:
        raise HTTPException(503, f"No model loaded: {request.app.state.load_error}")
    return model


def score(request: Request, endpoint: str, records: list[IntakeRecord]) -> tuple[LoadedModel, np.ndarray]:
    model = serving_model(request)
    try:
        scores = np.asarray(model.predict(model_frame(records)), dtype=float)
    except Exception as err:
        log.exception("Scoring failed")
        raise HTTPException(500, f"Scoring failed: {type(err).__name__}") from err
    if scores.shape != (len(records),) or not np.isfinite(scores).all():
        raise HTTPException(500, "Model returned an unexpected number of scores or a non-finite score")
    request.app.state.prediction_log.write(endpoint, request.state.request_id, model.info, records, scores)
    try:
        metrics.observe_records(endpoint, records, scores, model.vocabulary)
    except Exception:  # monitoring must never stop scoring
        log.exception("Could not record monitoring metrics")
    return model, scores


def as_prediction(record: IntakeRecord, value: float) -> dict:
    return dict(source=record.source, animal_id=record.animal_id, intake_time=record.intake_time,
                risk_score=float(value))


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": request.app.state.model is not None}


@app.get("/ready")
def ready(request: Request, response: Response):
    if request.app.state.model is None:
        response.status_code = 503
        return {"status": "not ready", "error": request.app.state.load_error}
    return {"status": "ready", "model_version": request.app.state.model.info["version"]}


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    body, content_type = metrics.metrics_response()
    return Response(body, media_type=content_type)


@app.get("/model", response_model=ModelInfo)
def model_info(request: Request):
    return serving_model(request).info


@app.post("/model/reload", response_model=ModelInfo)
def reload_model(request: Request, x_admin_token: str | None = Header(default=None)):
    token = os.getenv("ADMIN_TOKEN")
    if token and x_admin_token != token:
        raise HTTPException(403, "Invalid admin token")
    try:
        new = load_model(os.getenv("MODEL_URI", DEFAULT_MODEL_URI), os.getenv("MLFLOW_TRACKING_URI"))
    except Exception as err:
        # Keep serving the current model if the new one cannot be loaded.
        raise HTTPException(503, f"Reload failed, still serving the previous model: {err}") from err
    request.app.state.model, request.app.state.load_error = new, None
    metrics.set_model(new.info)
    return new.info


@app.post("/predict", response_model=PredictResponse)
def predict(record: IntakeRecord, request: Request):
    model, scores = score(request, "predict", [record])
    return dict(**as_prediction(record, scores[0]), model_version=model.info["version"],
                request_id=request.state.request_id)


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest, request: Request):
    model, scores = score(request, "predict_batch", body.intakes)
    return dict(model_version=model.info["version"], request_id=request.state.request_id,
                predictions=[Prediction(**as_prediction(r, s)) for r, s in zip(body.intakes, scores)])


@app.post("/watchlist", response_model=WatchListResponse)
def watchlist(body: WatchListRequest, request: Request):
    model, scores = score(request, "watchlist", body.intakes)
    keys = pd.DataFrame([dict(source=r.source, animal_id=r.animal_id, intake_time=r.intake_time)
                         for r in body.intakes])
    keys["intake_time"] = pd.to_datetime(keys["intake_time"])
    # Same capacity and tie-break as the offline recall@20% metric.
    selected = top_indices(keys, scores)
    order = np.lexsort((pd.util.hash_pandas_object(keys, index=False).to_numpy(), -scores))
    flagged = set(selected.tolist())
    ranked = [WatchListEntry(**as_prediction(body.intakes[i], scores[i]), rank=rank, on_watch_list=i in flagged)
              for rank, i in enumerate(order, start=1)]
    return dict(date=body.date, model_version=model.info["version"], request_id=request.state.request_id,
                n_intakes=len(body.intakes), capacity=len(selected), ranked=ranked)
