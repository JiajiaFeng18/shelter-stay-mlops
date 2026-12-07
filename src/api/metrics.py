"""Prometheus metrics for the scoring API (role D, monitoring).

Prometheus scrapes GET /metrics every few seconds. Three groups of metrics:

Service health
    shelter_http_requests_total{endpoint,status}      requests by route and HTTP status
    shelter_http_request_seconds{endpoint}            latency histogram
    shelter_model_info{version,semver}                1 for the model being served

What the model sees (input monitoring, per scored record)
    shelter_records_scored_total{endpoint}            records that received a score
    shelter_records_rejected_total{field,reason}      records refused with 422, by field and pydantic error type
    shelter_records_rejected_any_total                records refused with 422 (each record once)
    shelter_feature_missing_total{feature}            optional fields sent as null or left out
    shelter_feature_unseen_total{feature}             category values the training data never contained
    shelter_age_days                                  histogram of age_days
    shelter_intake_category_total{feature,value}      intake_type and intake_condition values (low cardinality only)

What the model returns (output monitoring)
    shelter_risk_score                                histogram of risk scores

Batch jobs (src/monitoring/job.py) push drift and backfilled performance to the Pushgateway, so the
same Prometheus and Grafana show both. See MONITORING.md.
"""
import logging

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from src.modeling.features import CATEGORIES

log = logging.getLogger(__name__)

# Unseen-category checks use the same normalisation as src/modeling/features.py.
VOCAB_FEATURES = CATEGORIES
# Only these have few enough values to be safe as a Prometheus label.
LABELLED_VALUES = ("intake_type", "intake_condition")
MAX_VALUE_LABEL = 40

HTTP_REQUESTS = Counter("shelter_http_requests_total", "HTTP requests by endpoint and status",
                        ["endpoint", "status"])
HTTP_LATENCY = Histogram("shelter_http_request_seconds", "Request latency in seconds", ["endpoint"],
                         buckets=(.005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10))
MODEL_INFO = Gauge("shelter_model_info", "Model currently served (value is always 1)", ["version", "semver"])

SCORED = Counter("shelter_records_scored_total", "Intake records scored", ["endpoint"])
REJECTED = Counter("shelter_records_rejected_total", "Intake records rejected by validation",
                   ["field", "reason"])
REJECTED_ANY = Counter("shelter_records_rejected_any", "Intake records rejected by validation, each once")
MISSING = Counter("shelter_feature_missing_total", "Optional model inputs that arrived empty", ["feature"])
UNSEEN = Counter("shelter_feature_unseen_total", "Category values not present in the training data",
                 ["feature"])
CATEGORY = Counter("shelter_intake_category_total", "Values of low-cardinality intake fields",
                   ["feature", "value"])
AGE = Histogram("shelter_age_days", "age_days of scored intakes",
                buckets=(30, 90, 180, 365, 730, 1095, 1825, 2555, 3650, 5475, 7300, 10950))
SCORE = Histogram("shelter_risk_score", "Risk scores returned by the model",
                  buckets=tuple(round(0.05 * i, 2) for i in range(1, 20)) + (1.0,))


# Create the labelled series at zero up front. Prometheus' increase() cannot see the first jump of a
# series that appears mid-replay, so alert ratios would otherwise miss the first burst of bad data.
for _endpoint in ("predict", "predict_batch", "watchlist"):
    SCORED.labels(endpoint=_endpoint)
for _feature in ("age_days", *VOCAB_FEATURES):
    MISSING.labels(feature=_feature)
for _feature in VOCAB_FEATURES:
    UNSEEN.labels(feature=_feature)


def metrics_response():
    return generate_latest(), CONTENT_TYPE_LATEST


def set_model(info: dict | None):
    MODEL_INFO.clear()
    if info:
        MODEL_INFO.labels(version=str(info.get("version")), semver=str(info.get("semver"))).set(1)


def _normalise(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    return text or None


def training_vocabulary(pyfunc_model) -> dict[str, set[str]]:
    """Category values the fitted OneHotEncoder saw in training, keyed by feature.

    Best effort: if the model is not the expected sklearn pipeline, return {} and the unseen-category
    metric is simply not recorded.
    """
    try:
        from sklearn.preprocessing import OneHotEncoder

        pipeline = pyfunc_model.unwrap_python_model().pipeline
        stack = [pipeline]
        while stack:
            node = stack.pop()
            if isinstance(node, OneHotEncoder) and hasattr(node, "categories_"):
                names = list(getattr(node, "feature_names_in_", VOCAB_FEATURES))
                return {name: {str(v) for v in cats} for name, cats in zip(names, node.categories_)}
            for attr in ("steps", "transformers_"):
                for item in getattr(node, attr, []) or []:
                    stack.append(item[1])
    except Exception as err:  # noqa: BLE001 - monitoring must never break scoring
        log.warning("Could not read the training vocabulary: %s", err)
    return {}


def observe_records(endpoint: str, records, scores, vocabulary: dict[str, set[str]]):
    """Record input and output metrics for records that were scored."""
    SCORED.labels(endpoint=endpoint).inc(len(records))
    for record, score in zip(records, scores):
        SCORE.observe(float(score))
        if record.age_days is None:
            MISSING.labels(feature="age_days").inc()
        else:
            AGE.observe(float(record.age_days))
        for feature in VOCAB_FEATURES:
            value = _normalise(getattr(record, feature))
            if value is None:
                MISSING.labels(feature=feature).inc()
                continue
            known = vocabulary.get(feature)
            if known and value not in known:
                UNSEEN.labels(feature=feature).inc()
            if feature in LABELLED_VALUES:
                label = value if known is None or value in known else "__unseen__"
                CATEGORY.labels(feature=feature, value=label[:MAX_VALUE_LABEL]).inc()


def observe_rejection(errors: list[dict]):
    """Count each rejected record once per offending field, from a pydantic 422 error list."""
    seen, rows = set(), set()
    for err in errors:
        loc = list(err.get("loc", []))
        # Batch: ["body", "intakes", 3, "age_days"]; single: ["body", "age_days"].
        if len(loc) >= 4 and loc[1] == "intakes" and isinstance(loc[2], int):
            row, field = loc[2], str(loc[3])
        elif len(loc) >= 2:
            row, field = None, str(loc[-1])
        else:
            row, field = None, "body"
        rows.add(row)
        if (row, field) in seen:
            continue
        seen.add((row, field))
        REJECTED.labels(field=field, reason=str(err.get("type", "invalid"))).inc()
    # A rejected batch-level problem (row None) counts as one record.
    REJECTED_ANY.inc(len(rows))
