"""Batch monitoring job: data drift (Evidently) and backfilled performance for one slice of traffic.

The API writes every scored record to logs/predictions.jsonl. This job reads one slice of that log
(the records of one replay, picked by its request-ID tag), then:

1. Drift. Compares the slice's inputs and risk scores with a reference slice using Evidently's
   DataDriftPreset, and saves the HTML report.
2. Backfilled performance. Joins the slice to outcome labels on the episode key (source, animal_id,
   intake_time), the way labels arrive weeks after scoring in production, and computes PR-AUC and
   recall at top 20% with the same function as the offline evaluation.
3. Pushes both results to the Prometheus Pushgateway, so Grafana shows them next to the live API
   metrics and Prometheus alert rules can fire on them.

    python -m src.monitoring.job --tag clean_test   --reference-tag clean_test \
        --labels data/processed/test_set.parquet --pushgateway 127.0.0.1:9091
    python -m src.monitoring.job --tag changed_test --reference-tag clean_test \
        --labels data/processed/test_set_changed.parquet --pushgateway 127.0.0.1:9091

The reference can also be a file (--reference data/processed/test_set.parquet); then the risk score
is not compared because the file has none. Outputs go to reports/monitoring/<tag>/.
"""
import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from src.modeling.evaluation import ranking_metrics
from src.modeling.features import CATEGORIES

log = logging.getLogger("shelter_monitoring")

KEY = ["source", "animal_id", "intake_time"]
NUMERIC = ["age_days", "month", "weekday"]
CATEGORICAL = list(CATEGORIES)
SCORE = "risk_score"
MISSING = "__missing__"
# Alert thresholds, also used in monitoring/prometheus/alert_rules.yml.
DRIFT_SHARE_ALERT = 0.3


def read_log(path: Path, tag: str | None = None, endpoints=("predict_batch", "predict")) -> pd.DataFrame:
    """Records from the prediction log, optionally only those whose request ID starts with tag."""
    rows = pd.read_json(path, lines=True, dtype={"animal_id": str, "request_id": str})
    if tag:
        rows = rows[rows["request_id"].str.startswith(f"{tag}-")]
    if endpoints:
        rows = rows[rows["endpoint"].isin(endpoints)]
    if rows.empty:
        raise ValueError(f"No records in {path} for tag {tag!r}")
    rows["intake_time"] = pd.to_datetime(rows["intake_time"])
    # A record scored twice (retries, repeated replays) counts once: keep the latest score.
    return rows.sort_values("logged_at").drop_duplicates(KEY, keep="last").reset_index(drop=True)


def read_file(path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    rows["intake_time"] = pd.to_datetime(rows["intake_time"])
    rows["animal_id"] = rows["animal_id"].astype(str)
    return rows


def drift_frame(rows: pd.DataFrame, with_score: bool) -> pd.DataFrame:
    """Model inputs as the model sees them: month and weekday from intake_time, normalised categories."""
    out = pd.DataFrame(index=rows.index)
    out["age_days"] = pd.to_numeric(rows.get("age_days"), errors="coerce").astype(float)
    out["month"] = rows["intake_time"].dt.month.astype(float)
    out["weekday"] = rows["intake_time"].dt.dayofweek.astype(float)
    for col in CATEGORICAL:
        values = rows[col] if col in rows else pd.Series(pd.NA, index=rows.index)
        values = values.astype("string").str.strip().str.lower().replace("", pd.NA)
        out[col] = values.fillna(MISSING).astype(str)
    if with_score:
        out[SCORE] = rows[SCORE].astype(float)
    return out


def drift(reference: pd.DataFrame, current: pd.DataFrame, html: Path | None = None) -> dict:
    """Evidently DataDriftPreset. Above 1,000 rows Evidently uses Wasserstein distance for numeric
    and Jensen-Shannon distance for categorical columns (drift when the distance is 0.1 or more),
    which is less trigger-happy on large samples than p-value tests."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    numeric = [c for c in NUMERIC + [SCORE] if c in current and c in reference]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=CATEGORICAL)
    ref = Dataset.from_pandas(reference[numeric + CATEGORICAL], data_definition=definition)
    cur = Dataset.from_pandas(current[numeric + CATEGORICAL], data_definition=definition)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        snapshot = Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref)
    if html:
        html.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html))

    columns = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric.get("config", {})
        if not config.get("type", "").endswith("ValueDrift"):
            continue
        value, method, threshold = float(metric["value"]), config["method"], float(config["threshold"])
        drifted = value < threshold if "p_value" in method else value >= threshold
        columns[config["column"]] = dict(method=method, score=value, threshold=threshold, drifted=bool(drifted))
    features = {k: v for k, v in columns.items() if k != SCORE}
    n_drifted = sum(v["drifted"] for v in features.values())
    return dict(columns=columns, drifted_features=n_drifted, n_features=len(features),
                drift_share=n_drifted / len(features) if features else 0.0,
                score_drifted=columns.get(SCORE, {}).get("drifted"))


def unseen_share(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Share of current records whose category value never appears in the reference."""
    out = {}
    for col in CATEGORICAL:
        known = set(reference[col].unique())
        present = current[col] != MISSING
        out[col] = float((~current.loc[present, col].isin(known)).mean()) if present.any() else 0.0
    return out


def performance(current: pd.DataFrame, labels: pd.DataFrame) -> dict | None:
    """Join scored records to outcomes that became known later, and score the ranking."""
    known = labels.dropna(subset=["label"])[KEY + ["label"]]
    joined = current.merge(known, on=KEY, how="inner")
    if joined.empty or joined["label"].nunique() < 2:
        return None
    joined["label"] = joined["label"].astype(int)
    result = ranking_metrics(joined, joined[SCORE].to_numpy(dtype=float))
    result["matched_share"] = len(joined) / len(current)
    return result


def push(gateway: str, tag: str, summary: dict):
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()

    def gauge(name, doc, value, **labels):
        if value is None:
            return
        g = Gauge(name, doc, list(labels), registry=registry)
        (g.labels(**labels) if labels else g).set(float(value))

    d = summary["drift"]
    gauge("shelter_monitor_drift_share", "Share of model inputs flagged as drifted", d["drift_share"])
    gauge("shelter_monitor_drifted_features", "Number of model inputs flagged as drifted", d["drifted_features"])
    gauge("shelter_monitor_score_drifted", "1 if the risk score distribution drifted",
          None if d["score_drifted"] is None else int(d["score_drifted"]))
    col_score = Gauge("shelter_monitor_column_drift_score", "Evidently drift score per column",
                      ["column", "method"], registry=registry)
    col_flag = Gauge("shelter_monitor_column_drifted", "1 if Evidently flags the column", ["column"],
                     registry=registry)
    for column, info in d["columns"].items():
        col_score.labels(column=column, method=info["method"]).set(info["score"])
        col_flag.labels(column=column).set(int(info["drifted"]))
    unseen = Gauge("shelter_monitor_unseen_share", "Share of records with a category absent from the reference",
                   ["column"], registry=registry)
    for column, share in summary["unseen_share"].items():
        unseen.labels(column=column).set(share)
    gauge("shelter_monitor_records", "Records in the monitored slice", summary["records"])
    gauge("shelter_monitor_mean_score", "Mean risk score in the slice", summary["mean_score"])
    perf = summary.get("performance")
    if perf:
        gauge("shelter_monitor_pr_auc", "PR-AUC (average precision) on backfilled labels", perf["pr_auc_ap"])
        gauge("shelter_monitor_recall_at_20", "Recall at top 20% on backfilled labels", perf["recall_at_20"])
        gauge("shelter_monitor_labelled_records", "Records with a backfilled label", perf["episodes"])
    gauge("shelter_monitor_last_run_timestamp_seconds", "When the job last ran",
          datetime.now(timezone.utc).timestamp())
    push_to_gateway(gateway, job="shelter_monitoring", grouping_key={"dataset": tag}, registry=registry)


def run(log_path: Path, tag: str, reference_tag: str | None = None, reference_file: Path | None = None,
        labels_file: Path | None = None, out_dir: Path = Path("reports/monitoring"),
        gateway: str | None = None) -> dict:
    current_rows = read_log(log_path, tag)
    if reference_tag:
        reference_rows = read_log(log_path, reference_tag)
    elif reference_file:
        reference_rows = read_file(reference_file)
    else:
        raise ValueError("Give --reference-tag or --reference")
    with_score = SCORE in reference_rows
    reference, current = drift_frame(reference_rows, with_score), drift_frame(current_rows, with_score)

    out = out_dir / tag
    summary = dict(tag=tag, reference=reference_tag or str(reference_file),
                   run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   model_versions=sorted(current_rows["model_version"].astype(str).unique().tolist()),
                   records=len(current_rows), reference_records=len(reference_rows),
                   mean_score=float(current_rows[SCORE].mean()),
                   reference_mean_score=float(reference_rows[SCORE].mean()) if with_score else None,
                   missing_share={c: float((current[c] == MISSING).mean()) for c in CATEGORICAL} |
                                 {"age_days": float(current["age_days"].isna().mean())},
                   unseen_share=unseen_share(reference, current),
                   drift=drift(reference, current, out / "drift_report.html"))
    summary["performance"] = performance(current_rows, read_file(labels_file)) if labels_file else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if gateway:
        push(gateway, tag, summary)
    return summary


def describe(summary: dict) -> str:
    d = summary["drift"]
    lines = [f"[{summary['tag']}] {summary['records']:,} records vs reference {summary['reference']}",
             f"  drifted inputs: {d['drifted_features']} of {d['n_features']} (share {d['drift_share']:.2f})"
             + ("  ALERT" if d["drift_share"] >= DRIFT_SHARE_ALERT else "")]
    for column, info in d["columns"].items():
        flag = "DRIFT" if info["drifted"] else "ok"
        lines.append(f"    {column:<17}{info['method']:<38}{info['score']:.3f}  {flag}")
    lines.append(f"  mean risk score: {summary['mean_score']:.3f}"
                 + (f" (reference {summary['reference_mean_score']:.3f})" if summary["reference_mean_score"] else ""))
    unseen = {k: v for k, v in summary["unseen_share"].items() if v > 0.001}
    if unseen:
        lines.append("  unseen categories: " + ", ".join(f"{k} {v:.1%}" for k, v in unseen.items()))
    perf = summary.get("performance")
    if perf:
        lines.append(f"  backfilled labels: {perf['episodes']:,} matched, PR-AUC {perf['pr_auc_ap']:.4f}, "
                     f"recall@20% {perf['recall_at_20']:.2%} ({perf['caught']} of {perf['positives']})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=Path("logs/predictions.jsonl"))
    parser.add_argument("--tag", required=True, help="replay name, e.g. changed_test")
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--reference-tag", help="replay name to use as the reference, e.g. clean_test")
    ref.add_argument("--reference", type=Path, help="parquet/csv file to use as the reference")
    parser.add_argument("--labels", type=Path, help="file with the episode key and label (backfill)")
    parser.add_argument("--pushgateway", help="host:port of the Pushgateway, e.g. 127.0.0.1:9091")
    parser.add_argument("--out", type=Path, default=Path("reports/monitoring"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = run(args.log, args.tag, args.reference_tag, args.reference, args.labels, args.out, args.pushgateway)
    print(describe(summary))
    print(f"Report: {args.out / args.tag / 'drift_report.html'}")


if __name__ == "__main__":
    main()
