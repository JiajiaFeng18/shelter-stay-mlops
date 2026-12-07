"""Prefect flow for the training pipeline: ingest -> clean -> label -> harmonize -> (train).

Each step is a Prefect task, so every run records its state, duration and logs, and a failed
download is retried automatically. A task only starts after the previous one succeeds.

    ingest     download the four Austin Animal Center datasets (src/data/ingest.py)
    clean      map both systems onto one schema, validate with Pandera (src/data/clean.py)
    label      match intakes to outcomes, build 30-day labels, validate (src/data/label.py)
    harmonize  map post-migration values onto the training vocabulary (src/data/harmonize.py)
    train      FLAML search, evaluation and MLflow registration (src/modeling/train.py), with --train

Usage (from the repo root):
    python -m flows.data_flow                          # data steps only (download + clean + label + harmonize)
    python -m flows.data_flow --skip-download          # reuse data/raw (fast, for development)
    python -m flows.data_flow --as-of 2025-12-31       # labels as known on that date
    python -m flows.data_flow --train --semver 1.1.0 --champion   # data steps, then train and register
    python -m flows.data_flow --serve                  # data steps every day at 06:00 (keeps running)

Training needs the full environment (pip install -r requirements.txt). For the compose registry,
set MLFLOW_TRACKING_URI=http://127.0.0.1:5001 first (see DEPLOYMENT.md).

To see runs in the Prefect UI, start the server in another terminal first:
    prefect server start        # then open http://127.0.0.1:4200
"""
import argparse
from pathlib import Path

from prefect import flow, get_run_logger, task

from src.data import clean, harmonize, ingest, label


@task(name="ingest", retries=2, retry_delay_seconds=60)
def ingest_task() -> dict:
    """Download the four Austin Animal Center datasets from the Socrata API."""
    manifest = ingest.run()
    get_run_logger().info("Downloaded: %s", {k: v["rows"] for k, v in manifest.items()})
    return manifest


@task(name="clean")
def clean_task() -> dict:
    """Map both systems onto one schema (dogs only) and validate with Pandera."""
    counts = clean.run(show_profile=False)
    get_run_logger().info("Clean rows: %s", counts)
    return counts


@task(name="label")
def label_task(as_of: str | None) -> dict:
    """Match intakes to outcomes, build 30-day labels and validate with Pandera."""
    counts = label.run(as_of=as_of, show_report=False)
    get_run_logger().info("Label status counts: %s", counts)
    return counts


@task(name="harmonize")
def harmonize_task() -> dict:
    """Map post-migration values onto the training vocabulary; write the mapped migration set."""
    coverage = harmonize.run()
    get_run_logger().info("Recognised share after mapping: %s", coverage.get("new_system_mapped"))
    return coverage


@task(name="train")
def train_task(budget: int, semver: str, champion: bool) -> None:
    """Run the FLAML search, evaluate against the rule baseline and register the model in MLflow."""
    from src.modeling import train   # imported here so the data steps need no ML libraries
    train.run(Path("data/interim"), Path("reports/modeling"), budget, semver, champion)


@flow(name="shelter-stay-pipeline", log_prints=True)
def data_pipeline(skip_download: bool = False, as_of: str | None = None, run_training: bool = False,
                  budget: int = 120, semver: str = "1.0.0", champion: bool = False) -> dict:
    """ingest -> clean -> label -> harmonize, then train when run_training is set."""
    if not skip_download:
        ingest_task()
    clean_task()
    counts = label_task(as_of)
    harmonize_task()
    if run_training:
        train_task(budget, semver, champion)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-download", action="store_true", help="reuse files already in data/raw")
    parser.add_argument("--as-of", help="evaluate labels as known on this date (YYYY-MM-DD)")
    parser.add_argument("--train", action="store_true", help="train and register a model after the data steps")
    parser.add_argument("--budget", type=int, default=120, help="FLAML search budget in seconds")
    parser.add_argument("--semver", default="1.0.0", help="semantic version tag for the registered model")
    parser.add_argument("--champion", action="store_true", help="point the @champion alias at the new version")
    parser.add_argument("--serve", action="store_true", help="run the data steps on a daily schedule (06:00)")
    args = parser.parse_args()

    if args.serve:
        data_pipeline.serve(name="daily-data-refresh", cron="0 6 * * *")
    else:
        data_pipeline(skip_download=args.skip_download, as_of=args.as_of, run_training=args.train,
                      budget=args.budget, semver=args.semver, champion=args.champion)


if __name__ == "__main__":
    main()
