#!/usr/bin/env bash
# Monitoring demo for the presentation video (assignment steps 7 to 9).
#
# Prerequisites (DEPLOYMENT.md): data/interim/*.parquet exist, the real model is registered as
# @champion in the compose registry, and the API is running from an image that has /metrics:
#     docker compose up -d --build mlflow api
#
# Then from the repository root:
#     bash scripts/monitoring_demo.sh            # all steps
#     bash scripts/monitoring_demo.sh changed    # one step: clean | changed | dirty | migration
#
# Open Grafana at http://127.0.0.1:3000 (dashboard "Shelter Stay Risk: Model Monitoring") and
# Prometheus alerts at http://127.0.0.1:9090/alerts while it runs. PAUSE (seconds, default 150)
# separates the steps so each one shows up on its own in the 2-minute alert windows.
set -euo pipefail

PYTHON=${PYTHON:-python}
API=${API:-http://127.0.0.1:8000}
PUSHGATEWAY=${PUSHGATEWAY:-127.0.0.1:9091}
PAUSE=${PAUSE:-150}
STEP=${1:-all}

say() { printf '\n==== %s\n' "$*"; }
monitor() {  # tag labels-file
  $PYTHON -m src.monitoring.job --tag "$1" --reference-tag clean_test --labels "$2" --pushgateway "$PUSHGATEWAY"
}
pause() { [ "$STEP" = all ] && { say "Waiting ${PAUSE}s so the next step has its own alert window"; sleep "$PAUSE"; } || true; }

say "Starting Prometheus, Pushgateway and Grafana"
docker compose up -d prometheus pushgateway grafana
curl -fsS "$API/ready" >/dev/null || { echo "API not ready at $API (see DEPLOYMENT.md)"; exit 1; }

if [ "$STEP" = all ] || [ "$STEP" = clean ]; then
  say "Step 7: clean test set through the deployed model"
  [ -f data/processed/test_set.parquet ] || $PYTHON -m scripts.make_test_set
  $PYTHON -m scripts.replay --input data/processed/test_set.parquet --name clean_test --url "$API" --daily
  monitor clean_test data/processed/test_set.parquet
  pause
fi

if [ "$STEP" = all ] || [ "$STEP" = changed ]; then
  say "Step 8: change features (random age_days, swap intake_type and intake_condition)"
  $PYTHON -m scripts.make_changed_test --scenario changed
  say "Step 9: changed test set through the deployed model"
  $PYTHON -m scripts.replay --input data/processed/test_set_changed.parquet --name changed_test --url "$API" --daily
  monitor changed_test data/processed/test_set_changed.parquet
  pause
fi

if [ "$STEP" = all ] || [ "$STEP" = dirty ]; then
  say "Bad-data injection: impossible ages, invalid sex values, missing color column"
  $PYTHON -m scripts.make_changed_test --scenario dirty
  $PYTHON -m scripts.replay --input data/processed/test_set_dirty.parquet --name dirty_test --url "$API"
  pause
fi

if [ "$STEP" = all ] || [ "$STEP" = migration ]; then
  say "Post-migration (ShelterBuddy) intakes: real-world drift and backfilled performance"
  $PYTHON -m scripts.make_migration_set
  $PYTHON -m scripts.replay --input data/processed/migration_set.parquet --name migration --url "$API"
  monitor migration data/processed/migration_labels.parquet
  say "Same intakes after mapping ShelterBuddy values onto the legacy vocabulary (src/data/harmonize.py)"
  $PYTHON -m src.data.harmonize
  $PYTHON -m scripts.replay --input data/processed/migration_set_mapped.parquet --name migration_mapped --url "$API"
  monitor migration_mapped data/processed/migration_labels.parquet
fi

say "Done. Reports: reports/deployment/<name>/metrics.json and reports/monitoring/<name>/"
