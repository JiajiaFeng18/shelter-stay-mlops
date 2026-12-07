# shelter-stay-mlops
Group 7 · ADSP 32021 MLOps final project: predicting long shelter stays (>30 days) for dogs at the Austin Animal Center, with an automated training pipeline, MLflow registry, FastAPI/Docker deployment, and drift monitoring.

For data sources, cleaning, labelling, the data contract and the ShelterBuddy mapping, see [the data guide](DATA.md).

For the modeling workflow, temporal evaluation protocol and model serving contract, see [the modeling guide](MODELING.md).

To run the serving stack (MLflow registry + FastAPI container), call the API and replay the test set, see [the deployment guide](DEPLOYMENT.md).

For metrics, drift reports, alerts, the Grafana dashboard and the changed-test-set experiment, see [the monitoring guide](MONITORING.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.12
pip install -r requirements.txt
python -m flows.data_flow --train --semver 1.0.0 --champion   # data pipeline, then train and register
python -m pytest -q
```

Then follow [DEPLOYMENT.md](DEPLOYMENT.md) to serve the model and [MONITORING.md](MONITORING.md) to monitor it.
