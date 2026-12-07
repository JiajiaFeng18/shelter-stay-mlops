# shelter-stay-mlops
Group 7 · ADSP 32021 MLOps final project: predicting long shelter stays (>30 days) for dogs at the Austin Animal Center, with an automated training pipeline, MLflow registry, FastAPI/Docker deployment, and drift monitoring.

For the modeling workflow, temporal evaluation protocol and model serving contract, see [the modeling guide](MODELING.md).

To run the serving stack (MLflow registry + FastAPI container), call the API and replay the test set, see [the deployment guide](DEPLOYMENT.md).

For metrics, drift reports, alerts, the Grafana dashboard and the changed-test-set experiment, see [the monitoring guide](MONITORING.md).
