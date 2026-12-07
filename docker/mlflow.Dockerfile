# Tracking server and model registry shared by training and the API.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# MLflow 2.22 does not work with SQLAlchemy 2.1 (same cap as requirements-model.txt).
RUN pip install mlflow==2.22.5 "SQLAlchemy>=2.0,<2.1"

WORKDIR /mlflow
EXPOSE 5000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

# The registry lives in SQLite and the artifacts are proxied by the server (mlflow-artifacts:/),
# so clients on the host and in other containers can all read and write models over HTTP.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/registry.db", \
     "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts"]
