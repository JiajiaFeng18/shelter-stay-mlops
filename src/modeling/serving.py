"""MLflow serving interface: one positive-class risk score per input row."""
import mlflow.pyfunc
import numpy as np
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema, TensorSpec

from src.modeling.features import CATEGORIES


def signature():
    cols = [ColSpec("string", "intake_time"), ColSpec("double", "age_days", required=False)]
    cols.extend(ColSpec("boolean" if col == "neutered" else "string", col, required=False)
                for col in CATEGORIES)
    return ModelSignature(inputs=Schema(cols), outputs=Schema([TensorSpec(np.dtype("float64"), (-1,))]))


class IntakeRisk(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, context, model_input, params=None):
        return self.pipeline.predict_proba(model_input)[:, 1]
