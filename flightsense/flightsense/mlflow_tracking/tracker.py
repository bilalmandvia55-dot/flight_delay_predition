"""MLflow experiment tracking utilities."""

import os
import mlflow
import pandas as pd

EXPERIMENT_NAME = "flight_delay_prediction"


def setup_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment(EXPERIMENT_NAME)


def list_runs() -> pd.DataFrame:
    setup_mlflow()
    client     = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return pd.DataFrame()
    runs = client.search_runs(experiment.experiment_id)
    return pd.DataFrame([
        {"run_id": r.info.run_id,
         "name":   r.data.tags.get("mlflow.runName", ""),
         **r.data.metrics}
        for r in runs
    ]).sort_values("roc_auc", ascending=False) if runs else pd.DataFrame()
