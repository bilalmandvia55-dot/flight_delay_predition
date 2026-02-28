"""
Model Training — trains Logistic Regression, Random Forest, XGBoost.
Logs all runs to MLflow. Saves the best model to disk.
"""

import os
import logging
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, classification_report)
from xgboost import XGBClassifier

from features.engineering import build_preprocessor, prepare_features

logger = logging.getLogger(__name__)
os.makedirs("models", exist_ok=True)
os.makedirs("logs", exist_ok=True)

MLFLOW_URI      = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
EXPERIMENT_NAME = "flight_delay_prediction"


def get_candidates() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, class_weight="balanced",
            n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            scale_pos_weight=3, eval_metric="logloss",
            random_state=42, n_jobs=-1),
    }


def compute_metrics(pipeline, X_test, y_test) -> dict:
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
    }


def train_all_models(df: pd.DataFrame) -> str:
    """
    Full training pipeline.
    Returns path to saved best model.
    Also returns results dict (used by Streamlit dashboard).
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y_cls, _ = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cls, test_size=0.2, stratify=y_cls, random_state=42
    )
    logger.info(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

    results = {}
    for name, clf in get_candidates().items():
        logger.info(f"Training {name}...")
        with mlflow.start_run(run_name=name):
            pipe = Pipeline([("preprocessor", build_preprocessor()), ("classifier", clf)])
            pipe.fit(X_train, y_train)
            metrics = compute_metrics(pipe, X_test, y_test)
            mlflow.log_params(clf.get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(pipe, artifact_path="model")
            results[name] = {
                "pipeline": pipe, "metrics": metrics,
                "X_test": X_test, "y_test": y_test,
                "y_pred": pipe.predict(X_test),
                "y_proba": pipe.predict_proba(X_test)[:, 1],
                **metrics,
            }
            logger.info(f"  {name}: ROC-AUC={metrics['roc_auc']} F1={metrics['f1']}")

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best      = results[best_name]
    logger.info(f"🏆 Best: {best_name} (ROC-AUC={best['roc_auc']})")

    # Print classification report
    print(f"\n{'='*50}")
    print(f"Best Model: {best_name}")
    print(classification_report(best["y_test"], best["y_pred"],
                                  target_names=["On-Time", "Delayed"]))

    # Save to disk
    model_path = "models/best_model.joblib"
    joblib.dump(best["pipeline"], model_path)
    joblib.dump({
        "model_name": best_name,
        **best["metrics"],
        "all_results": {k: v["metrics"] for k, v in results.items()},
    }, "models/model_metadata.joblib")

    logger.info(f"Saved → {model_path} ✅")
    return model_path, results, best_name


def load_saved_model():
    """Load model from disk. Returns (pipeline, metadata) or (None, None)."""
    try:
        pipe = joblib.load("models/best_model.joblib")
        meta = joblib.load("models/model_metadata.joblib")
        return pipe, meta
    except FileNotFoundError:
        return None, None


if __name__ == "__main__":
    from etl.pipeline import run_etl
    df = run_etl()
    train_all_models(df)
