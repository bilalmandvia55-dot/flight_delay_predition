"""Evaluation report generation."""

import os, json, logging
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report

logger = logging.getLogger(__name__)
os.makedirs("reports", exist_ok=True)


def generate_report(model_path: str, X_test, y_test) -> dict:
    model  = joblib.load(model_path)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    cm     = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    report = {
        "roc_auc": float(auc(fpr, tpr)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(
            y_test, y_pred, target_names=["On-Time", "Delayed"], output_dict=True),
    }
    with open("reports/evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Report saved → reports/evaluation_report.json")
    print(classification_report(y_test, y_pred, target_names=["On-Time", "Delayed"]))
    return report
