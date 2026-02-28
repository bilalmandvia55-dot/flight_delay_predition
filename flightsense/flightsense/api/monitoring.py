"""Inference logging and drift detection."""

import os, json, logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)
os.makedirs("logs", exist_ok=True)
INFERENCE_LOG = Path("logs/inference_log.jsonl")


def log_inference(input_data: dict, prediction: str, probability: float):
    record = {"timestamp": datetime.utcnow().isoformat(),
              "input": input_data, "prediction": prediction,
              "probability": round(probability, 4)}
    with open(INFERENCE_LOG, "a") as f:
        f.write(json.dumps(record) + "\n")


def get_prediction_stats(last_n: int = 1000) -> dict:
    if not INFERENCE_LOG.exists():
        return {"total": 0, "message": "No inference log yet."}
    records = []
    with open(INFERENCE_LOG) as f:
        for line in f:
            try: records.append(json.loads(line))
            except: pass
    records = records[-last_n:]
    if not records:
        return {"total": 0}
    probs   = [r["probability"] for r in records]
    delayed = sum(1 for r in records if r["prediction"] == "Delayed")
    return {
        "total": len(records), "delayed_pct": round(delayed / len(records) * 100, 2),
        "avg_prob": round(sum(probs) / len(probs), 4),
        "min_prob": round(min(probs), 4), "max_prob": round(max(probs), 4),
    }


def check_drift(reference_df, current_df) -> dict:
    import pandas as pd
    report = {}
    for col in reference_df.select_dtypes(include="number").columns:
        if col in current_df.columns:
            ref, cur = reference_df[col].mean(), current_df[col].mean()
            pct = abs(cur - ref) / (abs(ref) + 1e-9) * 100
            report[col] = {"ref_mean": round(ref, 3), "cur_mean": round(cur, 3),
                           "drift_pct": round(pct, 2), "drifted": pct > 20}
    drifted = [c for c, v in report.items() if v["drifted"]]
    if drifted:
        logger.warning(f"⚠ Drift detected: {drifted}")
    return report
