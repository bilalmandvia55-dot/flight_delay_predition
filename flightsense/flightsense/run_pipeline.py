"""
run_pipeline.py — one-click ETL → Train → Evaluate.

Usage:
    python run_pipeline.py           # full pipeline
    python run_pipeline.py --etl     # ETL only
    python run_pipeline.py --train   # train only (needs existing data)
"""

import os, sys, argparse, logging
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.StreamHandler(),
                               logging.FileHandler("logs/pipeline.log", mode="a")])
for d in ["logs", "models", "data", "reports"]:
    os.makedirs(d, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--etl",   action="store_true")
parser.add_argument("--train", action="store_true")
args = parser.parse_args()


def step_etl():
    from etl.pipeline import run_etl
    return run_etl()


def step_train(df):
    from models.train import train_all_models
    return train_all_models(df)


def step_evaluate(df, model_path):
    from sklearn.model_selection import train_test_split
    from features.engineering import prepare_features
    from evaluation.report import generate_report
    X, y, _ = prepare_features(df)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    generate_report(model_path, X_test, y_test)


print("🚀 FlightSense — Pipeline Starting")
print("=" * 50)

if args.etl:
    step_etl()
elif args.train:
    df = step_etl()
    model_path, _, _ = step_train(df)
    step_evaluate(df, model_path)
else:
    df = step_etl()
    model_path, _, _ = step_train(df)
    step_evaluate(df, model_path)

print("=" * 50)
print("✅ Done!")
print()
print("Next:")
print("  Streamlit:  streamlit run app.py")
print("  FastAPI:    uvicorn api.main:app --reload --port 8000")
print("  MLflow UI:  mlflow ui --port 5000")
print("  Docker:     docker-compose up --build")
