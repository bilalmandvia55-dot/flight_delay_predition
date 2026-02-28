"""Airflow DAG: monthly model retraining pipeline."""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "mlops", "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "start_date": datetime(2024, 1, 1),
}

dag = DAG("flight_delay_retraining", default_args=default_args,
          schedule_interval="0 2 1 * *", catchup=False,
          tags=["mlops", "flight-delay"])


def etl_task(**ctx):
    import sys; sys.path.insert(0, "/opt/flightsense")
    from etl.pipeline import run_etl
    df = run_etl()
    ctx["ti"].xcom_push(key="rows", value=len(df))


def train_task(**ctx):
    import sys; sys.path.insert(0, "/opt/flightsense")
    from etl.pipeline import run_etl
    from models.train import train_all_models
    df = run_etl()
    train_all_models(df)


def validate_task(**ctx):
    import joblib
    meta = joblib.load("/opt/flightsense/models/model_metadata.joblib")
    if meta.get("roc_auc", 0) < 0.70:
        raise ValueError(f"ROC-AUC {meta['roc_auc']:.4f} below threshold 0.70")
    print(f"✅ Model passed: ROC-AUC={meta['roc_auc']:.4f}")


t1 = PythonOperator(task_id="ingest", python_callable=etl_task, dag=dag)
t2 = PythonOperator(task_id="train",  python_callable=train_task, dag=dag)
t3 = PythonOperator(task_id="validate", python_callable=validate_task, dag=dag)
t4 = BashOperator(task_id="deploy",
                   bash_command="cd /opt/flightsense && docker-compose restart api",
                   dag=dag)

t1 >> t2 >> t3 >> t4
