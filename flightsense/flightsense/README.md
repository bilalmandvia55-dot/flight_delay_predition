# ✈️ FlightSense AI — One Project, Every Deployment

One codebase. Run it locally, on Streamlit Cloud, or on AWS.

---

## 🗂 Structure

```
flightsense/
├── app.py               ← Streamlit dashboard (works everywhere)
├── run_pipeline.py      ← One-click ETL + Train locally
├── requirements.txt
├── Dockerfile
├── docker-compose.yml   ← PostgreSQL + MLflow + API + Dashboard
│
├── etl/pipeline.py      ← Ingest, clean, store (PostgreSQL or SQLite)
├── features/engineering.py ← Feature engineering
├── models/train.py      ← Train 3 models + MLflow tracking
├── evaluation/report.py ← Metrics + evaluation reports
├── api/main.py          ← FastAPI REST endpoint
├── api/monitoring.py    ← Drift detection + logging
├── mlflow_tracking/     ← MLflow helpers
├── airflow/dags/        ← Monthly retraining DAG
├── tests/               ← Unit tests
└── .github/workflows/   ← CI/CD → AWS
```

---

## 🚀 Option 1 — Run Locally

```bash
pip install -r requirements.txt
python run_pipeline.py        # ETL + train + evaluate
streamlit run app.py          # Dashboard on http://localhost:8501
uvicorn api.main:app --reload # API on http://localhost:8000
mlflow ui --port 5000         # MLflow on http://localhost:5000
```

---

## 🐳 Option 2 — Docker (Full Stack)

```bash
# First run pipeline to create model
docker-compose --profile pipeline up pipeline

# Then start everything
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Dashboard | http://localhost:8501 |
| API | http://localhost:8000 |
| MLflow UI | http://localhost:5000 |

---

## ☁️ Option 3 — Streamlit Cloud (Free)

```bash
git init && git add . && git commit -m "init"
git remote add origin https://github.com/YOUR_USER/YOUR_REPO.git
git push -u origin main
```
Then go to **https://share.streamlit.io** → New app → select repo → `app.py` → Deploy.

The app trains itself automatically on first load. No setup needed.

---

## 🌐 Option 4 — AWS (Production)

See `DEPLOY_AWS.md` for EC2 + ECR + RDS deployment.

---

## 🧪 Tests

```bash
pytest tests/ -v
```
