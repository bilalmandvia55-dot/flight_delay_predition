FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y gcc libpq-dev curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p logs models data reports

EXPOSE 8000 8501

HEALTHCHECK CMD curl -f http://localhost:8000/health || exit 1

# Default: run API. Override with: docker run ... streamlit run app.py
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
