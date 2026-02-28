"""
ETL Pipeline — ingests, cleans, and stores flight data.
Uses PostgreSQL in production, SQLite as local/cloud fallback.
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

AIRLINES   = ["AA", "UA", "DL", "WN", "B6", "AS", "NK", "F9", "G4", "SY"]
AIRPORTS   = ["JFK", "LAX", "ORD", "DFW", "ATL", "SFO", "SEA", "MIA", "BOS", "DEN",
               "LAS", "PHX", "IAH", "MCO", "EWR", "CLT", "LGA", "DTW", "MSP", "SJC"]

BTS_COLUMN_MAP = {
    "FlightDate": "flight_date", "Reporting_Airline": "airline",
    "Origin": "origin", "Dest": "destination", "DayOfWeek": "day_of_week",
    "Month": "month", "DepTime": "dep_time", "DepDelay": "dep_delay",
    "ArrDelay": "arr_delay", "Distance": "distance", "TaxiOut": "taxi_out",
    "CarrierDelay": "carrier_delay", "WeatherDelay": "weather_delay",
}


def get_engine():
    """Return SQLAlchemy engine. Tries PostgreSQL first, falls back to SQLite."""
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    name = os.getenv("DB_NAME", "flight_db")
    user = os.getenv("DB_USER", "postgres")
    pw   = os.getenv("DB_PASSWORD", "postgres")
    pg_url = f"postgresql://{user}:{pw}@{host}:{port}/{name}"
    try:
        engine = create_engine(pg_url, connect_args={"connect_timeout": 3})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Connected to PostgreSQL ✅")
        return engine
    except Exception:
        logger.warning("PostgreSQL unavailable — using SQLite fallback.")
        os.makedirs("data", exist_ok=True)
        return create_engine("sqlite:///data/flights.db")


def generate_synthetic_data(n_rows: int = 80000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic BTS-style flight data."""
    np.random.seed(seed)
    day_of_week    = np.random.randint(1, 8, n_rows)
    month          = np.random.randint(1, 13, n_rows)
    dep_hour       = np.random.choice(
        np.concatenate([np.arange(6, 23), np.arange(7, 10), np.arange(16, 20)]), n_rows
    )
    airline        = np.random.choice(AIRLINES, n_rows)
    distance       = np.abs(np.random.normal(900, 500, n_rows)).clip(80, 3000)
    taxi_out       = np.abs(np.random.normal(15, 7, n_rows)).clip(3, 60)
    carrier_delay  = np.where(np.random.random(n_rows) < 0.18,
                               np.abs(np.random.exponential(22, n_rows)), 0)
    weather_delay  = np.where(np.random.random(n_rows) < 0.08,
                               np.abs(np.random.exponential(18, n_rows)), 0)
    base = (
        carrier_delay * 1.1 + weather_delay * 1.2
        + np.where(np.isin(day_of_week, [5, 7]), 8, 0)
        + np.where(np.isin(dep_hour, list(range(7, 10)) + list(range(16, 20))), 6, 0)
        + np.where(np.isin(month, [6, 7, 8, 12]), 5, 0)
        + np.random.normal(0, 12, n_rows)
    )
    arr_delay = base + np.random.normal(0, 8, n_rows)
    dep_delay = base * 0.8 + np.random.normal(0, 6, n_rows)

    df = pd.DataFrame({
        "flight_date": pd.date_range("2023-01-01", periods=n_rows, freq="1h")
                         .strftime("%Y-%m-%d"),
        "airline": airline, "origin": np.random.choice(AIRPORTS, n_rows),
        "destination": np.random.choice(AIRPORTS, n_rows),
        "day_of_week": day_of_week, "month": month,
        "dep_hour": dep_hour, "dep_delay": dep_delay,
        "arr_delay": arr_delay, "distance": distance,
        "taxi_out": taxi_out, "carrier_delay": carrier_delay,
        "weather_delay": weather_delay,
    })
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/flights_synthetic.csv", index=False)
    logger.info(f"Synthetic data saved → data/flights_synthetic.csv ({len(df):,} rows)")
    return df


def load_raw_csv(data_dir: str = "data/") -> pd.DataFrame:
    """Load CSV files from data dir, generating synthetic if none found."""
    files = glob.glob(os.path.join(data_dir, "*.csv"))
    if not files:
        logger.warning("No CSV files found — generating synthetic data.")
        return generate_synthetic_data(
            n_rows=int(os.getenv("N_SYNTHETIC_ROWS", 80000))
        )
    dfs = [pd.read_csv(f, low_memory=False) for f in files]
    logger.info(f"Loaded {len(files)} CSV file(s): {sum(len(d) for d in dfs):,} total rows")
    return pd.concat(dfs, ignore_index=True)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise, clean and create target labels."""
    df = df.rename(columns={k: v for k, v in BTS_COLUMN_MAP.items() if k in df.columns})
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    for col in ["month", "dep_hour", "taxi_out", "carrier_delay", "weather_delay", "dep_delay"]:
        if col not in df.columns:
            df[col] = 0.0

    df = df.dropna(subset=["arr_delay", "airline", "distance", "day_of_week"])
    df = df[df["arr_delay"].between(-120, 600)]

    for col in ["carrier_delay", "weather_delay", "taxi_out", "dep_delay"]:
        df[col] = df[col].fillna(0)

    df["is_delayed"] = (df["arr_delay"] > 15).astype(int)

    if "dep_time" in df.columns:
        df["dep_hour"] = (df["dep_time"] // 100).clip(0, 23).astype(int)

    df["month"]       = df["month"].fillna(1).astype(int).clip(1, 12)
    df["day_of_week"] = df["day_of_week"].fillna(1).astype(int).clip(1, 7)

    logger.info(f"Clean: {len(df):,} rows | Delayed: {df['is_delayed'].mean():.1%}")
    return df.reset_index(drop=True)


def store_to_db(df: pd.DataFrame, engine, table: str = "flights") -> None:
    df.to_sql(table, engine, if_exists="replace", index=False, chunksize=10000)
    logger.info(f"Stored {len(df):,} rows → '{table}'")


def load_from_db(engine, table: str = "flights") -> pd.DataFrame:
    return pd.read_sql(f"SELECT * FROM {table}", engine)


def run_etl(data_dir: str = "data/") -> pd.DataFrame:
    logger.info("── ETL Pipeline ──────────────────────")
    raw   = load_raw_csv(data_dir)
    clean = clean_data(raw)
    store_to_db(clean, get_engine())
    logger.info("ETL complete ✅")
    return clean


if __name__ == "__main__":
    run_etl()
