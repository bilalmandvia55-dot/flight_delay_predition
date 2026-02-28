"""
Feature engineering + sklearn preprocessing pipeline.
Used by both the training pipeline AND the Streamlit app.
"""

import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

NUMERIC_FEATURES     = ["distance", "dep_hour", "taxi_out", "carrier_delay",
                         "weather_delay", "is_weekend", "is_rush_hour", "delay_per_mile"]
CATEGORICAL_FEATURES = ["airline", "day_of_week", "month"]
ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_CLF           = "is_delayed"
TARGET_REG           = "arr_delay"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_weekend"]    = df["day_of_week"].isin([6, 7]).astype(int)
    df["is_rush_hour"]  = df["dep_hour"].apply(
        lambda h: 1 if h in range(7, 10) or h in range(16, 20) else 0
    )
    dep_delay = df.get("dep_delay", pd.Series(0, index=df.index))
    df["delay_per_mile"] = (dep_delay / (df["distance"] + 1)).clip(-1, 5)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe,     CATEGORICAL_FEATURES),
    ], remainder="drop")


def prepare_features(df: pd.DataFrame):
    """Returns (X, y_classification, y_regression)."""
    df = engineer_features(df)
    for col in ALL_FEATURES:
        if col not in df.columns:
            df[col] = 0
    X     = df[ALL_FEATURES]
    y_cls = df[TARGET_CLF] if TARGET_CLF in df.columns else None
    y_reg = df[TARGET_REG] if TARGET_REG in df.columns else None
    return X, y_cls, y_reg


def input_to_features(input_dict: dict) -> pd.DataFrame:
    """Convert a single prediction input dict → feature DataFrame."""
    dow = int(input_dict.get("day_of_week", 3))
    h   = int(input_dict.get("dep_hour", 14))
    row = {
        "distance":      float(input_dict.get("distance", 1000)),
        "dep_hour":      h,
        "taxi_out":      float(input_dict.get("taxi_out", 15)),
        "carrier_delay": float(input_dict.get("carrier_delay", 0)),
        "weather_delay": float(input_dict.get("weather_delay", 0)),
        "is_weekend":    1 if dow in [6, 7] else 0,
        "is_rush_hour":  1 if h in list(range(7, 10)) + list(range(16, 20)) else 0,
        "delay_per_mile": 0.0,
        "airline":       input_dict.get("airline", "AA"),
        "day_of_week":   dow,
        "month":         int(input_dict.get("month", 6)),
    }
    return pd.DataFrame([row])
