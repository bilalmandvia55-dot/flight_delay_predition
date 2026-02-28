"""Unit tests — pytest tests/ -v"""
import os, sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


class TestETL:
    def test_generate_synthetic(self):
        from etl.pipeline import generate_synthetic_data
        df = generate_synthetic_data(n_rows=500)
        assert len(df) == 500
        assert "arr_delay" in df.columns
        assert "airline" in df.columns

    def test_clean_creates_target(self):
        from etl.pipeline import clean_data
        df = pd.DataFrame({
            "arr_delay": [20, -5, 5, 30], "dep_delay": [10, 0, 0, 25],
            "airline": ["AA","DL","UA","AA"], "distance": [1000,500,750,1200],
            "day_of_week": [1,2,3,4], "month": [6,6,6,6],
        })
        clean = clean_data(df)
        assert "is_delayed" in clean.columns
        assert clean["is_delayed"].isin([0, 1]).all()

    def test_clean_removes_extreme(self):
        from etl.pipeline import clean_data
        df = pd.DataFrame({
            "arr_delay": [1000, 20, -200, 5], "dep_delay": [0]*4,
            "airline": ["AA"]*4, "distance": [1000]*4, "day_of_week": [1]*4,
        })
        clean = clean_data(df)
        assert clean["arr_delay"].between(-120, 600).all()


class TestFeatures:
    def _df(self):
        return pd.DataFrame({
            "arr_delay": [20,-5,30], "dep_delay": [10,0,25],
            "airline": ["AA","DL","UA"], "distance": [1000,500,1500],
            "day_of_week": [1,6,3], "month": [6,12,3],
            "dep_hour": [14,8,20], "taxi_out": [15,10,20],
            "carrier_delay": [0,0,10], "weather_delay": [0,5,0],
            "is_delayed": [1,0,1],
        })

    def test_engineer_adds_cols(self):
        from features.engineering import engineer_features
        result = engineer_features(self._df())
        for col in ["is_weekend", "is_rush_hour", "delay_per_mile"]:
            assert col in result.columns

    def test_weekend_flag(self):
        from features.engineering import engineer_features
        result = engineer_features(self._df())
        assert result.loc[result["day_of_week"] == 6, "is_weekend"].iloc[0] == 1
        assert result.loc[result["day_of_week"] == 1, "is_weekend"].iloc[0] == 0

    def test_prepare_features_shape(self):
        from features.engineering import prepare_features
        X, y_cls, _ = prepare_features(self._df())
        assert len(X) == 3
        assert X.shape[1] > 5

    def test_input_to_features(self):
        from features.engineering import input_to_features
        X = input_to_features({"airline":"AA","distance":1000,"day_of_week":3,
                                "month":6,"dep_hour":14,"taxi_out":15,
                                "carrier_delay":0,"weather_delay":0})
        assert X.shape == (1, 11)


class TestAPI:
    def test_health(self):
        from fastapi.testclient import TestClient
        from api.main import app
        r = TestClient(app).get("/health")
        assert r.status_code == 200
        assert "status" in r.json()

    def test_bad_input_422(self):
        from fastapi.testclient import TestClient
        from api.main import app
        r = TestClient(app).post("/predict", json={"day_of_week": 99})
        assert r.status_code == 422


class TestMonitoring:
    def test_no_log(self, tmp_path, monkeypatch):
        import api.monitoring as m
        monkeypatch.setattr(m, "INFERENCE_LOG", tmp_path / "nope.jsonl")
        result = m.get_prediction_stats()
        assert result["total"] == 0

    def test_drift_detected(self):
        from api.monitoring import check_drift
        ref = pd.DataFrame({"dist": [1000, 1100, 900]})
        cur = pd.DataFrame({"dist": [400, 450, 380]})
        report = check_drift(ref, cur)
        assert report["dist"]["drifted"] is True
