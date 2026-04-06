"""
test_data.py — Data pipeline quality gates.
"""
import pytest
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.data_pipeline import (
    load_raw_data, engineer_features
)

RAW_PATH  = "src/data/raw/telco_churn.csv"
PROC_PATH = "data/processed/churn_features.parquet"


class TestLoadRawData:
    def test_loads_successfully(self):
        df = load_raw_data(RAW_PATH)
        assert isinstance(df, pd.DataFrame)

    def test_row_count(self):
        df = load_raw_data(RAW_PATH)
        assert len(df) == 7043

    def test_required_columns_present(self):
        df = load_raw_data(RAW_PATH)
        for col in ["customerID","tenure","MonthlyCharges","TotalCharges","Churn"]:
            assert col in df.columns

    def test_churn_rate_reasonable(self):
        df = load_raw_data(RAW_PATH)
        rate = (df["Churn"] == "Yes").mean()
        assert 0.20 <= rate <= 0.35


class TestEngineerFeatures:
    def setup_method(self):
        raw = load_raw_data(RAW_PATH)
        self.df = engineer_features(raw)

    def test_no_nulls(self):
        assert self.df.isnull().sum().sum() == 0

    def test_no_object_dtypes(self):
        obj_cols = self.df.select_dtypes("object").columns.tolist()
        assert len(obj_cols) == 0

    def test_target_is_binary(self):
        assert set(self.df["Churn"].unique()).issubset({0, 1})

    def test_interaction_feature_exists(self):
        assert "charges_per_tenure" in self.df.columns

    def test_log_features_exist(self):
        assert "log_monthly_charges" in self.df.columns
        assert "log_total_charges" in self.df.columns


class TestProcessedParquet:
    def test_parquet_loadable(self):
        df = pd.read_parquet(PROC_PATH)
        assert len(df) > 0

    def test_parquet_no_nulls(self):
        df = pd.read_parquet(PROC_PATH)
        assert df.isnull().sum().sum() == 0