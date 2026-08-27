"""
features.py
Turn raw NDVI + rainfall time series into season-level features for modeling.
"""

import pandas as pd
import numpy as np


def aggregate_to_season(df: pd.DataFrame, date_col: str, value_col: str,
                         season_start_month: int = 3, season_end_month: int = 8) -> pd.DataFrame:
    """
    Aggregate a daily/monthly time series into growing-season summaries (mean, min, max)
    per year. Default months (March-August) approximate Kenya's long-rains maize season —
    adjust to your county's actual planting calendar.
    """
    df = df.copy()
    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    season_df = df[(df["month"] >= season_start_month) & (df["month"] <= season_end_month)]

    agg = season_df.groupby("year")[value_col].agg(["mean", "min", "max", "std"])
    agg.columns = [f"{value_col}_{stat}" for stat in agg.columns]
    return agg.reset_index()


def compute_anomaly(df: pd.DataFrame, value_col: str, baseline_years: list = None) -> pd.DataFrame:
    """
    Compute each year's anomaly relative to the long-term average (or a specified
    baseline period). Anomalies are often more predictive than raw values because
    they capture "worse/better than usual" rather than absolute magnitude.
    """
    df = df.copy()
    baseline = df if baseline_years is None else df[df["year"].isin(baseline_years)]
    long_term_mean = baseline[value_col].mean()
    long_term_std = baseline[value_col].std()
    df[f"{value_col}_anomaly"] = (df[value_col] - long_term_mean) / long_term_std
    return df


def build_feature_table(ndvi_season: pd.DataFrame, rainfall_season: pd.DataFrame) -> pd.DataFrame:
    """
    Merge NDVI and rainfall season-level features into a single table keyed by year,
    ready for joining with a yield label column.
    """
    features = ndvi_season.merge(rainfall_season, on="year", how="inner")
    return features


def assign_risk_label(yield_value: float, low_thresh: float, high_thresh: float) -> str:
    """
    Simple rule-based labeling to bootstrap a target variable if you don't have
    yield-risk labels directly (use with real historical yield figures per ward/year).
    """
    if yield_value < low_thresh:
        return "High Risk"
    elif yield_value < high_thresh:
        return "Medium Risk"
    else:
        return "Low Risk"
