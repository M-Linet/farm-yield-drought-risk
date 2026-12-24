"""Leave-one-out evaluation, split by where each label came from.

Run from the project root: python src/evaluate.py
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import LeaveOneOut, cross_val_predict

DATA = Path(__file__).resolve().parents[1] / "data/processed/features_with_labels.csv"
FEATURES = ["ndvi_mean", "rainfall_mm_mean", "ndvi_mean_anomaly", "rainfall_mm_mean_anomaly"]


def evaluate(path=DATA):
    df = pd.read_csv(path)
    # 1 always means High Risk. LabelEncoder sorts names alphabetically and gave High Risk 0.
    df["actual"] = (df["risk_label"] == "High Risk").astype(int)
    df["predicted"] = cross_val_predict(
        LogisticRegression(max_iter=1000), df[FEATURES], df["actual"], cv=LeaveOneOut()
    )
    df["correct"] = df["actual"] == df["predicted"]
    return df


if __name__ == "__main__":
    df = evaluate()
    print(classification_report(df["actual"], df["predicted"], target_names=["Not High Risk", "High Risk"]))
    print(df.groupby("label_source")["correct"].agg(["sum", "count"]))
