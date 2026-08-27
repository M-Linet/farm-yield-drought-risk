"""
model.py
Train and evaluate a yield-risk classifier from engineered features.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from xgboost import XGBClassifier


def train_baseline(X: pd.DataFrame, y: pd.Series, test_size: float = 0.25, random_state: int = 42):
    """Train a simple logistic regression baseline — always start here before XGBoost."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("=== Logistic Regression Baseline ===")
    print(classification_report(y_test, preds))
    return model, (X_test, y_test, preds)


def train_xgboost(X: pd.DataFrame, y: pd.Series, test_size: float = 0.25, random_state: int = 42):
    """Train an XGBoost classifier — good default for small/medium tabular datasets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    model = XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        eval_metric="mlogloss", random_state=random_state
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("=== XGBoost ===")
    print(classification_report(y_test, preds))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    return model, (X_test, y_test, preds)


def save_model(model, path: str = "models/yield_risk_model.pkl"):
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path: str = "models/yield_risk_model.pkl"):
    return joblib.load(path)
