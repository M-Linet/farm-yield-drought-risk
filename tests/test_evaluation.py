import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import FEATURES, evaluate


def test_published_results():
    by_source = evaluate().groupby("label_source")["correct"].sum()
    assert by_source["proxy_anomaly"] == 6
    assert by_source["real_yield"] == 2


def test_saved_model_uses_zero_for_high_risk():
    """The dashboard must read 0 as High Risk, or every prediction is shown reversed."""
    df = evaluate()
    model = joblib.load(ROOT / "models/yield_risk_model.pkl")
    shown_high = model.predict(df[FEATURES]) == 0
    assert (shown_high == (df["actual"] == 1)).sum() == 8
