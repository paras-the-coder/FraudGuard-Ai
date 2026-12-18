from __future__ import annotations

from functools import lru_cache
import warnings

import joblib
import pandas as pd

from src.config import HIGH_RISK_THRESHOLD, LOW_RISK_THRESHOLD, MODEL_PATH
from src.data import engineer_features, model_input_frame


@lru_cache(maxsize=1)
def load_model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(MODEL_PATH)

    estimator = getattr(model, "named_steps", {}).get("model")
    if estimator is not None and not hasattr(estimator, "multi_class"):
        estimator.multi_class = "auto"
    return model


def risk_label(probability: float) -> tuple[str, str]:
    if probability >= HIGH_RISK_THRESHOLD:
        return "High", "risk-high"
    if probability >= LOW_RISK_THRESHOLD:
        return "Medium", "risk-medium"
    return "Low", "risk-low"


def predict_claims(data: pd.DataFrame, model=None, apply_business_rules: bool = True) -> pd.DataFrame:
    from src.rules import apply_business_rules_batch

    model = model or load_model()
    engineered = engineer_features(data)
    X = model_input_frame(engineered)
    base_probabilities = model.predict_proba(X)[:, 1]

    result = engineered.copy()
    result["base_fraud_probability"] = base_probabilities

    if apply_business_rules:
        adj_probs, signals_list = apply_business_rules_batch(result, base_probabilities)
        final_probabilities = adj_probs.tolist()
    else:
        final_probabilities = [float(p) for p in base_probabilities]
        signals_list = [[] for _ in range(len(result))]

    result["fraud_probability"] = final_probabilities
    result["prediction"] = ["Fraud" if p >= 0.5 else "Legitimate" for p in final_probabilities]
    result["risk_level"] = [risk_label(p)[0] for p in final_probabilities]
    result["rule_signals"] = signals_list
    return result
