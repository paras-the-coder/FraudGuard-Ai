from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def _clean_feature_name(name: str) -> str:
    clean = name.replace("num__", "").replace("cat__", "")
    clean = clean.replace("_", " ")
    return clean.title()


def create_explainer(model):
    """Create a SHAP explainer for the fitted pipeline's estimator."""
    estimator = model.named_steps["model"]
    return shap.TreeExplainer(estimator)


def _extract_positive_shap_values(shap_values) -> np.ndarray:
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1])
        return arr[0]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[0, :, -1]
    return arr[0]


def explain_prediction(
    model,
    row: pd.DataFrame,
    explainer=None,
    limit: int | None = 6,
) -> pd.DataFrame:
    """Compute per-feature SHAP contributions for a single preprocessed model input row."""
    preprocess = model.named_steps["preprocess"]
    active_explainer = explainer or create_explainer(model)

    transformed = preprocess.transform(row)
    feature_names = preprocess.get_feature_names_out()
    raw_shap = active_explainer.shap_values(transformed)
    contributions = _extract_positive_shap_values(raw_shap)

    output = pd.DataFrame(
        {
            "Feature": [_clean_feature_name(name) for name in feature_names],
            "Contribution": contributions,
        }
    )
    output["Direction"] = output["Contribution"].apply(
        lambda value: "Raises fraud risk" if value > 0 else "Lowers fraud risk"
    )
    output["Impact"] = output["Contribution"].abs()
    output = output.sort_values("Impact", ascending=False)
    if limit is not None:
        output = output.head(limit)
    output["Contribution"] = output["Contribution"].round(4)
    output["Impact"] = output["Impact"].round(4)
    return output[["Feature", "Direction", "Contribution", "Impact"]].reset_index(drop=True)


def top_feature_contributions(model, row: pd.DataFrame, limit: int = 6, explainer=None) -> pd.DataFrame:
    """Return top SHAP feature contributions for reports and UI summaries."""
    return explain_prediction(model, row, explainer=explainer, limit=limit)
