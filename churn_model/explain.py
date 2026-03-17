from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PredictionResult:
    churn_yes_no: str
    churn_probability: float
    risk_category: str
    key_factors: list[dict[str, Any]]


def risk_category_from_probability(p: float) -> str:
    if p < 0.33:
        return "Low Risk"
    if p < 0.66:
        return "Medium Risk"
    return "High Risk"


def _get_feature_names(preprocess) -> list[str]:
    # ColumnTransformer.get_feature_names_out is available in modern sklearn,
    # but we keep this helper to control formatting.
    names = list(preprocess.get_feature_names_out())
    # Examples: "num__tenure", "cat__Contract_Month-to-month"
    return names


def _group_contributions_by_raw_feature(feature_names: list[str], contrib: np.ndarray) -> dict[str, float]:
    grouped: dict[str, float] = {}
    for name, val in zip(feature_names, contrib, strict=False):
        raw = name
        if raw.startswith("num__"):
            raw = raw[len("num__") :]
        elif raw.startswith("cat__"):
            raw = raw[len("cat__") :]
            raw = raw.split("_", 1)[0]  # Contract_Month-to-month -> Contract
        grouped[raw] = grouped.get(raw, 0.0) + float(val)
    return grouped


def explain_customer_row(
    pipeline,
    feature_columns: list[str],
    row: dict[str, Any],
    *,
    threshold: float = 0.5,
    top_k: int = 6,
) -> PredictionResult:
    """
    Returns:
      - churn yes/no
      - churn probability
      - risk category
      - key factors: positive values push toward churn, negative push away
    """
    x = pd.DataFrame([row], columns=feature_columns)
    x = x.copy()
    if "TotalCharges" in x.columns:
        x["TotalCharges"] = pd.to_numeric(x["TotalCharges"], errors="coerce")

    proba = float(pipeline.predict_proba(x)[0, 1])
    label = "Yes" if proba >= float(threshold) else "No"
    risk = risk_category_from_probability(proba)

    preprocess = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]

    # contribution in log-odds space: w_i * x_i
    X_t = preprocess.transform(x)
    w = clf.coef_.ravel()
    contrib = (X_t.multiply(w)).toarray().ravel() if hasattr(X_t, "multiply") else (X_t * w).ravel()
    feature_names = _get_feature_names(preprocess)

    grouped = _group_contributions_by_raw_feature(feature_names, contrib)
    ranked = sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_k]

    key_factors = []
    for feat, val in ranked:
        key_factors.append(
            {
                "feature": feat,
                "direction": "increases churn risk" if val >= 0 else "decreases churn risk",
                "impact_log_odds": float(val),
            }
        )

    return PredictionResult(
        churn_yes_no=label,
        churn_probability=proba,
        risk_category=risk,
        key_factors=key_factors,
    )

