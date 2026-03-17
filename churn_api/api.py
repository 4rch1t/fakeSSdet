from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pandas.api.types import is_numeric_dtype

from churn_model.explain import explain_customer_row


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
META_PATH = ARTIFACTS_DIR / "churn_model_meta.json"
DATASET_DEFAULT = ROOT / "archive (1)" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FRONTEND_DIR = ROOT / "frontend"


def _load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_DEFAULT)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def _load_artifacts() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Train it first: python -m churn_model.train"
        )
    bundle = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    return {"pipeline": bundle["pipeline"], "feature_columns": bundle["feature_columns"], "meta": meta}


app = FastAPI(title="Churn Prediction API", version="1.0")

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/meta")
def meta():
    try:
        return _load_artifacts()["meta"]
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/schema")
def schema():
    df = _load_dataset()
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    feature_columns = list(df.columns)
    categorical = [c for c in df.columns if not is_numeric_dtype(df[c])]
    numeric = [c for c in df.columns if c not in categorical]

    categories: dict[str, list[str]] = {}
    for c in categorical:
        vals = (
            df[c]
            .astype(str)
            .fillna("")
            .replace("nan", "")
            .unique()
            .tolist()
        )
        vals = [v for v in vals if v != ""]
        vals.sort()
        categories[c] = vals

    numeric_limits: dict[str, dict[str, float]] = {}
    numeric_defaults: dict[str, float] = {}
    for c in numeric:
        s = pd.to_numeric(df[c], errors="coerce")
        s = s.dropna()
        if len(s) == 0:
            continue
        numeric_limits[c] = {
            "min": float(s.min()),
            "max": float(s.max()),
        }
        numeric_defaults[c] = float(s.median())

    categorical_defaults: dict[str, str] = {}
    for c in categorical:
        # most frequent non-empty value
        s = df[c].astype(str).replace("nan", "").fillna("")
        s = s[s != ""]
        if len(s) == 0:
            continue
        categorical_defaults[c] = str(s.mode(dropna=True).iloc[0])

    return {
        "feature_columns": feature_columns,
        "categorical_columns": categorical,
        "numeric_columns": numeric,
        "categories": categories,
        "numeric_limits": numeric_limits,
        "numeric_defaults": numeric_defaults,
        "categorical_defaults": categorical_defaults,
    }


@app.get("/api/insights")
def insights():
    df = _load_dataset()
    churn_counts = df["Churn"].value_counts().to_dict() if "Churn" in df.columns else {}

    tenure = df["tenure"].dropna().astype(float) if "tenure" in df.columns else pd.Series([], dtype=float)
    bins = np.linspace(0, max(1.0, float(tenure.max() if len(tenure) else 1.0)), 21)
    hist_all, edges = np.histogram(tenure, bins=bins)

    def _hist_for(label: str):
        if "Churn" not in df.columns or "tenure" not in df.columns:
            return [0] * (len(edges) - 1)
        s = df.loc[df["Churn"] == label, "tenure"].dropna().astype(float)
        h, _ = np.histogram(s, bins=edges)
        return h.tolist()

    return {
        "churn_counts": churn_counts,
        "tenure_edges": edges.tolist(),
        "tenure_hist_all": hist_all.tolist(),
        "tenure_hist_churn_yes": _hist_for("Yes"),
        "tenure_hist_churn_no": _hist_for("No"),
    }


@app.post("/api/predict")
def predict(payload: dict[str, Any]):
    try:
        art = _load_artifacts()
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))

    pipe = art["pipeline"]
    feature_columns: list[str] = art["feature_columns"]
    threshold = float((art.get("meta") or {}).get("threshold", 0.5))

    row = {c: payload.get(c, None) for c in feature_columns}
    result = explain_customer_row(pipe, feature_columns, row, threshold=threshold, top_k=6)

    return {
        "churn_prediction": result.churn_yes_no,  # Yes/No
        "churn_probability": result.churn_probability,
        "risk_category": result.risk_category,  # Low/Medium/High Risk
        "key_factors": result.key_factors,
        "decision_threshold": threshold,
    }

