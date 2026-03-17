from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATASET_DEFAULT = ROOT / "archive (1)" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
META_PATH = ARTIFACTS_DIR / "churn_model_meta.json"


@dataclass(frozen=True)
class ModelMeta:
    dataset_path: str
    n_rows: int
    n_features_raw: int
    target_positive_label: str
    test_size: float
    val_size: float
    random_state: int
    auc: float
    accuracy: float
    feature_columns: list[str]
    threshold: float
    hyperparams: dict
    confusion_matrix: list[list[int]]
    classification_report: dict
    roc_curve: dict


def _coerce_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _coerce_total_charges(df)
    return df


def build_pipeline(X: pd.DataFrame, *, class_weight=None, C: float = 1.0) -> Pipeline:
    # Drop ID-like columns if present.
    X = X.copy()
    drop_cols = [c for c in ["customerID"] if c in X.columns]
    X = X.drop(columns=drop_cols, errors="ignore")

    # Pandas may use "string" dtype (not "object"), so rely on numeric test.
    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]

    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=2000,
        solver="saga",
        n_jobs=-1,
        class_weight=class_weight,
        C=C,
    )

    return Pipeline(steps=[("preprocess", pre), ("clf", clf)])


def _best_threshold_for_accuracy(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    thresholds = np.linspace(0.05, 0.95, 19)
    best_t = 0.5
    best_acc = -1.0
    for t in thresholds:
        pred = (proba >= t).astype(int)
        acc = float(accuracy_score(y_true, pred))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t, best_acc


def train_and_save(
    dataset_path: Path = DATASET_DEFAULT,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> ModelMeta:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(dataset_path)

    if "Churn" not in df.columns:
        raise ValueError("Expected target column 'Churn' in dataset.")

    y = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(int)
    X = df.drop(columns=["Churn"])

    # Ensure customerID isn't treated as a feature.
    X = X.drop(columns=["customerID"], errors="ignore")

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=val_size,
        random_state=random_state,
        stratify=y_train_full,
    )

    candidates: list[tuple[float, float, object, float]] = []
    for class_weight in [None, "balanced"]:
        for C in [0.3, 1.0, 3.0, 10.0]:
            pipe = build_pipeline(X_train, class_weight=class_weight, C=C)
            pipe.fit(X_train, y_train)
            val_proba = pipe.predict_proba(X_val)[:, 1]
            t, acc_val = _best_threshold_for_accuracy(y_val.to_numpy(), val_proba)
            candidates.append((acc_val, t, class_weight, float(C)))

    candidates.sort(key=lambda x: x[0], reverse=True)
    best_acc_val, best_t, best_class_weight, best_C = candidates[0]

    pipe = build_pipeline(X_train_full, class_weight=best_class_weight, C=best_C)
    pipe.fit(X_train_full, y_train_full)

    proba = pipe.predict_proba(X_test)[:, 1]
    preds = (proba >= best_t).astype(int)

    auc = float(roc_auc_score(y_test, proba))
    acc = float(accuracy_score(y_test, preds))
    cm = confusion_matrix(y_test, preds).tolist()
    fpr, tpr, thr = roc_curve(y_test, proba)
    report_dict = classification_report(y_test, preds, digits=4, output_dict=True)

    # Persist pipeline + a small meta file for the UI.
    joblib.dump({"pipeline": pipe, "feature_columns": list(X.columns)}, MODEL_PATH)

    meta = ModelMeta(
        dataset_path=str(dataset_path),
        n_rows=int(df.shape[0]),
        n_features_raw=int(X.shape[1]),
        target_positive_label="Yes",
        test_size=float(test_size),
        val_size=float(val_size),
        random_state=int(random_state),
        auc=auc,
        accuracy=acc,
        feature_columns=list(X.columns),
        threshold=float(best_t),
        hyperparams={
            "model": "LogisticRegression",
            "class_weight": best_class_weight,
            "C": float(best_C),
            "threshold_selection": "grid-search to maximize validation accuracy",
            "val_accuracy_best": float(best_acc_val),
        },
        confusion_matrix=cm,
        classification_report=report_dict,
        roc_curve={
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "thresholds": [None if not np.isfinite(x) else float(x) for x in thr],
        },
    )
    META_PATH.write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")

    report = classification_report(y_test, preds, digits=4)
    print(f"AUC: {auc:.4f} | Accuracy: {acc:.4f} | Threshold: {best_t:.2f}")
    print(f"Best val accuracy (threshold tuned): {best_acc_val:.4f}")
    print(report)
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved meta  to: {META_PATH}")
    return meta


if __name__ == "__main__":
    train_and_save()

