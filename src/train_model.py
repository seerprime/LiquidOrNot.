"""
train_model.py
---------------
Trains two classifiers to predict bank liquidity risk tier
(Low / Medium / High) directly from raw financial statement fields:

  1. RandomForestClassifier (scikit-learn) -- fast, robust baseline.
  2. XGBoostClassifier                      -- gradient-boosted model,
                                                usually the stronger performer.

Both are evaluated on a held-out test split and the better model
(by macro F1) is saved to models/liquidor_model.pkl for use by the
Streamlit dashboard. Feature importances are also saved so the
dashboard can show explainable insights without recomputing SHAP
values live for every institution.

Run:
    python src/train_model.py
"""

import json
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from pipeline import run_pipeline

FEATURE_COLS = [
    "total_assets_musd",
    "total_liabilities_musd",
    "total_deposits_musd",
    "hqla_musd",
    "net_cash_outflows_30d_musd",
    "total_loans_musd",
    "tier1_capital_musd",
    "risk_weighted_assets_musd",
    "non_performing_loans_musd",
    "LCR",
    "LDR",
    "tier1_capital_ratio",
    "npl_ratio",
    "asset_coverage_ratio",
]

MODEL_PATH = "models/liquidor_model.pkl"
METRICS_PATH = "models/metrics.json"


def main():
    df = run_pipeline()

    X = df[FEATURE_COLS]
    y = df["risk_label"]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.25, random_state=42, stratify=y_enc
    )

    # --- Random Forest ---
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=6, random_state=42, class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_f1 = f1_score(y_test, rf_pred, average="macro")

    # --- XGBoost ---
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        eval_metric="mlogloss",
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    xgb_f1 = f1_score(y_test, xgb_pred, average="macro")

    print("=== Random Forest ===")
    print(classification_report(y_test, rf_pred, target_names=le.classes_))
    print(f"Macro F1: {rf_f1:.3f}\n")

    print("=== XGBoost ===")
    print(classification_report(y_test, xgb_pred, target_names=le.classes_))
    print(f"Macro F1: {xgb_f1:.3f}\n")

    if xgb_f1 >= rf_f1:
        best_model, best_name, best_f1, best_pred = xgb, "XGBoost", xgb_f1, xgb_pred
    else:
        best_model, best_name, best_f1, best_pred = rf, "RandomForest", rf_f1, rf_pred

    print(f"Selected best model: {best_name} (macro F1 = {best_f1:.3f})")

    importances = dict(zip(FEATURE_COLS, best_model.feature_importances_.tolist()))
    importances = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "label_encoder": le,
        "feature_cols": FEATURE_COLS,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    metrics = {
        "best_model": best_name,
        "macro_f1": round(float(best_f1), 4),
        "rf_macro_f1": round(float(rf_f1), 4),
        "xgb_macro_f1": round(float(xgb_f1), 4),
        "feature_importances": {k: round(v, 4) for k, v in importances.items()},
        "class_distribution": y.value_counts().to_dict(),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
