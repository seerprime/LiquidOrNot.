"""
pipeline.py
-----------
Core data pipeline for LiquidOrNot.

Takes raw public-filing-style financial statement data and:
  1. Cleans it (dedupes, imputes missing values, sorts).
  2. Computes key regulatory liquidity & solvency indicators:
       - Liquidity Coverage Ratio (LCR) = HQLA / Net Cash Outflows (30d)
       - Loan-to-Deposit Ratio (LDR)    = Total Loans / Total Deposits
       - Tier 1 Capital Ratio           = Tier 1 Capital / Risk Weighted Assets
       - NPL Ratio                      = Non-Performing Loans / Total Loans
       - Liability Coverage             = Total Assets / Total Liabilities
  3. Derives a rule-based liquidity risk label used as ground truth
     for supervised model training (regulatory thresholds are public
     knowledge, e.g. Basel III requires LCR >= 100%).

This module has no side effects beyond reading/writing the files it's
told to -- it's imported by both train_model.py and app.py.
"""

import numpy as np
import pandas as pd

RAW_PATH = "data/bank_financials_raw.csv"
PROCESSED_PATH = "data/bank_financials_processed.csv"


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # drop exact duplicate filings
    df = df.drop_duplicates(subset=["bank_name", "quarter"], keep="first")

    # impute missing numeric fields with the per-bank median, falling
    # back to the column-wide median if a bank has no other values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df.groupby("bank_name")[col].transform(
            lambda s: s.fillna(s.median())
        )
        df[col] = df[col].fillna(df[col].median())

    df = df.sort_values(["bank_name", "quarter"]).reset_index(drop=True)
    return df


def compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["LCR"] = (df["hqla_musd"] / df["net_cash_outflows_30d_musd"]) * 100
    df["LDR"] = (df["total_loans_musd"] / df["total_deposits_musd"]) * 100
    df["tier1_capital_ratio"] = (
        df["tier1_capital_musd"] / df["risk_weighted_assets_musd"]
    ) * 100
    df["npl_ratio"] = (
        df["non_performing_loans_musd"] / df["total_loans_musd"]
    ) * 100
    df["asset_coverage_ratio"] = (
        df["total_assets_musd"] / df["total_liabilities_musd"]
    )

    for col in ["LCR", "LDR", "tier1_capital_ratio", "npl_ratio", "asset_coverage_ratio"]:
        df[col] = df[col].round(2)

    return df


def label_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based ground-truth labeling using public regulatory
    thresholds (Basel III LCR >= 100%, common supervisory LDR/NPL/
    capital benchmarks). A weighted score maps to three risk tiers,
    which is what the ML models are trained to predict directly from
    raw financials -- so the dashboard can flag risk even faster than
    computing every ratio by hand.
    """
    df = df.copy()
    score = np.zeros(len(df))

    # LCR: below 100% is a regulatory breach
    score += np.where(df["LCR"] < 100, 2, 0)
    score += np.where((df["LCR"] >= 100) & (df["LCR"] < 120), 1, 0)

    # LDR: above 90% signals over-extension of deposits into loans
    score += np.where(df["LDR"] > 100, 2, 0)
    score += np.where((df["LDR"] > 90) & (df["LDR"] <= 100), 1, 0)

    # Tier 1 capital ratio: below 8% is close to regulatory minimums
    score += np.where(df["tier1_capital_ratio"] < 8, 2, 0)
    score += np.where(
        (df["tier1_capital_ratio"] >= 8) & (df["tier1_capital_ratio"] < 10), 1, 0
    )

    # NPL ratio: asset quality deterioration
    score += np.where(df["npl_ratio"] > 2.5, 2, 0)
    score += np.where((df["npl_ratio"] > 1.2) & (df["npl_ratio"] <= 2.5), 1, 0)

    df["risk_score_raw"] = score

    def to_label(s):
        if s >= 5:
            return "High"
        elif s >= 2:
            return "Medium"
        return "Low"

    df["risk_label"] = df["risk_score_raw"].apply(to_label)
    return df


def run_pipeline(raw_path: str = RAW_PATH, out_path: str = PROCESSED_PATH) -> pd.DataFrame:
    df = load_raw(raw_path)
    df = clean(df)
    df = compute_metrics(df)
    df = label_risk(df)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    result = run_pipeline()
    print(f"Processed {len(result)} bank-quarter records -> {PROCESSED_PATH}")
    print(result["risk_label"].value_counts())
