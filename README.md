# 🏦 LiquidOrNot

**ML-driven financial risk monitoring platform** that analyzes bank liquidity
metrics and flags institutions with potential solvency concerns — before
they become headlines.

Built with **Python, Pandas, Scikit-learn, XGBoost, and Streamlit**.

![risk-tiers](https://img.shields.io/badge/risk_tiers-Low%20%7C%20Medium%20%7C%20High-informational)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

---

## What it does

LiquidOrNot ingests bank financial statement data, computes core
regulatory liquidity indicators, and uses a trained classifier to
predict each institution's liquidity risk tier — with SHAP-based
explanations for *why* it made that call.

- **Data pipeline (Python + Pandas):** cleans raw filings (dedup,
  missing-value imputation) and computes:
  - **Liquidity Coverage Ratio (LCR)** — HQLA ÷ 30-day net cash outflows
    (Basel III requires ≥ 100%)
  - **Loan-to-Deposit Ratio (LDR)** — total loans ÷ total deposits
  - Tier 1 Capital Ratio, Non-Performing Loan (NPL) Ratio, Asset/Liability
    Coverage
- **Predictive models (Scikit-learn + XGBoost):** RandomForest and
  XGBoost classifiers are trained on 14 financial features to predict a
  3-tier risk label (Low / Medium / High). The better model (by macro F1)
  is auto-selected and persisted.
- **Interactive dashboard (Streamlit):** portfolio-wide risk map,
  sortable institution table, per-bank SHAP explainability, and
  quarter-over-quarter liquidity trend lines.

## Screenshots

**Portfolio risk map** — LCR vs LDR, sized by total assets, colored by
predicted risk tier, with Basel III reference lines.

**Per-institution explainability** — SHAP waterfall showing which
financial metrics pushed a specific bank into its risk tier.

*(Run the app locally to see these live — see Quickstart below.)*

## Model performance

Trained on 240 bank-quarter records (40 synthetic institutions × 6
quarters), 180 train / 60 test, stratified split:

| Model | Macro F1 |
|---|---|
| Random Forest | 0.888 |
| **XGBoost (selected)** | **0.920** |

Top predictive features (by importance): **LCR** (45%), **LDR** (18%),
**NPL ratio** (8%) — confirming the model has learned to weight the same
regulatory signals human analysts rely on.

## Data note

This repo ships with a **synthetic dataset** (`data/generate_data.py`)
that mimics the structure and statistical relationships of real public
bank filings (FDIC Call Reports / 10-Q disclosures), including realistic
messiness (missing fields, duplicate rows, mixed formatting) so the
pipeline has real cleaning work to do. Swap in real filings by matching
the column schema in `data/bank_financials_raw.csv` — no other code
changes required.

## Project structure

```
LiquidOrNot/
├── app.py                      # Streamlit dashboard
├── data/
│   ├── generate_data.py        # synthetic financial data generator
│   ├── bank_financials_raw.csv         # raw (generated)
│   └── bank_financials_processed.csv   # cleaned + metrics (generated)
├── src/
│   ├── pipeline.py              # cleaning, ratio computation, risk labeling
│   └── train_model.py           # trains RF + XGBoost, saves best model
├── models/
│   ├── liquidor_model.pkl       # trained model bundle (generated)
│   └── metrics.json             # evaluation metrics (generated)
├── requirements.txt
└── README.md
```

## Quickstart

```bash
git clone https://github.com/<your-username>/LiquidOrNot.git
cd LiquidOrNot
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt

# 1. Generate the synthetic dataset
python data/generate_data.py

# 2. Run the pipeline + train the model
python src/train_model.py

# 3. Launch the dashboard
streamlit run app.py
```

Then open the URL Streamlit prints (typically `http://localhost:8501`).

## How the risk label is generated

For training, ground-truth risk tiers are derived from a transparent,
rule-based scoring system built on public regulatory thresholds (e.g.
Basel III LCR ≥ 100%, common supervisory LDR/NPL/capital benchmarks —
see `label_risk()` in `src/pipeline.py`). The ML models then learn to
predict this label **directly from raw financial statement fields**,
so the dashboard can score a bank's risk instantly without recomputing
every ratio by hand — and the SHAP explanations show that the model
converges on the same signals (LCR, LDR) that the rules were built on.

## Roadmap ideas

- Swap in live data via the FDIC BankFind Suite / SEC EDGAR APIs
- Add time-series forecasting (e.g. LCR trend projection) with
  Prophet or a simple LSTM
- Alerting (email/Slack) when an institution crosses into High risk
- Model monitoring for drift as new quarterly filings arrive

## License

MIT — see [LICENSE](LICENSE).
