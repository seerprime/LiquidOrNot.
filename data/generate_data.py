"""
generate_data.py
-----------------
Generates a realistic synthetic dataset of quarterly bank financial
statement line-items, modeled on the kind of figures found in public
filings (FDIC Call Reports / 10-Q disclosures):

    - Total Assets, Total Liabilities, Total Deposits
    - High Quality Liquid Assets (HQLA)
    - Net Cash Outflows (30-day stress scenario)
    - Total Loans, Total Deposits
    - Tier 1 Capital, Risk Weighted Assets
    - Non-performing loans

These are combined into a single `bank_financials_raw.csv` file that
mimics the raw, messy shape of real public filings (mixed units,
occasional missing fields, a few duplicate rows) so the pipeline has
real cleaning work to do.

Run:
    python generate_data.py
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

BANK_NAMES = [
    "Meridian National Bank", "Harborview Trust", "Cascade Federal Bank",
    "Summit Community Bank", "Union Prairie Bank", "Coastal Reserve Bank",
    "Redstone Savings Bank", "Bluepoint National Bank", "Ironwood Trust",
    "Lakeshore Federal Bank", "Granite Peak Bank", "Silverline Trust Co",
    "Northgate Community Bank", "Pinehaven Bank", "Vantage Point Bank",
    "Cedarbrook National Bank", "Riverside Mutual Bank", "Highland Trust",
    "Stonebridge Federal Bank", "Amber Valley Bank", "Westfield Trust",
    "Copperfield National Bank", "Emberline Bank", "Fairhaven Savings",
    "Brightwater Trust", "Oakridge Federal Bank", "Sundance Community Bank",
    "Wavecrest Bank", "Timberline National Bank", "Clearwater Trust",
    "Foxglove Federal Bank", "Elmwood Community Bank", "Marlowe Trust",
    "Driftwood National Bank", "Hollowbrook Bank", "Windermere Trust",
    "Sagebrush Federal Bank", "Thistledown Bank", "Barrow Point Trust",
    "Millbrook National Bank",
]

QUARTERS = ["2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3"]


def make_bank_profile(name):
    """Assign each bank an underlying 'health' archetype that drives
    correlated financial characteristics -- this is what the model
    will later have to learn to detect."""
    archetype = RNG.choice(
        ["strong", "average", "stressed", "weak"], p=[0.25, 0.40, 0.20, 0.15]
    )
    size = np.exp(RNG.normal(9.5, 1.3))  # total assets in $M, log-normal
    return archetype, size


def generate_quarter_row(bank, quarter, archetype, base_assets):
    # asset base drifts slightly each quarter
    assets = base_assets * (1 + RNG.normal(0, 0.03))

    if archetype == "strong":
        hqla_ratio = RNG.uniform(0.22, 0.32)
        outflow_ratio = RNG.uniform(0.10, 0.16)
        loan_ratio = RNG.uniform(0.55, 0.68)
        deposit_ratio = RNG.uniform(0.78, 0.90)
        tier1_ratio = RNG.uniform(0.11, 0.15)
        npl_ratio = RNG.uniform(0.002, 0.008)
    elif archetype == "average":
        hqla_ratio = RNG.uniform(0.14, 0.22)
        outflow_ratio = RNG.uniform(0.13, 0.19)
        loan_ratio = RNG.uniform(0.65, 0.78)
        deposit_ratio = RNG.uniform(0.68, 0.80)
        tier1_ratio = RNG.uniform(0.09, 0.12)
        npl_ratio = RNG.uniform(0.006, 0.015)
    elif archetype == "stressed":
        hqla_ratio = RNG.uniform(0.08, 0.14)
        outflow_ratio = RNG.uniform(0.17, 0.24)
        loan_ratio = RNG.uniform(0.75, 0.88)
        deposit_ratio = RNG.uniform(0.55, 0.68)
        tier1_ratio = RNG.uniform(0.07, 0.095)
        npl_ratio = RNG.uniform(0.014, 0.028)
    else:  # weak
        hqla_ratio = RNG.uniform(0.03, 0.09)
        outflow_ratio = RNG.uniform(0.20, 0.30)
        loan_ratio = RNG.uniform(0.85, 0.98)
        deposit_ratio = RNG.uniform(0.40, 0.58)
        tier1_ratio = RNG.uniform(0.045, 0.075)
        npl_ratio = RNG.uniform(0.025, 0.05)

    hqla = assets * hqla_ratio
    net_cash_outflows = assets * outflow_ratio
    total_loans = assets * loan_ratio
    total_deposits = assets * deposit_ratio
    tier1_capital = assets * tier1_ratio
    risk_weighted_assets = assets * RNG.uniform(0.55, 0.75)
    non_performing_loans = total_loans * npl_ratio
    total_liabilities = assets * RNG.uniform(0.86, 0.94)

    row = {
        "bank_name": bank,
        "quarter": quarter,
        "total_assets_musd": round(assets, 2),
        "total_liabilities_musd": round(total_liabilities, 2),
        "total_deposits_musd": round(total_deposits, 2),
        "hqla_musd": round(hqla, 2),
        "net_cash_outflows_30d_musd": round(net_cash_outflows, 2),
        "total_loans_musd": round(total_loans, 2),
        "tier1_capital_musd": round(tier1_capital, 2),
        "risk_weighted_assets_musd": round(risk_weighted_assets, 2),
        "non_performing_loans_musd": round(non_performing_loans, 2),
    }
    return row


def main():
    rows = []
    for bank in BANK_NAMES:
        archetype, base_assets = make_bank_profile(bank)
        for q in QUARTERS:
            rows.append(generate_quarter_row(bank, q, archetype, base_assets))

    df = pd.DataFrame(rows)

    # --- inject realistic messiness, like real scraped public filings ---
    # 1. a handful of missing values
    for col in ["hqla_musd", "net_cash_outflows_30d_musd", "non_performing_loans_musd"]:
        missing_idx = RNG.choice(df.index, size=max(1, len(df) // 40), replace=False)
        df.loc[missing_idx, col] = np.nan

    # 2. a few duplicate rows (common when scraping/re-filing corrections)
    dupes = df.sample(n=5, random_state=1)
    df = pd.concat([df, dupes], ignore_index=True)

    # 3. shuffle rows like an unsorted raw export
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)

    df.to_csv("data/bank_financials_raw.csv", index=False)
    print(f"Wrote data/bank_financials_raw.csv with {len(df)} rows "
          f"({df['bank_name'].nunique()} banks x {len(QUARTERS)} quarters + noise).")


if __name__ == "__main__":
    main()
