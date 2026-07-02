"""
LiquidOrNot -- ML-Driven Bank Liquidity Risk Dashboard
=======================================================
An interactive Streamlit app that surfaces liquidity & solvency risk
across a portfolio of banks using a trained XGBoost/RandomForest
classifier, with SHAP-based explainability for individual predictions.

Run:
    streamlit run app.py
"""

import pickle
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import shap
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from pipeline import run_pipeline  # noqa: E402

st.set_page_config(
    page_title="LiquidOrNot | Bank Liquidity Risk Monitor",
    page_icon="🏦",
    layout="wide",
)

MODEL_PATH = "models/liquidor_model.pkl"
RISK_COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}


@st.cache_data
def load_data():
    return run_pipeline()


@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


def predict_risk(bundle, df):
    model = bundle["model"]
    le = bundle["label_encoder"]
    feature_cols = bundle["feature_cols"]
    preds = model.predict(df[feature_cols])
    proba = model.predict_proba(df[feature_cols])
    df = df.copy()
    df["predicted_risk"] = le.inverse_transform(preds)
    for i, cls in enumerate(le.classes_):
        df[f"prob_{cls}"] = proba[:, i]
    return df


def main():
    st.title("🏦 LiquidOrNot")
    st.caption(
        "ML-driven financial risk monitoring for bank liquidity & solvency. "
        "Flags institutions with potential liquidity coverage or "
        "loan-to-deposit stress before it becomes a headline."
    )

    df = load_data()
    bundle = load_model()
    df = predict_risk(bundle, df)

    # ---------------- Sidebar filters ----------------
    st.sidebar.header("Filters")
    quarters = sorted(df["quarter"].unique())
    selected_quarter = st.sidebar.selectbox(
        "Quarter", quarters, index=len(quarters) - 1
    )
    risk_filter = st.sidebar.multiselect(
        "Predicted risk level", ["Low", "Medium", "High"],
        default=["Low", "Medium", "High"],
    )
    search = st.sidebar.text_input("Search bank name")

    snap = df[df["quarter"] == selected_quarter]
    snap = snap[snap["predicted_risk"].isin(risk_filter)]
    if search:
        snap = snap[snap["bank_name"].str.contains(search, case=False)]

    # ---------------- Top-line KPIs ----------------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Institutions monitored", f"{df['bank_name'].nunique()}")
    c2.metric("Snapshot quarter", selected_quarter)
    high_risk_n = (snap["predicted_risk"] == "High").sum()
    c3.metric("High-risk institutions", high_risk_n)
    c4.metric("Model", f"{bundle['model_name']}")

    st.divider()

    # ---------------- Portfolio overview ----------------
    left, right = st.columns([2, 1])

    with left:
        st.subheader(f"Liquidity landscape — {selected_quarter}")
        fig = px.scatter(
            snap,
            x="LDR",
            y="LCR",
            color="predicted_risk",
            color_discrete_map=RISK_COLORS,
            size="total_assets_musd",
            hover_name="bank_name",
            hover_data={
                "LCR": ":.1f", "LDR": ":.1f",
                "tier1_capital_ratio": ":.1f", "npl_ratio": ":.2f",
                "total_assets_musd": ":.0f",
            },
            labels={"LDR": "Loan-to-Deposit Ratio (%)", "LCR": "Liquidity Coverage Ratio (%)"},
        )
        fig.add_hline(y=100, line_dash="dash", line_color="gray",
                       annotation_text="Basel III LCR minimum (100%)")
        fig.add_vline(x=90, line_dash="dash", line_color="gray",
                       annotation_text="LDR watch threshold (90%)")
        fig.update_layout(height=480)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Risk distribution")
        dist = snap["predicted_risk"].value_counts().reindex(
            ["Low", "Medium", "High"]
        ).fillna(0)
        fig2 = px.bar(
            x=dist.index, y=dist.values,
            color=dist.index, color_discrete_map=RISK_COLORS,
            labels={"x": "Risk tier", "y": "# institutions"},
        )
        fig2.update_layout(height=480, showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ---------------- Institution table ----------------
    st.subheader("Institution snapshot")
    display_cols = [
        "bank_name", "predicted_risk", "LCR", "LDR",
        "tier1_capital_ratio", "npl_ratio", "asset_coverage_ratio",
        "total_assets_musd",
    ]
    styled = snap[display_cols].sort_values("predicted_risk", ascending=False)
    st.dataframe(
        styled.rename(columns={
            "bank_name": "Bank",
            "predicted_risk": "Predicted Risk",
            "tier1_capital_ratio": "Tier 1 Capital Ratio (%)",
            "npl_ratio": "NPL Ratio (%)",
            "asset_coverage_ratio": "Asset/Liability Coverage",
            "total_assets_musd": "Total Assets ($M)",
        }),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    # ---------------- Explainability ----------------
    st.subheader("Explain a prediction")
    bank_options = sorted(snap["bank_name"].unique())
    if not bank_options:
        st.info("No institutions match the current filters.")
        return

    selected_bank = st.selectbox("Choose an institution", bank_options)
    row = snap[snap["bank_name"] == selected_bank].iloc[0]

    col_a, col_b = st.columns([1, 2])
    with col_a:
        badge_color = RISK_COLORS[row["predicted_risk"]]
        st.markdown(
            f"### {selected_bank}\n"
            f"**Predicted risk:** "
            f"<span style='color:{badge_color}; font-weight:700'>{row['predicted_risk']}</span>",
            unsafe_allow_html=True,
        )
        st.metric("LCR", f"{row['LCR']:.1f}%", help="Basel III minimum: 100%")
        st.metric("LDR", f"{row['LDR']:.1f}%")
        st.metric("Tier 1 Capital Ratio", f"{row['tier1_capital_ratio']:.1f}%")
        st.metric("NPL Ratio", f"{row['npl_ratio']:.2f}%")

    with col_b:
        model = bundle["model"]
        feature_cols = bundle["feature_cols"]
        explainer = load_explainer(model)
        x_row = row[feature_cols].to_frame().T.astype(float)
        shap_values = explainer.shap_values(x_row)

        le = bundle["label_encoder"]
        class_idx = list(le.classes_).index(row["predicted_risk"])

        if isinstance(shap_values, list):
            vals = shap_values[class_idx][0]
        else:
            vals = shap_values[0, :, class_idx] if shap_values.ndim == 3 else shap_values[0]

        contrib = pd.DataFrame({
            "feature": feature_cols,
            "impact": vals,
        }).sort_values("impact", key=abs, ascending=True).tail(8)

        fig3 = px.bar(
            contrib, x="impact", y="feature", orientation="h",
            color="impact", color_continuous_scale=["#2ecc71", "#e74c3c"],
            title=f"Top drivers of the '{row['predicted_risk']}' risk prediction",
        )
        fig3.update_layout(height=380, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)
        st.caption(
            "SHAP values show how much each feature pushed this bank's "
            "prediction toward its assigned risk tier (red = increases risk, "
            "green = decreases risk)."
        )

    st.divider()

    # ---------------- Trend over time ----------------
    st.subheader(f"{selected_bank}: liquidity trend")
    hist = df[df["bank_name"] == selected_bank].sort_values("quarter")
    fig4 = px.line(
        hist, x="quarter", y=["LCR", "LDR"], markers=True,
        labels={"value": "%", "quarter": "Quarter", "variable": "Metric"},
    )
    fig4.add_hline(y=100, line_dash="dot", line_color="gray")
    fig4.update_layout(height=350)
    st.plotly_chart(fig4, use_container_width=True)


if __name__ == "__main__":
    main()
