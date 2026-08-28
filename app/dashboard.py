"""Deliverable D5 — planning dashboard for the NorthBay ops team.

Run: streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="FORESIGHT — NorthBay Living", layout="wide")


@st.cache_data
def load_data():
    weekly = pd.read_parquet(ROOT / "data" / "processed" / "analysis_ready.parquet")
    weekly["week_start"] = weekly["date"] - pd.to_timedelta(weekly["date"].dt.weekday, unit="D")
    weekly_agg = weekly.groupby(["sku_id", "week_start"])["units_sold"].sum().reset_index()

    forecast = pd.read_csv(ROOT / "data" / "processed" / "forecast_latest.csv", parse_dates=["forecast_week"])
    risk = pd.read_csv(ROOT / "data" / "processed" / "risk_scores.csv")
    return weekly_agg, forecast, risk


QUADRANT_COLORS = {
    "Reorder Now": "#d1495b",
    "Watch / Volatile": "#edae49",
    "Markdown / Clear": "#66a3d2",
    "Healthy": "#2e8b57",
}


def main():
    st.title("Project FORESIGHT — Demand & Inventory Planning")
    st.caption("NorthBay Living · updated from the latest pipeline run")

    with st.spinner("Loading data..."):
        try:
            weekly_agg, forecast, risk = load_data()
        except FileNotFoundError:
            st.error(
                "No processed data found yet. Run `python -m src.pipeline` and the "
                "modelling notebooks (02, 03, 04) first, then reload this page."
            )
            st.stop()

    categories = sorted(risk["category"].dropna().unique())
    st.sidebar.header("Filters")
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)

    filtered_risk = risk[risk["category"].isin(selected_categories)] if selected_categories else risk.iloc[0:0]

    sku_options = sorted(filtered_risk["sku_id"].unique())
    if not sku_options:
        st.warning("No SKUs match the selected filters. Pick at least one category from the sidebar.")
        st.stop()

    selected_sku = st.sidebar.selectbox("SKU (for the forecast chart below)", sku_options)

    st.subheader("Portfolio snapshot")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SKUs in view", len(filtered_risk))
    c2.metric("Reorder now", (filtered_risk["quadrant"] == "Reorder Now").sum())
    c3.metric("Markdown / clear", (filtered_risk["quadrant"] == "Markdown / Clear").sum())
    c4.metric("Revenue at risk (₹)", f"{filtered_risk['revenue_at_risk'].sum():,.0f}")

    st.subheader("Stockout vs. overstock — every SKU in view")
    fig = px.scatter(
        filtered_risk,
        x="overstock_risk", y="stockout_risk",
        size="rupee_at_stake", color="quadrant",
        color_discrete_map=QUADRANT_COLORS,
        hover_data=["sku_id", "category", "on_hand_units", "revenue_at_risk", "capital_locked"],
        labels={"overstock_risk": "Overstock risk", "stockout_risk": "Stockout risk"},
    )
    fig.add_vline(x=0.5, line_dash="dash", line_color="gray")
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
    fig.update_xaxes(range=[-0.02, 1.02])
    fig.update_yaxes(range=[-0.02, 1.02])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Forecast vs. actual — {selected_sku}")
    hist = weekly_agg[weekly_agg["sku_id"] == selected_sku].sort_values("week_start")
    fc = forecast[forecast["sku_id"] == selected_sku].sort_values("forecast_week")

    if hist.empty:
        st.info("No sales history for this SKU yet.")
    else:
        line = go.Figure()
        line.add_scatter(x=hist["week_start"], y=hist["units_sold"], mode="lines", name="Actual")
        if not fc.empty:
            line.add_scatter(x=fc["forecast_week"], y=fc["forecast_units"], mode="lines+markers",
                              name="Forecast", line=dict(dash="dash"))
        line.update_layout(xaxis_title="Week", yaxis_title="Units sold")
        st.plotly_chart(line, use_container_width=True)

    sku_risk = filtered_risk[filtered_risk["sku_id"] == selected_sku]
    if not sku_risk.empty:
        r = sku_risk.iloc[0]
        st.info(
            f"**{r['quadrant']}** — {r['recommended_action']} "
            f"(stockout risk {r['stockout_risk']:.0%}, overstock risk {r['overstock_risk']:.0%}, "
            f"₹{r['rupee_at_stake']:,.0f} at stake)"
        )

    st.subheader("Prioritised action list")
    tab1, tab2 = st.tabs(["Reorder now", "Markdown / clear"])
    cols = ["sku_id", "category", "on_hand_units", "on_order_units", "forecast_demand_lead_time", "revenue_at_risk"]
    with tab1:
        reorder = filtered_risk[filtered_risk["quadrant"] == "Reorder Now"].sort_values("revenue_at_risk", ascending=False)
        if reorder.empty:
            st.write("Nothing needs reordering right now.")
        else:
            st.dataframe(reorder[cols], use_container_width=True, hide_index=True)

    with tab2:
        markdown_cols = ["sku_id", "category", "on_hand_units", "forecast_demand_horizon", "capital_locked"]
        markdown = filtered_risk[filtered_risk["quadrant"] == "Markdown / Clear"].sort_values("capital_locked", ascending=False)
        if markdown.empty:
            st.write("No overstocked SKUs right now.")
        else:
            st.dataframe(markdown[markdown_cols], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
