from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Group 17: Commodities, Currencies & Stress", layout="wide")
st.title("Commodities, Currencies & Market Stress (2007–2025)")

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "data" / "results"


@st.cache_data
def load_csv(path, index_col=None):
    df = pd.read_csv(path, index_col=index_col)
    if index_col is None and "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date")
    return df


roll_corr = load_csv(CLEAN / "rolling_correlations_60d.csv")
fsi_corr = load_csv(RESULTS / "correlation_compare.csv", index_col=[0, 1])
sp_corr = load_csv(RESULTS / "sp500_correlation_compare.csv", index_col=[0, 1])
fsi_reg = load_csv(RESULTS / "interaction_regressions.csv")
sp_reg = load_csv(RESULTS / "sp500_interaction_regressions.csv")

#  Sidebar Controls
com = st.sidebar.selectbox("Commodity", ["gold", "wti", "copper"], format_func=str.upper)
cur = st.sidebar.selectbox("Currency", ["aud", "zar", "jpy"], format_func=str.upper)
stress_mode = st.sidebar.radio("Stress Definition", ["OFR FSI (Top 5%)", "S&P 500 (Bottom 5%)"])

# Pick active regime tables based on sidebar toggle
is_fsi = stress_mode.startswith("OFR")
active_corr = fsi_corr if is_fsi else sp_corr
active_reg = fsi_reg if is_fsi else sp_reg

c_row = active_corr.loc[(com, cur)]
r_row = active_reg.query("commodity == @com and currency == @cur").iloc[0]
corr_shift = c_row["stress_corr"] - c_row["calm_corr"]

# The Headline boxes
m1, m2, m3, m4 = st.columns(4)
m1.metric("Calm Correlation", f"{c_row['calm_corr']:.2f}")
m2.metric("Stress Correlation", f"{c_row['stress_corr']:.2f}", f"{corr_shift:+.2f} vs. calm")
m3.metric("Baseline Slope (β)", f"{r_row['beta_commodity']:.4f}")
m4.metric("Stress Shift (δ)", f"{r_row['delta_interaction']:.4f}", f"p = {r_row['p_value_delta']:.3f}")

st.divider()

# Single Main Chart: 60-Day Rolling Correlation
pair_col = f"{com}_{cur}_corr_60d"
fig = px.line(
    roll_corr,
    x="Date",
    y=pair_col,
    title=f"{com.upper()} vs. {cur.upper()} — 60-Day Rolling Correlation",
    labels={pair_col: "Correlation", "Date": ""},
)
fig.add_hline(y=0, line_dash="dash", line_color="gray")
fig.update_yaxes(range=[-1, 1])
st.plotly_chart(fig, use_container_width=True)

# 4. Focused Regression Summary (Selected Pair First, Full Table added to bottom)
st.subheader(f"Regression Results: {com.upper()} → {cur.upper()} (Controlling for DXY)")

fsi_pair = fsi_reg.query("commodity == @com and currency == @cur").assign(Stress_Type="OFR FSI")
sp_pair = sp_reg.query("commodity == @com and currency == @cur").assign(Stress_Type="S&P 500")
pair_summary = pd.concat([fsi_pair, sp_pair], ignore_index=True)[
    ["Stress_Type", "beta_commodity", "delta_interaction", "p_value_delta", "ci_low", "ci_high"]
]
st.dataframe(pair_summary.round(4), use_container_width=True, hide_index=True)

with st.expander("View all 9 commodity–currency pairs"):
    st.dataframe(active_reg.round(4), use_container_width=True, hide_index=True)