from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Group 17: World Financial Markets", layout="wide")
st.title("Group 17: Commodities, Currencies & Market Stress (2007–2025)")

ROOT = Path(__file__).resolve().parent.parent
CLEAN = ROOT / "data" / "clean"
RESULTS = ROOT / "data" / "results"


def load_csv(path, index_col=None):
    df = pd.read_csv(path, index_col=index_col)
    if index_col is None and "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date")
    return df


cum_ret = load_csv(CLEAN / "market_cumulative_returns.csv")
drawdowns = load_csv(CLEAN / "market_drawdowns.csv")
vol = load_csv(CLEAN / "market_volatility.csv")
roll_corr = load_csv(CLEAN / "rolling_correlations_60d.csv")
master = load_csv(CLEAN / "master_market_data.csv")
returns = load_csv(CLEAN / "market_returns.csv")

corr_df = load_csv(RESULTS / "correlation_compare.csv", index_col=[0, 1])
reg_df = load_csv(RESULTS / "interaction_regressions.csv")
sp_reg_df = load_csv(RESULTS / "sp500_interaction_regressions.csv")

# Sidebar selections
com = st.sidebar.selectbox("Commodity", ["gold", "wti", "copper"], format_func=str.upper)
cur = st.sidebar.selectbox("Currency", ["aud", "zar", "jpy"], format_func=str.upper)
stress_type = st.sidebar.radio("Stress Line on Dual Chart", ["OFR FSI", "S&P 500"])

# Top metric cards
c_row = corr_df.loc[(com, cur)]
r_row = reg_df.query("commodity == @com and currency == @cur").iloc[0]
s_row = sp_reg_df.query("commodity == @com and currency == @cur").iloc[0]
change = c_row["stress_corr"] - c_row["calm_corr"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Calm Correlation", f"{c_row['calm_corr']:.2f}")
m2.metric("Stress Correlation (FSI)", f"{c_row['stress_corr']:.2f}", f"{change:+.2f}")
m3.metric("OFR FSI Interaction δ", f"{r_row['delta_interaction']:.4f}", f"p = {r_row['p_value_delta']:.3f}")
m4.metric("S&P 500 Stress δ", f"{s_row['delta_interaction']:.4f}", f"p = {s_row['p_value_delta']:.3f}")


def show_line(col_box, df, y, title):
    cols = [y] if isinstance(y, str) else [c for c in y if c in df.columns]
    if cols:
        col_box.plotly_chart(px.line(df, x="Date", y=cols, title=title), use_container_width=True)


# 2x2 chart grid
c1, c2 = st.columns(2)
show_line(c1, cum_ret, [com, cur, "sp500", "dxy"], "Cumulative Returns")
show_line(c2, drawdowns, [com, cur, "dxy"], "Drawdowns From Peak")

c3, c4 = st.columns(2)
pair_col = f"{com}_{cur}_corr_60d"
if pair_col in roll_corr.columns:
    show_line(c3, roll_corr, pair_col, "60-Day Rolling Correlation")
else:
    c3.info(f"No 60-day rolling correlation for {com.upper()} and {cur.upper()}.")

if "ofr_fsi" in master.columns:
    show_line(c4, master, "ofr_fsi", "OFR Financial Stress Index (95th Pct = 7.7575)")

# Dual-axis chart: 30-day currency volatility + active stress indicator
vol_col = f"{cur}_vol_30d"
vol_name = f"{cur.upper()} 30-Day Volatility"
vol_color = "royalblue"

if stress_type == "OFR FSI" and "ofr_fsi" in master.columns:
    stress_df = master
    stress_col = "ofr_fsi"
    stress_name = "OFR FSI"
    stress_color = "crimson"
else:
    stress_df = returns
    stress_col = "sp500"
    stress_name = "S&P 500 Return"
    stress_color = "darkorange"

st.subheader(f"{vol_name} vs. {stress_name}")
fig = go.Figure()
if vol_col in vol.columns:
    fig.add_trace(go.Scatter(x=vol["Date"], y=vol[vol_col], name=vol_name, line=dict(color=vol_color), yaxis="y1"))
if stress_col in stress_df.columns:
    fig.add_trace(go.Scatter(x=stress_df["Date"], y=stress_df[stress_col], name=stress_name, line=dict(color=stress_color), yaxis="y2"))

fig.update_layout(
    xaxis_title="Date",
    yaxis=dict(title=vol_name, title_font=dict(color=vol_color), tickfont=dict(color=vol_color)),
    yaxis2=dict(title=stress_name, title_font=dict(color=stress_color), tickfont=dict(color=stress_color), overlaying="y", side="right", showgrid=False),
)
st.plotly_chart(fig, use_container_width=True)

# Regression tables
t1, t2 = st.columns(2)
with t1:
    st.subheader("Systemic Stress (OFR FSI + DXY Control)")
    st.dataframe(reg_df.round(4), use_container_width=True)
with t2:
    st.subheader("Equity Stress (S&P 500 + DXY Control)")
    st.dataframe(sp_reg_df.round(4), use_container_width=True)