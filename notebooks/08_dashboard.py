import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Market Stress Dashboard", layout="wide")
st.title("Commodities, Currencies & Market Stress")

cum_ret = pd.read_csv("data/clean/market_cumulative_returns.csv", parse_dates=["Date"])
drawdowns = pd.read_csv("data/clean/market_drawdowns.csv", parse_dates=["Date"])
vol = pd.read_csv("data/clean/market_volatility.csv", parse_dates=["Date"])
roll_corr = pd.read_csv("data/clean/rolling_correlations_60d.csv", parse_dates=["Date"])
stress_df = pd.read_csv("data/results/stress_days.csv", parse_dates=["Date"])
corr_df = pd.read_csv("data/results/correlation_compare.csv")
reg_df = pd.read_csv("data/results/interaction_regressions.csv")
sp_reg_df = pd.read_csv("data/results/sp500_interaction_regressions.csv")

com = st.sidebar.selectbox("Commodity", ["gold", "wti", "copper"], format_func=str.upper)
cur = st.sidebar.selectbox("Currency", ["aud", "zar", "jpy"], format_func=str.upper)

c_row = corr_df.query("commodity == @com and currency == @cur").iloc[0]
r_row = reg_df.query("commodity == @com and currency == @cur").iloc[0]
s_row = sp_reg_df.query("commodity == @com and currency == @cur").iloc[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Calm Correlation", f"{c_row['calm_corr']:.2f}")
m2.metric("Stress Correlation (FSI)", f"{c_row['stress_corr']:.2f}", f"{c_row['corr_change']:+.2f}")
m3.metric("OFR FSI Interaction δ", f"{r_row['delta_interaction']:.4f} (p={r_row['p_value_delta']:.3f})")
m4.metric("S&P 500 Stress δ", f"{s_row['delta_interaction']:.4f} (p={s_row['p_value_delta']:.3f})")

c1, c2 = st.columns(2)
c1.plotly_chart(px.line(cum_ret, x="Date", y=[com, cur, "sp500", "dxy"], title="Cumulative Returns"), use_container_width=True)
c2.plotly_chart(px.line(drawdowns, x="Date", y=[com, cur, "sp500", "dxy"], title="Drawdowns From Peak"), use_container_width=True)

c3, c4 = st.columns(2)
c3.plotly_chart(px.line(roll_corr, x="Date", y=f"{com}_{cur}_corr_60d", title="60-Day Rolling Correlation"), use_container_width=True)
c4.plotly_chart(px.line(stress_df, x="Date", y="ofr_fsi", title="OFR Financial Stress Index"), use_container_width=True)

t1, t2 = st.columns(2)
with t1:
    st.subheader("Systemic Stress (OFR FSI + DXY Control)")
    st.dataframe(reg_df.round(4), use_container_width=True)
with t2:
    st.subheader("Equity Stress (S&P 500 + DXY Control)")
    st.dataframe(sp_reg_df.round(4), use_container_width=True)