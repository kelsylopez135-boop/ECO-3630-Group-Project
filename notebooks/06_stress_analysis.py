import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

OUT = "data/results"
os.makedirs(OUT, exist_ok=True)

COMS = ["gold", "wti", "copper"]
CURS = ["aud", "zar", "jpy"]

# 1. Load master dataset & compute daily log returns + 30d volatility in one place
df = pd.read_csv("data/clean/master_market_data.csv", parse_dates=["Date"]).sort_values("Date")
for col in COMS + CURS + ["dxy", "sp500"]:
    df[col] = np.log(df[col] / df[col].shift(1))
for cur in CURS:
    df[f"{cur}_vol_30d"] = df[cur].rolling(30, min_periods=25).std()

# 2. Define both stress flags (OFR FSI top 5% & S&P 500 bottom 5%)
df["extreme_stress"] = (df["ofr_fsi"] > df["ofr_fsi"].quantile(0.95)).astype(int)
df["sp500_stress"] = (df["sp500"] <= df["sp500"].quantile(0.05)).astype(int)
calm, stress = df[df["extreme_stress"] == 0], df[df["extreme_stress"] == 1]

# 3. Save summary comparisons
pd.DataFrame([
    {"asset": a, "calm_mean": calm[a].mean(), "stress_mean": stress[a].mean(),
     "mean_diff": stress[a].mean() - calm[a].mean(), "calm_std": calm[a].std(), "stress_std": stress[a].std()}
    for a in COMS + CURS
]).to_csv(f"{OUT}/returns_compare.csv", index=False)

pd.DataFrame([
    {"currency": c, "calm_vol_30d": calm[f"{c}_vol_30d"].mean(), "stress_vol_30d": stress[f"{c}_vol_30d"].mean(),
     "vol_diff": stress[f"{c}_vol_30d"].mean() - calm[f"{c}_vol_30d"].mean()}
    for c in CURS
]).to_csv(f"{OUT}/volatility_compare.csv", index=False)

pd.DataFrame([
    {"commodity": com, "currency": cur, "calm_corr": calm[com].corr(calm[cur]),
     "stress_corr": stress[com].corr(stress[cur]), "corr_change": stress[com].corr(stress[cur]) - calm[com].corr(calm[cur])}
    for com in COMS for cur in CURS
]).to_csv(f"{OUT}/correlation_compare.csv", index=False)

# 4. Run interaction regressions (with DXY control) for both OFR FSI and S&P 500
def fit_stress(stress_col):
    rows = []
    for com in COMS:
        for cur in CURS:
            m = smf.ols(f"{cur} ~ {com} * {stress_col} + dxy", data=df).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            term = f"{com}:{stress_col}"
            ci_low, ci_high = m.conf_int().loc[term]
            rows.append({
                "commodity": com, "currency": cur, "n_obs": int(m.nobs),
                "beta_commodity": m.params[com], "delta_interaction": m.params[term],
                "p_value_delta": m.pvalues[term], "ci_low": ci_low, "ci_high": ci_high,
                "beta_dxy": m.params["dxy"], "r_squared": m.rsquared,
            })
    return pd.DataFrame(rows)

fit_stress("ofr_fsi").to_csv(f"{OUT}/interaction_regressions.csv", index=False)
fit_stress("sp500_stress").to_csv(f"{OUT}/sp500_interaction_regressions.csv", index=False)
df[["Date", "ofr_fsi", "extreme_stress", "sp500_stress"]].dropna(subset=["ofr_fsi"]).to_csv(f"{OUT}/stress_days.csv", index=False)

print("Done! Saved all results to", OUT)