import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

os.makedirs("data/results", exist_ok=True)
COMS = ["gold", "wti", "copper"]
CURS = ["aud", "zar", "jpy"]

# 1. Load data and turn prices into daily log returns
df = pd.read_csv("data/clean/master_market_data.csv", parse_dates=["Date"]).sort_values("Date")
prices = COMS + CURS + ["dxy", "sp500"]
df[prices] = df[prices].where(df[prices] > 0)
df[prices] = np.log(df[prices] / df[prices].shift(1))

vol = df[CURS].rolling(30, min_periods=25).std().add_suffix("_vol")
df = df.join(vol)

# 2. Mark stress days: 1 = stress, 0 = calm, NaN = no data
fsi, sp = df["ofr_fsi"], df["sp500"]
df["extreme_stress"] = (fsi > fsi.quantile(0.95)).astype(int).where(fsi.notna())
df["sp500_stress"] = (sp <= sp.quantile(0.05)).astype(int).where(sp.notna())

# Save stress_days.csv for 07_visualizations.py and 08_dashboard.py
df[["Date", "ofr_fsi", "extreme_stress", "sp500_stress"]].dropna(subset=["ofr_fsi"]).to_csv(
    "data/results/stress_days.csv", index=False
)

# 3. Compare calm vs stress, for both definitions
for flag, prefix in [("extreme_stress", ""), ("sp500_stress", "sp500_")]:
    path = f"data/results/{prefix}"
    calm, stress = df[df[flag] == 0], df[df[flag] == 1]

    # Returns
    pd.DataFrame({
        "calm_mean": calm[COMS + CURS].mean(), "stress_mean": stress[COMS + CURS].mean(),
        "calm_std": calm[COMS + CURS].std(), "stress_std": stress[COMS + CURS].std(),
    }).to_csv(path + "returns_compare.csv")

    # Volatility
    pd.DataFrame({
        "calm_vol_30d": calm[vol.columns].mean(), "stress_vol_30d": stress[vol.columns].mean(),
    }).to_csv(path + "volatility_compare.csv")

    # Correlations
    pd.DataFrame({
        "calm_corr": calm[COMS + CURS].corr().loc[COMS, CURS].stack(),
        "stress_corr": stress[COMS + CURS].corr().loc[COMS, CURS].stack(),
    }).to_csv(path + "correlation_compare.csv")

    # Regressions (DXY as control)
    results = []
    for com in COMS:
        for cur in CURS:
            m = smf.ols(f"{cur} ~ {com} * {flag} + dxy", data=df).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
            term = f"{com}:{flag}"
            ci_low, ci_high = m.conf_int().loc[term]
            results.append({
                "commodity": com,
                "currency": cur,
                "beta_commodity": m.params[com],
                "delta_interaction": m.params[term],
                "p_value_delta": m.pvalues[term],
                "ci_low": ci_low,
                "ci_high": ci_high,
            })
    pd.DataFrame(results).to_csv(path + "interaction_regressions.csv", index=False)

print("Done!")