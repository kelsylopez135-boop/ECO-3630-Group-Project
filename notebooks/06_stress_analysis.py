import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

os.makedirs("data/results", exist_ok=True)
COMS = ["gold", "wti", "copper"]
CURS = ["aud", "zar", "jpy"]


#------------------------------------------------------------------------------------------------#
# Create daily log returns 
df = pd.read_csv("data/clean/master_market_data.csv", parse_dates=["Date"]).sort_values("Date")
prices = COMS + CURS + ["dxy", "sp500"]
df[prices] = df[prices].where(df[prices] > 0)
df[prices] = np.log(df[prices] / df[prices].shift(1))
# Creating rolling 30 day volatility from average standard deviations for currencies
vol = df[CURS].rolling(30, min_periods=25).std().add_suffix("_vol")
df = df.join(vol)
#-------------------------------------------------------------------------------------------------#
# Creating our classification of stress days: 1 = stress, 0 = calm, NaN = no data and we drop these through the where(___.notna)
fsi, sp = df["fsi"], df["sp500"]
df["fsi_extreme_stress"] = (fsi > fsi.quantile(0.95)).astype(int).where(fsi.notna())
df["sp500_stress"] = (sp <= sp.quantile(0.05)).astype(int).where(sp.notna())

# this allows us to save the stress days into a csv and use later on 
df[["Date", "fsi", "fsi_extreme_stress", "sp500_stress"]].dropna(subset=["fsi"]).to_csv(
    "data/results/stress_days.csv", index=False)

#-------------------------------------------------------------------------------------------------#
# 3. Compare calm vs stress, for both stress indicators 

for flag, prefix in [("fsi_extreme_stress", ""), ("sp500_stress", "sp500_")]:
     calm = df[df[flag] == 0]
     stress = df[df[flag] == 1]
     path = f"data/results/{prefix}"

    # Returns
     pd.DataFrame({
        "calm_mean": calm[COMS + CURS].mean(),
        "stress_mean": stress[COMS + CURS].mean(),
        "calm_std": calm[COMS + CURS].std(),
        "stress_std": stress[COMS + CURS].std(),
    }).to_csv(path + "returns_compare.csv")
     
     # Volatility
     pd.DataFrame({
        "calm_vol_30d": calm[vol.columns].mean(),
        "stress_vol_30d": stress[vol.columns].mean(),
    }).to_csv(path + "volatility_compare.csv")
     
    # Correlations
     corr_compare =pd.DataFrame({
        "calm_corr": calm[COMS + CURS].corr().loc[COMS, CURS].stack(),
        "stress_corr": stress[COMS + CURS].corr().loc[COMS, CURS].stack(),
        })
     corr_compare.index.names = ["commodity", "currency"]
     corr_compare.to_csv(path + "correlation_compare.csv")
    
    # Regressions (DXY as control)
     results = []
     for com in COMS:
        for cur in CURS:
            m = smf.ols(f"{cur} ~ {com} * {flag} + dxy", data=df).fit(
                cov_type="HAC", cov_kwds={"maxlags": 5}
            )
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