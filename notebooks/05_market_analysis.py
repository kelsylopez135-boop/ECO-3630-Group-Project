import os
import pandas as pd
import statsmodels.formula.api as smf

DATA_FOLDER = os.path.join("data", "clean")
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "zar", "jpy"]
DATE_COL = "Date"

# 1. Load daily log returns
returns_df = pd.read_csv(os.path.join(DATA_FOLDER, "market_returns.csv"))
returns_df[DATE_COL] = pd.to_datetime(returns_df[DATE_COL])
returns_df = returns_df.sort_values(DATE_COL).reset_index(drop=True)

# 2. Full-sample correlations
pairs_corr = returns_df[COM_COLS + CURY_COLS].corr().loc[COM_COLS, CURY_COLS]
print("9 Commodity-Currency Pair Correlations:\n", pairs_corr.round(3))

# 3. 60-day rolling correlations
rolling_corr_df = pd.DataFrame({DATE_COL: returns_df[DATE_COL]})
for com in COM_COLS:
    for cury in CURY_COLS:
        rolling_corr_df[f"{com}_{cury}_corr_60d"] = (
            returns_df[com].rolling(60, min_periods=30).corr(returns_df[cury])
        )

# 4. Baseline regressions controlling for DXY (HAC standard errors)
reg_results = []
for com in COM_COLS:
    for cury in CURY_COLS:
        model = smf.ols(f"{cury} ~ {com} + dxy", data=returns_df).fit(
            cov_type="HAC", cov_kwds={"maxlags": 5}
        )
        ci_low, ci_high = model.conf_int().loc[com]

        reg_results.append({
            "commodity": com,
            "currency": cury,
            "n_obs": int(model.nobs),
            "alpha": model.params["Intercept"],
            "beta": model.params[com],
            "hac_std_err": model.bse[com],
            "hac_t_stat": model.tvalues[com],
            "hac_p_value": model.pvalues[com],
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "beta_dxy": model.params["dxy"],
            "p_value_dxy": model.pvalues["dxy"],
            "r_squared": model.rsquared,
        })

reg_results_df = pd.DataFrame(reg_results)
print("\nBaseline Regressions (with DXY control):\n", reg_results_df.round(3))

# 5. Save outputs
pairs_corr.reset_index().rename(columns={"index": "commodity"}).to_csv(
    os.path.join(DATA_FOLDER, "commodity_currency_correlations.csv"), index=False
)
rolling_corr_df.assign(Date=rolling_corr_df[DATE_COL].dt.strftime("%Y-%m-%d")).to_csv(
    os.path.join(DATA_FOLDER, "rolling_correlations_60d.csv"), index=False
)
reg_results_df.to_csv(
    os.path.join(DATA_FOLDER, "commodity_currency_regressions.csv"), index=False
)