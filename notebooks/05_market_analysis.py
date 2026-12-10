from pathlib import Path
import pandas as pd
import statsmodels.formula.api as smf

CLEAN_DIR = Path("data/clean")
METRICS_DIR = CLEAN_DIR / "metrics"

COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "zar", "jpy"]
DATE_COL = "Date"

# Load daily log returns 
returns_path = METRICS_DIR / "market_returns.csv"
returns_df = pd.read_csv(returns_path, parse_dates=[DATE_COL])
returns_df = returns_df.sort_values(DATE_COL).reset_index(drop=True)

# 2. Full-sample correlations
# Correlation measures how two things tend to move together on average (from -1 to +1).
# Here we look at the whole time period at once and pull out just the 3x3 box of commodities against
# currencies so we have a quick baseline table of which pairs move in the same or opposite direction.
pairs_corr = returns_df[COM_COLS + CURY_COLS].corr().loc[COM_COLS, CURY_COLS]
print("9 Commodity-Currency Pair Correlations:\n", pairs_corr.round(3))

# 3. 60-day rolling correlations
# A single correlation across the whole dataset is just one average, which can hide what happens
# during calm periods vs. market shocks. 
# A 60-day rolling correlation recalculates that relationship
# inside a moving 60-day window (about three trading months) as time moves forward.
# min_periods=30 means it starts giving numbers once at least 30 days in that window have data,
# instead of leaving a big blank gap at the start or when values are missing.
rolling_corr_df = pd.DataFrame({DATE_COL: returns_df[DATE_COL]})
for com in COM_COLS:
    for cury in CURY_COLS:
        rolling_corr_df[f"{com}_{cury}_corr_60d"] = (
            returns_df[com].rolling(60, min_periods=30).corr(returns_df[cury]))

## Baseline regressions controlling for DXY (with HAC standard errors)
# Correlation only tells us if two things move together, not by how much. Running a regression
# estimates how much the currency moves when the commodity moves. We include "+ dxy" to control
# for overall US dollar strength—that way we isolate the commodity's own effect instead of
# mixing it up with general dollar swings happening on the same day.
#
# Why use HAC standard errors (maxlags=5)?
# Daily market data is messy—big volatility days tend to bunch together and leftover noise carries
# over from one day to the next. Normal OLS ignores this and makes our standard errors look too
# small (giving false-positive p-values). Newey-West HAC adjusts for that over a 5-day lag
# (one trading week).
#
# What each saved column means:
# - alpha: intercept (expected currency move when both the commodity and DXY are 0).
# - beta: main slope—how much the currency moves when the commodity changes by 1 unit (holding DXY fixed).
# - hac_std_err, hac_t_stat, hac_p_value: adjusted error, t-stat, and p-value to check if beta actually matters.
# - ci_95_low, ci_95_high: 95% confidence interval for beta (if 0 isn't inside this range, the effect is real at the 5% level).
# - beta_dxy, p_value_dxy: slope and p-value for the DXY control variable.
# - r_squared: how much of the currency's daily movement this regression actually explains.

reg_results = []
for com in COM_COLS:
    for cury in CURY_COLS:
        model = smf.ols(f"{cury} ~ {com} + dxy", data=returns_df).fit(
            cov_type="HAC", cov_kwds={"maxlags": 5})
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
            "r_squared": model.rsquared,})

reg_results_df = pd.DataFrame(reg_results)
print("\nBaseline Regressions (with DXY control):\n", reg_results_df.round(3))

# Save outputs
CLEAN_DIR.mkdir(parents=True, exist_ok=True)

pairs_corr.reset_index().rename(columns={"index": "commodity"}).to_csv(
    CLEAN_DIR / "commodity_currency_correlations.csv", index=False)
rolling_corr_df.assign(Date=rolling_corr_df[DATE_COL].dt.strftime("%Y-%m-%d")).to_csv(
    CLEAN_DIR / "rolling_correlations_60d.csv", index=False)
reg_results_df.to_csv(
    CLEAN_DIR / "commodity_currency_regressions.csv", index=False)