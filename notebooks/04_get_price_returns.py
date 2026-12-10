from pathlib import Path
import numpy as np
import pandas as pd

#-----------------------------------------------------------------------------------------------------
CLEAN_DIR = Path("data/clean")
METRICS_DIR = CLEAN_DIR / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)
#-----------------------------------------------------------------------------------------------------
COM_COLS = ["gold", "wti", "copper"]
CURY_COLS = ["aud", "zar", "jpy", "dxy"]   # AUD (exporter), ZAR (mixed), JPY (importer), DXY (USD benchmark)
STRESS_MARKET_COLS = ["sp500"]             # US equity stress & risk-appetite benchmark (^GSPC)
MARKET_COLS = COM_COLS + CURY_COLS + STRESS_MARKET_COLS
DATE_COL = "Date"
#-----------------------------------------------------------------------------------------------------
master_path = CLEAN_DIR / "master_market_data.csv"
master_df = pd.read_csv(master_path)
master_df = pd.read_csv(master_path, parse_dates=[DATE_COL])
#-----------------------------------------------------------------------------------------------------


# Daily log returns on each asset's own observed (non-NaN, positive) trading days
rets_df = pd.DataFrame({DATE_COL: master_df[DATE_COL]})
for col in MARKET_COLS:
    prices = master_df[col].dropna()
    rets = np.log(prices / prices.shift(1))
    rets_df[col] = rets.reindex(master_df.index)

#  Cumulative returns & drawdowns
# cummmulative return allow sus to see the total gains or loss for each columns over the period 
cum_ret_df = pd.DataFrame({DATE_COL: master_df[DATE_COL]})

for col in MARKET_COLS:
    # because we had some nan values i decided to seperate the nan instead of filling them
    # through filling with 0 we can make it look like the return was flat when it was in reality growing or declining so by leaving NAN we arent creating fake data points    
    valid_rets = rets_df[col].dropna()
    valid_growth = np.exp(valid_rets.cumsum())
    cum_ret_df[col] = (valid_growth - 1.0).reindex(master_df.index) # here we reindex so we can put each asset back and into the same position, and it also shows us the net gain/loss over long periods and under stress

# Realized rolling volatility (min_periods prevents holiday or days markets are closed in areas NaNs from wiping out windows)
vol_df = pd.DataFrame({DATE_COL: master_df[DATE_COL]})
for window, min_p in ((30, 25), (60, 50)): # has to use the min periods in order to account for market closures like holidays or other circumstances
    for col in MARKET_COLS:
        vol_df[f"{col}_vol_{window}d"] = (
            rets_df[col].rolling(window=window, min_periods=min_p).std())

# 4. Save outputs to data/clean/metrics/
outputs = {
    "market_returns.csv": rets_df,
    "market_cumulative_returns.csv": cum_ret_df,
    "market_volatility.csv": vol_df}

for filename, df_out in outputs.items():
    out_path = METRICS_DIR / filename
    df_out.to_csv(out_path, index=False)
