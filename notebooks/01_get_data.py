from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)
Tickers = {
    "WTI": "CL=F",       # Crude oil benchmark for energy, fuel, and industrial/transport activity
    "COPPER": "HG=F",    # Industrial and construction demand indicator
    "GOLD": "GC=F",      # Precious metal and monetary / safe-haven asset
    "DXY": "DX-Y.NYB",   # US Dollar Index benchmark for broad USD strength and commodity pricing
    "AUD": "AUDUSD=X",   # Australian dollar (pure commodity exporter benchmark)
    "ZAR": "USDZAR=X",   # South African rand per USD (mixed exporter/importer; inverted in cleaning step)
    "JPY": "USDJPY=X",   # Japanese yen per USD (commodity importer & safe haven; inverted in cleaning step)
    "S&P500": "^GSPC",   # US large-cap equity benchmark for stock market stress and risk sentiment
}

START, END = "2007-01-01", "2026-01-01"

for name, symbol in Tickers.items():
    df = yf.download(symbol, start=START, end=END, auto_adjust=True, progress=False)

    # allows us to return the price name for each ticker from yfinance as our columns instead of a confusing Multi Index. We rename our index the data column
    df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    out_file = Path("data/raw") / f"{name}_raw.csv"
    df.to_csv(out_file, index=True)

    print(f"\n{name.upper()}({symbol})")
    print("Rows:", len(df), "| Columns:", list(df.columns))
    print("Dates:", df.index.min().date(), "to", df.index.max().date())
    print("Missing values:", df.isna().sum())
    print(df.head(5))

# i had to download the fsi index manually so data/raw and it cannot be deleted and repopulated like those that are above
ofr_file = Path("data/raw") / "FSI_raw.csv"
ofr = pd.read_csv(ofr_file)
print("\nOFR FINANCIAL STRESS INDEX")
print("Rows:", len(ofr), "| Columns:", list(ofr.columns))
print("Dates:", ofr.iloc[:, 0].min(), "to", ofr.iloc[:, 0].max())
print("Missing values:", ofr.isna().sum())
print(ofr.head(5))

print("DATA DOWNLOADS COMPLETE. Raw files saved to data/raw/")