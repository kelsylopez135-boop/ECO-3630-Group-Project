from pathlib import Path
import pandas as pd

CLEAN_DIR = Path("data/clean")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
DATE_COL = "Date"
START,END = "2007-01-01", "2026-01-01"

# the cleaned  files to merge into master_market_data.csv
merge_data = [
    ("gold", "GOLD_clean.csv", "gold_price", "gold"),
    ("wti", "WTI_clean.csv", "wti_price", "wti"),
    ("copper", "COPPER_clean.csv", "copper_price", "copper"),
    ("aud", "AUD_clean.csv", "aud_usd","aud"),
    ("zar", "ZAR_clean.csv", "zar_usd", "zar"),
    ("jpy", "JPY_clean.csv", "jpy_usd", "jpy"),
    ("dxy", "DXY_clean.csv", "dxy_price", "dxy"),
    ("sp500", "S&P500_clean.csv", "sp500_price", "sp500"),
    ("fsi", "FSI_clean.csv", "OFR FSI","fsi")]

master_df = None
# we run a loop to read, rename and collect all our important values and merge into a master df that we can then pull from in our next steps
for name, filename, old_col,new_col in merge_data:
    file_path = CLEAN_DIR / filename
    df = pd.read_csv(file_path, parse_dates=[DATE_COL])
    df = df[df[DATE_COL].between(START, END)]
    # Rename column and keep only date and the renamed column
    df = df.rename(columns={old_col: new_col})
    df[new_col] = pd.to_numeric(df[new_col], errors="coerce")
    df = df[[DATE_COL, new_col]]
    # merging the df using a loop to go through and collect the values into the merged df.
    # we used outer to retain all of the dates regardless if other columns had matching values. 
    # this is allows us to pull any variation of data since there are different missing dates for each country, indicator, and currency
    if master_df is None:
        master_df = df
    else:
        master_df = master_df.merge(df, on=DATE_COL, how="outer")

# We drop the index to create a new one since by merging and sorting the original index gets mixed up 
master_df = master_df.sort_values(DATE_COL).reset_index(drop=True)

# Summary diagnostics
print("Columns:", master_df.columns)
print("Shape:", master_df.shape)
print("Duplicate dates:", master_df[DATE_COL].duplicated().sum())
print("Date range:", master_df[DATE_COL].min().date(), "to", master_df[DATE_COL].max().date())
print("\nMissing values by column:\n", master_df.isna().sum())

# Format dates cleanly and save
out_path = CLEAN_DIR / "master_market_data.csv"
master_df.to_csv(out_path, index=False)

print(f"\nMaster dataset saved to {out_path}")