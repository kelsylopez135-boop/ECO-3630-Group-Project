from pathlib import Path
import pandas as pd

# Creating our directories for raw and clean data 
RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
#-----------------------------------------------------#
# our date column and the start and end dates for our data cleaning
DATE_COL = "Date"
START, END = "2007-01-01", "2026-01-01"
#-----------------------------------------------------#
# this is where were going to store our raw files 
raw_files = [
    "GOLD_raw.csv",
    "WTI_raw.csv",
    "COPPER_raw.csv",
    "AUD_raw.csv",
    "ZAR_raw.csv",
    "JPY_raw.csv",
    "DXY_raw.csv",
    "S&P500_raw.csv",]
# here are the names for cleaned files and the second item is the column their values will live in after we merge them. 
clean_names = {
    "GOLD_raw.csv": ("GOLD_clean.csv", "gold_price"),
    "WTI_raw.csv": ("WTI_clean.csv", "wti_price"),
    "COPPER_raw.csv": ("COPPER_clean.csv", "copper_price"),
    "AUD_raw.csv": ("AUD_clean.csv", "aud_usd"),
    "ZAR_raw.csv": ("ZAR_clean.csv", "zar_usd"),
    "JPY_raw.csv": ("JPY_clean.csv", "jpy_usd"),
    "DXY_raw.csv": ("DXY_clean.csv", "dxy_price"),
    "S&P500_raw.csv": ("S&P500_clean.csv", "sp500_price"),}
#-------------------------------------------------------------------------------------------
# For our currency data we want to make sure that each curriency is expressed in USD per unit of that currency.
# AUDUSD=X is already USD per AUD.
# USDZAR=X and USDJPY=X are foreign currency per USD, so in order for us down the line to not get confused or have questions about the relationship between currency and USD, we will flip these two currencies to be USD per unit of that currency. 
flip_currencies = {"ZAR_raw.csv", "JPY_raw.csv"}
#-------------------------------------------------------------------------------------------
# create a for loop that goes into our raw files and creates a new file name for the cleaned data sets 
for file in raw_files:
    raw_path = RAW_DIR / file
    clean_filename, value_col = clean_names[file]
    clean_path = CLEAN_DIR / clean_filename
    
    raw = pd.read_csv(raw_path)
    raw[DATE_COL] = pd.to_datetime(raw[DATE_COL], errors="coerce")
    raw = (raw.dropna(subset=[DATE_COL]).drop_duplicates(subset=[DATE_COL]).sort_values(DATE_COL))
#------------------------------------------------------------------------------------------------
# this part allows us to gather values from only the Close column of our Yfinance data
    value = pd.to_numeric(raw["Close"], errors="coerce")
# we also omitted any values that we negative return in the off chnace that there were values like this 
# when we run log this can give us undefined value which affects the rest of our calculations and these values should be positive [do note that in April 2020 WTI was traded below zero]
    value = value.where(value > 0)
#----------------------------------------------------------------------------------------------------
# This part just helps us create the same direction definition for any up/down movements in strengthieing or weaking of currency
# here we also create the values that will be in each cleaned data csv
    if file in flip_currencies:
        raw[value_col] = 1.0 / value
    else:
        raw[value_col] = value
#-------------------------------------------------------------------------------------------------------#
# we create our clean_data columns that each ticker will be created with and create the cleaned files
    clean_data = raw[[DATE_COL, value_col]].copy()
    clean_data[DATE_COL] = clean_data[DATE_COL]
    clean_data.to_csv(clean_path, index=False)
    print(f"Cleaned data saved to {clean_path}")
#-----------------------------------------------------------------------------------
# Clean OFR Financial Stress Index data
fsi = pd.read_csv(RAW_DIR / "FSI_raw.csv", parse_dates=[DATE_COL])
#-----------------------------------------------------------------------------------------------
# Here we do our clean up and drop any values that are duplicares,null only in our date_col and we end off by sorting the column 
fsi = fsi.dropna(subset=[DATE_COL]).drop_duplicates(subset=[DATE_COL]).sort_values(DATE_COL)
#---------------------------------------------------------------------------------------
fsi = fsi[[DATE_COL, "OFR FSI"]].copy()
fsi["OFR FSI"] = pd.to_numeric(fsi["OFR FSI"], errors="coerce")
fsi.to_csv(CLEAN_DIR / "FSI_clean.csv", index=False)