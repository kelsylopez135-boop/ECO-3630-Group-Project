# ECO-3630-Group-Project
Central Question

Project 17: How are markets around the world moving relative to one another, and where is the stress?

Project Overview & Motivation

Our global markets have become increasingly dependent and reactive to monetary policy, trade, and geopolitical conflicts, leaving international financial markets vulnerable during periods of fluctuation and turmoil—especially during the 2007–2009 Global Financial Crisis and the 2020 COVID-19 Crisis.

In this project, we focus on the relationship between two interconnected markets across 2007–2025 (4,816 daily observations): global commodities and foreign exchange, and how their co-movement shifts during periods of financial stress.

Why These Markets & Assets?

Global Commodities (priced in U.S. dollars):
* Gold (COMEX): Chosen in the precious metals category for its ability to act as a hedge during periods of economic instability.
* WTI Crude Oil: Tracks global energy and highlights the distinct pressures placed on currencies of energy exporters versus energy importers.
* Copper: Serves as an industrial demand and manufacturing baseline.

Foreign Exchange (standardized as USD per unit of foreign currency so an increase means the currency strengthens against the USD):

    * Australian Dollar (AUD): Captures a commodity-exporter economy.

    * Japanese Yen (JPY): Represents a commodity-importer economy and traditional safe haven.

    *South African Rand (ZAR): Represents a mixed commodity economy (metals exporter, net oil importer, with emerging-market risk sensitivity).

    * U.S. Dollar Index (DXY): Included as a benchmark for broad U.S. dollar liquidity and movement.

Financial & Equity Stress Indicators:

OFR Financial Stress Index (OFR FSI): Calculated from 33 indicators across five categories—equity valuation, safe assets, funding, volatility, and credit—to track stress across the entire global financial system. We define extreme systemic stress at the 95th percentile (7.7575 cutoff; 241 stress days out of 4,816 total dates).

S&P 500 (^GSPC): Tracks 500 leading publicly traded U.S. companies to represent equity market health and investor optimism. Including the S&P 500 (with bottom-5% daily return stress flags) helps separate U.S. stock market declines from broader global financial system stress.

Methodology & Statistical Checks

Daily Log Returns & Cumulative Returns: Standardizes daily price changes across assets on a comparable relative scale.

Rolling Volatility & Correlations: Uses 30-day rolling volatility and 60-day rolling correlations to track how co-movement and turbulence evolve over time.

Regime Comparisons & Interaction Regressions: Compares calm vs. stress regimes and estimates OLS interaction regressions with HAC (Newey-West) standard errors to account for autocorrelation and time-varying volatility in daily financial returns.

Folder & Script Guide (notebooks/)

Our scripts are numbered sequentially from raw data collection to our interactive dashboard:

01_get_data.py — Downloads raw market and stress series (Gold, WTI, Copper, AUD, JPY, ZAR, DXY, S&P 500, and OFR FSI) into data/raw/.

02_clean_data.py — Cleans each series across the 2007–2025 sample, standardizes currency directions against the U.S. dollar, and saves cleaned CSVs to data/clean/.

03_integrate_data.py — Merges cleaned datasets by Date while preserving different market trading calendars and avoiding duplicate columns.

04_get_price_returns.py — Computes daily log returns, cumulative returns, and drawdowns for each asset and saves them to data/clean/.

05_market_analysis.py — Calculates 30-day rolling volatility, 60-day rolling correlations, and baseline correlation/regression tables.

06_stress_analysis.py — Flags calm vs. stress days (OFR FSI > 7.7575 and bottom-5% S&P 500 returns), compares calm vs. stress volatility and correlations, runs HAC-robust interaction regressions, and saves outputs to data/results/.

07_visualizations.py — Generates static summary charts (calm vs. stress correlations, currency volatility under stress, returns comparisons, and interaction coefficients) in data/results/charts/.

08_dashboard.py — Launches our interactive World Financial Markets Streamlit dashboard with sidebar selectors (Commodity, Currency, and OFR FSI vs. S&P 500 stress toggle), regime KPI cards, cumulative return and 60-day rolling correlation plots, a dual-axis 30-day volatility & active stress chart, and the interaction regression table.