from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

CLEAN_DIR = Path("data/clean")
METRICS_DIR = CLEAN_DIR / "metrics"
RESULTS_DIR = Path("data/results")
CHARTS_DIR = RESULTS_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

COMMODITIES = ["gold", "wti", "copper"]
CURRENCIES = ["aud", "zar", "jpy"]
STRESS = [("", "FSI"), ("sp500_", "S&P 500")]
STRESS_COLS = {"": "fsi_extreme_stress", "sp500_": "sp500_stress"}


# 1. Correlation heatmaps
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
for row, (prefix, label) in zip(axes, STRESS):
    corr = pd.read_csv(RESULTS_DIR / f"{prefix}correlation_compare.csv", index_col=[0, 1])
    for ax, col, state in zip(row, ["calm_corr", "stress_corr"], ["Calm", "Stress"]):
        grid = (
            corr[col]
            .unstack()
            .reindex(index=COMMODITIES, columns=CURRENCIES)
            .rename(index=str.upper, columns=str.upper)
        )
        sns.heatmap(grid, ax=ax, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_title(f"{label} — {state} Days")
        ax.set_xlabel("Currency")
        ax.set_ylabel("Commodity")

fig.suptitle("Commodity–Currency Correlation: Calm vs. Stress")
fig.tight_layout()
fig.savefig(CHARTS_DIR / "calm_vs_stress_correlations.png", dpi=150)
plt.close(fig)


# 2. Currency volatility bar chart
fsi_vol = pd.read_csv(RESULTS_DIR / "volatility_compare.csv", index_col=0)
sp_vol = pd.read_csv(RESULTS_DIR / "sp500_volatility_compare.csv", index_col=0)
vol_cols = [f"{c}_vol" for c in CURRENCIES]

vol_table = pd.DataFrame({
    "Calm Days": fsi_vol.loc[vol_cols, "calm_vol_30d"],
    "FSI Stress": fsi_vol.loc[vol_cols, "stress_vol_30d"],
    "S&P 500 Stress": sp_vol.loc[vol_cols, "stress_vol_30d"],
})
vol_table.index = [c.upper() for c in CURRENCIES]

ax = vol_table.plot.bar(figsize=(8, 4.5), rot=0)
ax.set_ylabel("Mean 30-Day Return Std. Dev.")
ax.set_title("Currency Volatility")
fig = ax.get_figure()
fig.tight_layout()
fig.savefig(CHARTS_DIR / "currency_volatility.png", dpi=150)
plt.close(fig)


# 3. Merge returns + stress days & print basic summary
rets = pd.read_csv(METRICS_DIR / "market_returns.csv", parse_dates=["Date"])
stress_days = pd.read_csv(RESULTS_DIR / "stress_days.csv", parse_dates=["Date"])
daily = rets.merge(stress_days, on="Date", how="inner")

cols = COMMODITIES + CURRENCIES + ["dxy"]
summary = daily[cols].describe().T
summary["ann_mean_pct"] = daily[cols].mean() * 252 * 100
summary["ann_vol_pct"] = daily[cols].std() * np.sqrt(252) * 100
summary.to_csv(RESULTS_DIR / "summary_statistics.csv")
print(summary.round(4).to_string())


# 4. Scatter plots (3x3 grid)
scatter_col = STRESS_COLS[""]
pairs = [(com, cur) for cur in CURRENCIES for com in COMMODITIES]
fig, axes = plt.subplots(3, 3, figsize=(13, 10))

for ax, (com, cur) in zip(axes.flat, pairs):
    stats = []
    for val, state, color in [(0, "Calm", "blue"), (1, "Stress", "red")]:
        sub = daily.loc[daily[scatter_col] == val, [com, cur]].dropna()
        ax.scatter(sub[com], sub[cur], color=color, alpha=0.25, s=10, label=state)

        if len(sub) > 1:
            p_corr = sub[com].corr(sub[cur], method="pearson")
            s_corr = sub[com].corr(sub[cur], method="spearman")
            stats.append(f"{state}: Pearson {p_corr:.2f}, Spearman {s_corr:.2f}")

            slope, intercept = np.polyfit(sub[com], sub[cur], 1)
            x_ends = np.array([sub[com].min(), sub[com].max()])
            ax.plot(x_ends, slope * x_ends + intercept, color=color, linewidth=1.5)

    ax.set_title(f"{com.upper()} vs. {cur.upper()}\n" + " | ".join(stats), fontsize=8.5)
    ax.set_xlabel(f"{com.upper()} Return")
    ax.set_ylabel(f"{cur.upper()} Return")

axes[0, 0].legend()
fig.tight_layout()
fig.savefig(CHARTS_DIR / "scatter_calm_vs_stress.png", dpi=150)
plt.close(fig)

print("Saved charts to:", CHARTS_DIR)