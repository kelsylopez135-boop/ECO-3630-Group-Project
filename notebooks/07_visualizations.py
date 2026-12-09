import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLEAN_DIR = "data/clean"
RESULTS_DIR = "data/results"
CHARTS_DIR = os.path.join(RESULTS_DIR, "charts")
os.makedirs(CHARTS_DIR, exist_ok=True)

COMMODITIES = ["gold", "wti", "copper"]
CURRENCIES = ["aud", "zar", "jpy"]
STRESS = [("", "FSI"), ("sp500_", "S&P 500")]
plt.style.use("seaborn-v0_8-whitegrid")


def load(name, **kwargs):
    return pd.read_csv(os.path.join(RESULTS_DIR, name + ".csv"), **kwargs)


def save(name):
    out = os.path.join(CHARTS_DIR, name + ".png")
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved:", out)


# 1. Correlation heatmaps: top row = FSI, bottom row = S&P 500
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
for row, (prefix, label) in zip(axes, STRESS):
    corr = load(prefix + "correlation_compare", index_col=[0, 1])
    for ax, col, period in zip(row, ["calm_corr", "stress_corr"], ["Calm", "Stress"]):
        mat = corr[col].unstack().reindex(index=COMMODITIES, columns=CURRENCIES)
        im = ax.imshow(mat.values, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(3), [c.upper() for c in CURRENCIES])
        ax.set_yticks(range(3), [c.upper() for c in COMMODITIES])
        ax.set_title(f"{label}: {period} Days", fontweight="bold")
        for (i, j), val in np.ndenumerate(mat.values):
            ax.text(j, i, f"{val:.2f}" if pd.notna(val) else "N/A", ha="center", va="center")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Correlation")
fig.suptitle("Commodity-Currency Co-Movement: Calm vs. Stress", fontweight="bold")
save("calm_vs_stress_correlations")


# 2. Currency volatility: calm vs. both kinds of stress
fsi_vol = load("volatility_compare", index_col=0)
sp_vol = load("sp500_volatility_compare", index_col=0)
table = pd.DataFrame({
    "Calm Days": fsi_vol["calm_vol_30d"],
    "FSI Stress": fsi_vol["stress_vol_30d"],
    "S&P 500 Stress": sp_vol["stress_vol_30d"],
})
table.index = [c.upper() for c in CURRENCIES]
table.plot.bar(figsize=(8, 4.5), rot=0)
plt.ylabel("Mean 30-Day Return Std. Dev.")
plt.title("Currency Volatility", fontweight="bold")
save("currency_volatility")


# 3. Change in commodity-currency link under stress, with 95% confidence intervals
fig, ax = plt.subplots(figsize=(9, 5.5))
for (prefix, label), shift in zip(STRESS, [-0.15, 0.15]):
    reg = load(prefix + "interaction_regressions")
    delta = reg["delta_interaction"]
    ax.errorbar(
        delta,
        np.arange(len(reg)) + shift,
        xerr=[delta - reg["ci_low"], reg["ci_high"] - delta],
        fmt="o",
        capsize=3,
        label=label + " Stress",
    )
pairs = reg["commodity"].str.upper() + " -> " + reg["currency"].str.upper()
ax.set_yticks(np.arange(len(reg)), pairs)
ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
ax.set_xlabel("Interaction Coefficient (DXY-Controlled)")
ax.set_title("How Commodity Sensitivity Shifts Under Stress", fontweight="bold")
ax.legend()
save("interaction_coefficients")


# 4. Crisis timeline: drawdowns and 60-day rolling correlations (GFC and COVID-19 shaded)
dd_path = os.path.join(CLEAN_DIR, "market_drawdowns.csv")
rc_path = os.path.join(CLEAN_DIR, "rolling_correlations_60d.csv")
if os.path.exists(dd_path) and os.path.exists(rc_path):
    dd = pd.read_csv(dd_path, parse_dates=["Date"])
    rc = pd.read_csv(rc_path, parse_dates=["Date"])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    for col, label in [("aud", "AUD (Exporter)"), ("jpy", "JPY (Importer)"),
                       ("zar", "ZAR (Mixed)"), ("dxy", "DXY (US Dollar)")]:
        if col in dd.columns:
            ax1.plot(dd["Date"], dd[col] * 100, label=label, linewidth=1.1)
    ax1.set_ylabel("Drawdown From Peak (%)")
    ax1.set_title("Market Drawdowns & 60-Day Rolling Correlations", fontweight="bold")
    ax1.legend(loc="lower left", ncol=4, fontsize=9)

    for col, label in [("copper_aud_corr_60d", "Copper - AUD (Exporter)"),
                       ("wti_jpy_corr_60d", "WTI - JPY (Importer)"),
                       ("gold_zar_corr_60d", "Gold - ZAR (Mixed)")]:
        if col in rc.columns:
            ax2.plot(rc["Date"], rc[col], label=label, linewidth=1.1)
    ax2.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("60-Day Rolling Correlation")
    ax2.legend(loc="lower left", ncol=3, fontsize=9)

    for ax in (ax1, ax2):
        ax.axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-30"), color="gray", alpha=0.2)
        ax.axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-31"), color="gray", alpha=0.2)
    save("crisis_timeline_drawdowns_correlations")


# 5. Summary statistics table (merge market_returns.csv with stress_days.csv)
rets = pd.read_csv(os.path.join(CLEAN_DIR, "market_returns.csv"), parse_dates=["Date"])
stress_days = load("stress_days", parse_dates=["Date"])
daily = rets.merge(stress_days, on="Date", how="inner")

cols = COMMODITIES + CURRENCIES + ["dxy"]
summary = daily[cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
summary["skew"] = daily[cols].skew()
summary["excess_kurtosis"] = daily[cols].kurt()
summary["ann_mean_pct"] = daily[cols].mean() * 252 * 100
summary["ann_vol_pct"] = daily[cols].std() * np.sqrt(252) * 100
summary.to_csv(os.path.join(RESULTS_DIR, "summary_statistics.csv"))
print(summary.round(4).to_string())


# 6. OFR FSI over time with the 95th percentile threshold
fsi = daily.dropna(subset=["ofr_fsi"])
cutoff = fsi["ofr_fsi"].quantile(0.95)

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(fsi["Date"], fsi["ofr_fsi"], color="navy", linewidth=1, label="OFR FSI")
ax.axhline(cutoff, color="crimson", linestyle="--", label=f"95th Percentile: {cutoff:.2f}")
ax.fill_between(
    fsi["Date"], cutoff, fsi["ofr_fsi"],
    where=fsi["ofr_fsi"] > cutoff, color="crimson", alpha=0.3, label="Extreme Stress"
)
for name, start, end in [("2008 Financial Crisis", "2008-09-01", "2009-06-30"),
                         ("COVID-19", "2020-02-15", "2020-05-31")]:
    window = fsi[fsi["Date"].between(start, end)]
    if not window.empty:
        peak = window.loc[window["ofr_fsi"].idxmax()]
        ax.annotate(name, xy=(peak["Date"], peak["ofr_fsi"]), xytext=(15, 0),
                    textcoords="offset points", arrowprops={"arrowstyle": "->"})
ax.set_title("OFR Financial Stress Index and Extreme Stress Threshold", fontweight="bold")
ax.set_ylabel("OFR FSI Level")
ax.legend(loc="upper right")
save("fsi_threshold")


# 7. Boxplots of daily returns: calm vs. FSI stress
long = daily.dropna(subset=["extreme_stress"]).melt(
    id_vars="extreme_stress", value_vars=COMMODITIES + CURRENCIES,
    var_name="Market", value_name="Return"
)
long["Market"] = long["Market"].str.upper()
long["Regime"] = long["extreme_stress"].map({0: "Calm Days", 1: "Extreme Stress Days"})

fig, ax = plt.subplots(figsize=(11, 5))
groups = [long[(long["Market"] == m) & (long["Regime"] == r)]["Return"].dropna()
          for m in [c.upper() for c in COMMODITIES + CURRENCIES]
          for r in ["Calm Days", "Extreme Stress Days"]]
positions = [i + offset for i in range(6) for offset in (-0.18, 0.18)]
bp = ax.boxplot(groups, positions=positions, widths=0.3, patch_artist=True,
                flierprops={"markersize": 2})
for idx, patch in enumerate(bp["boxes"]):
    patch.set_facecolor("steelblue" if idx % 2 == 0 else "crimson")
    patch.set_alpha(0.75)
ax.set_xticks(range(6), [c.upper() for c in COMMODITIES + CURRENCIES])
ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_ylabel("Daily Log Return")
ax.set_title("Return Spread and Outliers: Calm vs. Extreme Stress", fontweight="bold")
ax.legend([bp["boxes"][0], bp["boxes"][1]], ["Calm Days", "Extreme Stress Days"])
save("return_boxplots")


# 8. Scatter plots for three pairs, with separate calm and stress fits
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (com, cur) in zip(axes, [("copper", "aud"), ("wti", "jpy"), ("gold", "zar")]):
    stats_text = []
    for flag, color, label in [(0, "steelblue", "Calm"), (1, "crimson", "Stress")]:
        sub = daily[daily["extreme_stress"] == flag].dropna(subset=[com, cur])
        ax.scatter(sub[com], sub[cur], color=color, alpha=0.25, s=12, label=label)
        if len(sub) > 1:
            m, b = np.polyfit(sub[com], sub[cur], 1)
            xs = np.linspace(sub[com].min(), sub[com].max(), 100)
            ax.plot(xs, m * xs + b, color=color, linewidth=1.8)
        stats_text.append(
            f"{label}: Pearson {sub[com].corr(sub[cur]):.2f}, "
            f"Spearman {sub[com].corr(sub[cur], method='spearman'):.2f}"
        )
    ax.set_title(f"{com.upper()} vs. {cur.upper()}\n" + "\n".join(stats_text), fontsize=10)
    ax.set_xlabel(f"{com.upper()} Log Return")
    ax.set_ylabel(f"{cur.upper()} Log Return")
    ax.legend()
plt.tight_layout()
save("scatter_calm_vs_stress")

print("Saved all charts to:", CHARTS_DIR)