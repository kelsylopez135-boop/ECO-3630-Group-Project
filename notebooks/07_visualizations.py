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

returns_compare = pd.read_csv(os.path.join(RESULTS_DIR, "returns_compare.csv"))
vol_compare = pd.read_csv(os.path.join(RESULTS_DIR, "volatility_compare.csv"))
corr_compare = pd.read_csv(os.path.join(RESULTS_DIR, "correlation_compare.csv"))
reg_df = pd.read_csv(os.path.join(RESULTS_DIR, "interaction_regressions.csv"))

plt.style.use("seaborn-v0_8-whitegrid")

# 1. Side-by-side heatmaps: calm vs. extreme stress correlations
calm_mat = (
    corr_compare.pivot(index="commodity", columns="currency", values="calm_corr")
    .reindex(index=COMMODITIES, columns=CURRENCIES)
)
stress_mat = (
    corr_compare.pivot(index="commodity", columns="currency", values="stress_corr")
    .reindex(index=COMMODITIES, columns=CURRENCIES)
)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, mat, title in zip(
    axes,
    [calm_mat, stress_mat],
    ["Calm Days (FSI <= 95th Pct)", "Extreme Stress Days (FSI > 95th Pct)"],
):
    im = ax.imshow(mat.values, cmap="coolwarm", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(CURRENCIES)))
    ax.set_xticklabels([c.upper() for c in CURRENCIES])
    ax.set_yticks(range(len(COMMODITIES)))
    ax.set_yticklabels([c.upper() for c in COMMODITIES])
    ax.set_title(title, fontsize=11, fontweight="bold")

    for i in range(len(COMMODITIES)):
        for j in range(len(CURRENCIES)):
            val = mat.values[i, j]
            label = f"{val:.2f}" if pd.notna(val) else "N/A"
            ax.text(j, i, label, ha="center", va="center", color="black", fontsize=10)

fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Correlation")
fig.suptitle("Commodity-Currency Co-Movement: Calm vs. Stress", fontsize=13, fontweight="bold")
plt.savefig(os.path.join(CHARTS_DIR, "calm_vs_stress_correlations.png"), dpi=200, bbox_inches="tight")
plt.close()

# 2. 30-day currency volatility: calm vs. stress
x = np.arange(len(CURRENCIES))
width = 0.35

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.bar(x - width / 2, vol_compare["calm_vol_30d"], width, label="Calm Days")
ax.bar(x + width / 2, vol_compare["stress_vol_30d"], width, label="Extreme Stress Days")
ax.set_xticks(x)
ax.set_xticklabels([c.upper() for c in CURRENCIES])
ax.set_ylabel("Mean 30-Day Return Std. Dev.")
ax.set_title("Currency Realized Volatility During Stress", fontsize=12, fontweight="bold")
ax.legend()
plt.savefig(os.path.join(CHARTS_DIR, "currency_volatility_stress.png"), dpi=200, bbox_inches="tight")
plt.close()

# 3. Mean daily returns: calm vs. stress
assets = returns_compare["asset"].tolist()
x = np.arange(len(assets))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(x - width / 2, returns_compare["calm_mean"], width, label="Calm Days")
ax.bar(x + width / 2, returns_compare["stress_mean"], width, label="Extreme Stress Days")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels([a.upper() for a in assets])
ax.set_ylabel("Mean Daily Log Return")
ax.set_title("Average Daily Returns: Calm vs. Extreme Stress", fontsize=12, fontweight="bold")
ax.legend()
plt.savefig(os.path.join(CHARTS_DIR, "returns_calm_vs_stress.png"), dpi=200, bbox_inches="tight")
plt.close()

# 4. Interaction term (delta) with 95% CI across all 9 pairs (DXY-controlled)
reg_plot = reg_df.copy()
reg_plot["pair"] = reg_plot["commodity"].str.upper() + " -> " + reg_plot["currency"].str.upper()
reg_plot = reg_plot.sort_values("delta_interaction")

y_pos = np.arange(len(reg_plot))
xerr_low = np.maximum(0, reg_plot["delta_interaction"] - reg_plot["ci_low"])
xerr_high = np.maximum(0, reg_plot["ci_high"] - reg_plot["delta_interaction"])

fig, ax = plt.subplots(figsize=(8.5, 5))
ax.errorbar(
    reg_plot["delta_interaction"],
    y_pos,
    xerr=[xerr_low, xerr_high],
    fmt="o",
    capsize=4,
)
ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(reg_plot["pair"])
ax.set_xlabel("Interaction Coefficient (delta: Commodity x OFR FSI, DXY-Controlled)")
ax.set_title("How Commodity Sensitivity Shifts With Systemic Stress", fontsize=12, fontweight="bold")
plt.savefig(os.path.join(CHARTS_DIR, "interaction_delta_coefficients.png"), dpi=200, bbox_inches="tight")
plt.close()

# 5. Systemic Stress (OFR FSI) vs. Equity Stress (S&P 500) interaction comparison
sp_reg_path = os.path.join(RESULTS_DIR, "sp500_interaction_regressions.csv")
if os.path.exists(sp_reg_path):
    sp_reg_df = pd.read_csv(sp_reg_path)
    comp = reg_df[["commodity", "currency", "delta_interaction"]].merge(
        sp_reg_df[["commodity", "currency", "delta_interaction"]],
        on=["commodity", "currency"],
        suffixes=("_fsi", "_sp500"),
    )
    comp["pair"] = comp["commodity"].str.upper() + " -> " + comp["currency"].str.upper()

    x = np.arange(len(comp))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.bar(x - width / 2, comp["delta_interaction_fsi"], width, label="Systemic Stress (OFR FSI)")
    ax.bar(x + width / 2, comp["delta_interaction_sp500"], width, label="Equity Stress (S&P 500 Bottom 5%)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(comp["pair"], rotation=30, ha="right")
    ax.set_ylabel("Interaction Coefficient (delta, DXY-Controlled)")
    ax.set_title("Systemic Stress (OFR FSI) vs. Equity Stress (S&P 500)", fontsize=12, fontweight="bold")
    ax.legend()
    plt.savefig(os.path.join(CHARTS_DIR, "fsi_vs_sp500_interactions.png"), dpi=200, bbox_inches="tight")
    plt.close()

# 6. Crisis Timeline: Drawdowns & 60-Day Rolling Correlations (GFC & COVID-19 shaded)
dd_path = os.path.join(CLEAN_DIR, "market_drawdowns.csv")
rc_path = os.path.join(CLEAN_DIR, "rolling_correlations_60d.csv")
if os.path.exists(dd_path) and os.path.exists(rc_path):
    dd = pd.read_csv(dd_path, parse_dates=["Date"])
    rc = pd.read_csv(rc_path, parse_dates=["Date"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    # Top panel: Drawdowns from peak
    for col, label in [("aud", "AUD (Exporter)"), ("jpy", "JPY (Importer)"), ("zar", "ZAR (Mixed)"), ("sp500", "S&P 500")]:
        if col in dd.columns:
            ax1.plot(dd["Date"], dd[col] * 100, label=label, linewidth=1.1)
    ax1.set_ylabel("Drawdown From Peak (%)")
    ax1.set_title("Market Drawdowns & 60-Day Rolling Correlations Across Crisis Regimes", fontsize=12, fontweight="bold")
    ax1.legend(loc="lower left", ncol=4, fontsize=9)

    # Bottom panel: 60-day rolling correlations for flagship pairs
    for col, label in [
        ("copper_aud_corr_60d", "Copper - AUD (Exporter)"),
        ("wti_jpy_corr_60d", "WTI - JPY (Importer)"),
        ("gold_zar_corr_60d", "Gold - ZAR (Mixed)"),
    ]:
        if col in rc.columns:
            ax2.plot(rc["Date"], rc[col], label=label, linewidth=1.1)
    ax2.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax2.set_ylabel("60-Day Rolling Correlation")
    ax2.legend(loc="lower left", ncol=3, fontsize=9)

    # Shade 2008-2009 GFC and 2020 COVID-19 crisis windows
    for ax in (ax1, ax2):
        ax.axvspan(pd.Timestamp("2008-09-01"), pd.Timestamp("2009-06-30"), color="gray", alpha=0.2)
        ax.axvspan(pd.Timestamp("2020-02-15"), pd.Timestamp("2020-05-31"), color="gray", alpha=0.2)

    plt.savefig(os.path.join(CHARTS_DIR, "crisis_timeline_drawdowns_correlations.png"), dpi=200, bbox_inches="tight")
    plt.close()

print("Saved charts to:", CHARTS_DIR)