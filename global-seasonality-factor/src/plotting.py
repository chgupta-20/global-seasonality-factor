import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .backtest import sharpe_ratio
from .features import compute_forward_target


COLORS = {
    "Carry": "#7f7f7f",
    "Momentum": "#d99b00",
    "Skewness": "#56a0d3",
    "Seasonality Ensemble": "#00875a",
}

SUBPERIODS = [
    ("1995-2004", "1995-01-01", "2004-12-31"),
    ("2005-2014", "2005-01-01", "2014-12-31"),
    ("2015-2024", "2015-01-01", "2024-12-31"),
    ("Full Period", "1995-01-01", "2024-12-31"),
]


def plot_ensemble_performance(portfolios: dict, results_dir: str):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    for name in ["Carry", "Momentum", "Skewness", "Seasonality Ensemble"]:
        ax.plot(portfolios[name]["gross"].cumsum(), label=name, color=COLORS[name], linewidth=1.6)
    ax.set_title("(a) Gross Out-of-Sample Cumulative Return (20% Vol)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Return")
    ax.legend(frameon=True, fontsize=9)

    ax = axes[0, 1]
    for name in ["Carry", "Momentum", "Skewness", "Seasonality Ensemble"]:
        ax.plot(portfolios[name]["net"].cumsum(), label=name, color=COLORS[name], linewidth=1.6)
    ax.set_title("(b) Net Out-of-Sample Cumulative Return (20% Vol)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Return")
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1, 0]
    anom_names = ["Day-of-Week", "Day-of-Month", "Day-of-Quarter", "Day-of-Half-Year", "Day-of-Year", "Seasonality Ensemble"]
    short_labels = ["DoW", "DoM", "DoQ", "DoHY", "DoY", "Ensemble"]
    gross_sr = [sharpe_ratio(portfolios[n]["gross"]) for n in anom_names]
    net_sr = [sharpe_ratio(portfolios[n]["net"]) for n in anom_names]
    x = np.arange(len(anom_names))
    w = 0.36
    ax.bar(x - w / 2, gross_sr, width=w, label="Gross Sharpe", color="#2b6cb0")
    ax.bar(x + w / 2, net_sr, width=w, label="Net Sharpe", color="#e53e3e")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=9)
    ax.set_title("(c) Gross vs. Net Sharpe: Turnover Impact Across Anomalies", fontsize=11, fontweight="bold")
    ax.set_ylabel("Annualized Sharpe Ratio")
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1, 1]
    p_labels = [p[0] for p in SUBPERIODS]
    factors_sub = ["Carry", "Momentum", "Skewness", "Seasonality Ensemble"]
    x = np.arange(len(p_labels))
    w = 0.19
    for i, fname in enumerate(factors_sub):
        vals = [sharpe_ratio(portfolios[fname]["net"].loc[s:e]) for _, s, e in SUBPERIODS]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=fname, color=COLORS[fname])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels, fontsize=9)
    ax.set_title("(d) Sub-Period Net Out-of-Sample Sharpe Ratios", fontsize=11, fontweight="bold")
    ax.set_ylabel("Annualized Sharpe Ratio")
    ax.legend(frameon=True, fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "seasonality_ensemble_performance.png"), dpi=150)
    plt.close()


def plot_global_factor_value_add(base_net_20: pd.Series, with_season_net_20: pd.Series, results_dir: str):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(base_net_20.cumsum(), label="Global Factor Portfolio (C+M+S)", color="#7f7f7f", linewidth=1.7)
    ax.plot(with_season_net_20.cumsum(), label="Global Factor Portfolio (+ Seasonality)", color="#d99b00", linewidth=1.9)
    ax.set_title("(a) Net OOS Cumulative Return (20% Vol)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Return")
    ax.legend(frameon=True, fontsize=9)

    ax = axes[1]
    p_labels = [p[0] for p in SUBPERIODS]
    base_srs = [sharpe_ratio(base_net_20.loc[s:e]) for _, s, e in SUBPERIODS]
    with_srs = [sharpe_ratio(with_season_net_20.loc[s:e]) for _, s, e in SUBPERIODS]
    x = np.arange(len(p_labels))
    w = 0.35
    ax.bar(x - w / 2, base_srs, width=w, label="Global Factor Portfolio", color="#7f7f7f")
    ax.bar(x + w / 2, with_srs, width=w, label="Global Factor Portfolio (+ Seasonality)", color="#d99b00")
    for i in range(len(p_labels)):
        ax.text(x[i] - w / 2, base_srs[i] + 0.02, f"{base_srs[i]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(x[i] + w / 2, with_srs[i] + 0.02, f"{with_srs[i]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels, fontsize=9)
    ax.set_ylim(0, max(with_srs) * 1.18)
    ax.set_title("(b) Net OOS Sharpe Ratio Value-Add", fontsize=11, fontweight="bold")
    ax.set_ylabel("Annualized Sharpe Ratio")
    ax.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "global_factor_value_add.png"), dpi=150)
    plt.close()


def plot_doy_response_curves(ret_df: pd.DataFrame, vol_df: pd.DataFrame, features_df: pd.DataFrame, sector_map: dict, results_dir: str, bandwidth: float = 0.50, latency: int = 2):
    plt.style.use("seaborn-v0_8-whitegrid")
    pooled_groups = {
        "Bond Sector": [c for c, s in sector_map.items() if s == "Bond"],
        "Commodity Sector": [c for c, s in sector_map.items() if s in ("Agriculture", "Energy", "Metal")],
        "Currency Sector": [c for c, s in sector_map.items() if s == "Currency"],
        "Equity Sector": [c for c, s in sector_map.items() if s == "Equity"],
    }

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    doy_grid = np.arange(366, dtype=float)
    D2_doy = (doy_grid[:, None] - doy_grid[None, :]) ** 2
    horizon_styles = [(1, "daily", "-", "#1f77b4"), (5, "weekly", "-.", "#ff7f0e"), (21, "monthly", "--", "#2ca02c")]

    for ax, (gname, cols) in zip(axes.flatten(), pooled_groups.items()):
        for m, hlabel, ls, clr in horizon_styles:
            x_list, y_list = [], []
            for col in cols:
                r_clean = ret_df[col].dropna()
                v_clean = vol_df.loc[r_clean.index, col].dropna()
                cidx = r_clean.index.intersection(v_clean.index)
                y_arr = compute_forward_target(r_clean.loc[cidx].values, v_clean.loc[cidx].values, m, latency)
                vmask = ~np.isnan(y_arr)
                if vmask.sum() < 100:
                    continue
                y_v = y_arr[vmask]
                y_v = (y_v - y_v.mean()) / y_v.std()
                x_v = features_df.loc[cidx, "day_of_year"].values[vmask]
                x_list.append(x_v)
                y_list.append(y_v)
            x_all = np.concatenate(x_list)
            y_all = np.concatenate(y_list)
            x_std = x_all.std()
            K = np.exp(-0.5 * D2_doy / ((bandwidth * x_std) ** 2))
            cnt = np.bincount(x_all, minlength=366)
            sm_y = np.bincount(x_all, weights=y_all, minlength=366)
            curve = np.divide(K @ sm_y, K @ cnt, out=np.zeros(366), where=(K @ cnt) > 0)
            ax.plot(doy_grid, curve, label=hlabel, linestyle=ls, color=clr, linewidth=1.8)
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.6)
        ax.set_title(gname, fontsize=11, fontweight="bold")
        ax.set_xlabel("Day of Year")
        ax.set_ylabel("Forward Vol-Adjusted Returns (z)")
        ax.legend(frameon=True, fontsize=9)

    plt.suptitle("Day-of-Year Nadaraya-Watson Seasonality Response Curves (Full Sample 1970-2024)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "seasonality_response_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()
