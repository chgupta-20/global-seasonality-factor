import os
import numpy as np
import pandas as pd

from src.features import build_calendar_features, compute_ewma_vol
from src.walk_forward import run_walk_forward_seasonality
from src.factors import build_benchmark_positions, run_multifactor_regression
from src.backtest import run_backtest, sharpe_ratio
from src.plotting import (
    SUBPERIODS,
    plot_ensemble_performance,
    plot_global_factor_value_add,
    plot_doy_response_curves,
)


DATA_DIR = "data"
RESULTS_DIR = "results"
TARGET_VOL = 0.20
BANDWIDTH = 0.50
LATENCY = 2


def load_dataset(data_dir: str):
    ret = pd.read_csv(os.path.join(data_dir, "daily_returns.csv"), index_col=0, parse_dates=True)
    carry = pd.read_csv(os.path.join(data_dir, "carry_annualised.csv"), index_col=0, parse_dates=True).reindex(ret.index)
    cost = pd.read_csv(os.path.join(data_dir, "cost_per_side.csv"), index_col=0, parse_dates=True).reindex(ret.index)
    mapping = pd.read_csv(os.path.join(data_dir, "table_a1_mapping.csv"))

    sector_map = {}
    for _, row in mapping.iterrows():
        if row["available"]:
            sec = "Agriculture" if row["sector"] in ("Grain", "Soft") else row["sector"]
            sector_map[row["repo"]] = sec
    return ret, carry, cost, sector_map


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ret, carry, cost, sector_map = load_dataset(DATA_DIR)

    features_df = build_calendar_features(ret.index)
    vol_df = compute_ewma_vol(ret, span=40)

    print("Running walk-forward Nadaraya-Watson seasonality models...")
    feat_pos, ens_pos = run_walk_forward_seasonality(
        ret, vol_df, features_df, bandwidth=BANDWIDTH, latency=LATENCY
    )

    active_mask = ens_pos.notna()
    carry_pos, mom_pos, skew_pos = build_benchmark_positions(ret, vol_df, carry, active_mask)

    portfolios = {}
    for name, p_df in [
        ("Day-of-Week", feat_pos["day_of_week"]),
        ("Day-of-Month", feat_pos["day_of_month"]),
        ("Day-of-Quarter", feat_pos["day_of_quarter"]),
        ("Day-of-Half-Year", feat_pos["day_of_half_year"]),
        ("Day-of-Year", feat_pos["day_of_year"]),
        ("Seasonality Ensemble", ens_pos),
        ("Carry", carry_pos),
        ("Momentum", mom_pos),
        ("Skewness", skew_pos),
    ]:
        portfolios[name] = run_backtest(p_df, ret, cost, sector_map, target_vol=TARGET_VOL)

    summary_rows = []
    for name, res in portfolios.items():
        g, n = res["gross"], res["net"]
        summary_rows.append({
            "Factor": name,
            "Gross AnnRet": f"{g.mean()*252:.2%}",
            "Gross Sharpe": round(sharpe_ratio(g), 2),
            "Net AnnRet": f"{n.mean()*252:.2%}",
            "Net Sharpe": round(sharpe_ratio(n), 2),
            "Avg Daily Turnover": f"{res['turnover'].mean():.2%}",
            "Ann Cost": f"{res['cost'].mean()*252:.2%}",
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "performance_summary.csv"), index=False)
    print("\n=== PERFORMANCE SUMMARY (1995-2024) ===")
    print(summary_df.to_string(index=False))

    sub_rows = []
    for name in ["Carry", "Momentum", "Skewness", "Seasonality Ensemble"]:
        row = {"Factor": name}
        for plabel, s, e in SUBPERIODS:
            row[plabel] = round(sharpe_ratio(portfolios[name]["net"].loc[s:e]), 2)
        sub_rows.append(row)
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(os.path.join(RESULTS_DIR, "subperiod_net_sharpe.csv"), index=False)
    print("\n=== SUB-PERIOD NET SHARPE RATIOS ===")
    print(sub_df.to_string(index=False))

    base_net = (portfolios["Carry"]["net"] + portfolios["Momentum"]["net"] + portfolios["Skewness"]["net"]) / 3.0
    with_season_net = (
        portfolios["Carry"]["net"]
        + portfolios["Momentum"]["net"]
        + portfolios["Skewness"]["net"]
        + portfolios["Seasonality Ensemble"]["net"]
    ) / 4.0
    base_net_20 = base_net * (TARGET_VOL / (base_net.std() * np.sqrt(252)))
    with_season_net_20 = with_season_net * (TARGET_VOL / (with_season_net.std() * np.sqrt(252)))

    va_rows = []
    for plabel, s, e in SUBPERIODS:
        sb = sharpe_ratio(base_net_20.loc[s:e])
        sw = sharpe_ratio(with_season_net_20.loc[s:e])
        pct = (sw / sb - 1) * 100 if sb > 0 else np.nan
        va_rows.append({
            "Period": plabel,
            "Base (C+M+S) Sharpe": round(sb, 2),
            "With Seasonality Sharpe": round(sw, 2),
            "Improvement (%)": f"{pct:+.1f}%",
        })
    va_df = pd.DataFrame(va_rows)
    va_df.to_csv(os.path.join(RESULTS_DIR, "global_factor_value_add.csv"), index=False)
    print("\n=== GLOBAL FACTOR PORTFOLIO VALUE-ADD (NET SHARPE) ===")
    print(va_df.to_string(index=False))

    reg_df = run_multifactor_regression(
        portfolios["Seasonality Ensemble"],
        portfolios["Carry"]["gross"],
        portfolios["Momentum"]["gross"],
        portfolios["Skewness"]["gross"],
    )
    reg_df.to_csv(os.path.join(RESULTS_DIR, "multifactor_regression.csv"), index=False)
    print("\n=== MULTI-FACTOR OLS REGRESSION (ENSEMBLE) ===")
    print(reg_df.to_string(index=False))

    corr_df = pd.DataFrame({
        "Carry": portfolios["Carry"]["gross"],
        "Momentum": portfolios["Momentum"]["gross"],
        "Skew": portfolios["Skewness"]["gross"],
        "Season": portfolios["Seasonality Ensemble"]["gross"],
    }).corr()
    corr_df.to_csv(os.path.join(RESULTS_DIR, "factor_correlations.csv"))
    print("\n=== FACTOR CORRELATIONS (GROSS) ===")
    print(corr_df.round(4).to_string())

    print("\nGenerating publication plots in results/...")
    plot_ensemble_performance(portfolios, RESULTS_DIR)
    plot_global_factor_value_add(base_net_20, with_season_net_20, RESULTS_DIR)
    plot_doy_response_curves(ret, vol_df, features_df, sector_map, RESULTS_DIR, bandwidth=BANDWIDTH, latency=LATENCY)
    print("Done! All 5 CSV tables and 3 PNG figures saved to results/.")


if __name__ == "__main__":
    main()
