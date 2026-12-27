import numpy as np
import pandas as pd


def sharpe_ratio(ret: pd.Series) -> float:
    return float((ret.mean() / ret.std()) * np.sqrt(252)) if ret.std() > 0 else np.nan


def run_backtest(
    pos_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    sector_map: dict,
    oos_start: str = "1995-01-01",
    latency: int = 2,
    target_vol: float = 0.20,
) -> dict:
    exec_pos = pos_df.ffill(limit=5).shift(latency).loc[oos_start:]
    r_oos = ret_df.loc[oos_start:].fillna(0.0)
    c_oos = cost_df.loc[oos_start:].ffill().fillna(0.0)

    n_active = exec_pos.notna().sum(axis=1).replace(0, np.nan)
    w_raw = exec_pos.div(n_active, axis=0).fillna(0.0)

    gross_raw = (w_raw * r_oos).sum(axis=1).loc[n_active.notna()]
    ann_vol = gross_raw.std() * np.sqrt(252)
    scale = target_vol / ann_vol if ann_vol > 0 else 1.0

    gross_ret = gross_raw * scale
    w_scaled = w_raw.loc[gross_ret.index] * scale

    delta_w = w_scaled.diff().abs().fillna(0.0)
    daily_cost = (delta_w * c_oos.loc[gross_ret.index]).sum(axis=1)
    net_ret = gross_ret - daily_cost

    sector_gross = {}
    for sec in sorted(set(sector_map.values())):
        cols = [c for c in w_scaled.columns if sector_map.get(c) == sec]
        sector_gross[sec] = (w_scaled[cols] * r_oos.loc[gross_ret.index, cols]).sum(axis=1)

    return {
        "gross": gross_ret,
        "net": net_ret,
        "turnover": delta_w.sum(axis=1),
        "cost": daily_cost,
        "sector_gross": pd.DataFrame(sector_gross),
        "weights": w_scaled,
    }
