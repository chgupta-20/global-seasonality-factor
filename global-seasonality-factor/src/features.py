import numpy as np
import pandas as pd


FEATURE_HORIZONS = {
    "day_of_week":      [1],
    "day_of_month":     [1, 5],
    "day_of_quarter":   [1, 5, 21, 42],
    "day_of_half_year": [1, 5, 21, 42, 63, 84, 105],
    "day_of_year":      [1, 5, 21, 42, 63, 84, 105, 126],
}

FEAT_MAX = {
    "day_of_week": 5,
    "day_of_month": 31,
    "day_of_quarter": 93,
    "day_of_half_year": 185,
    "day_of_year": 366,
}


def build_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    quarter_start = index.to_period("Q").start_time
    half_year_start = pd.to_datetime(
        [f"{d.year}-01-01" if d.month <= 6 else f"{d.year}-07-01" for d in index]
    )
    return pd.DataFrame({
        "day_of_week":      index.dayofweek.astype(np.int32),
        "day_of_month":     (index.day - 1).astype(np.int32),
        "day_of_quarter":   (index - quarter_start).days.astype(np.int32),
        "day_of_half_year": (index - half_year_start).days.astype(np.int32),
        "day_of_year":      (index.dayofyear - 1).astype(np.int32),
    }, index=index)


def compute_ewma_vol(ret_df: pd.DataFrame, span: int = 40) -> pd.DataFrame:
    vol_df = pd.DataFrame(index=ret_df.index, columns=ret_df.columns, dtype=float)
    for col in ret_df.columns:
        s = ret_df[col].dropna()
        v = s.ewm(span=span, min_periods=span).std()
        vol_df.loc[v.index, col] = v
    return vol_df


def compute_forward_target(r_vals: np.ndarray, v_vals: np.ndarray, m: int, latency: int = 2) -> np.ndarray:
    n = len(r_vals)
    ratio = np.full(n, np.nan)
    if n > latency:
        ratio[:-latency] = r_vals[latency:] / v_vals[:-latency]

    valid = ~np.isnan(ratio)
    cs_val = np.concatenate([[0.0], np.cumsum(np.where(valid, ratio, 0.0))])
    cs_cnt = np.concatenate([[0], np.cumsum(valid.astype(np.int32))])

    y = np.full(n, np.nan)
    if n >= m:
        win_sum = cs_val[m:] - cs_val[:-m]
        win_cnt = cs_cnt[m:] - cs_cnt[:-m]
        y[:n - m + 1] = np.where(win_cnt == m, win_sum / np.sqrt(m), np.nan)
    return y
