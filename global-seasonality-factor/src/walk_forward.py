import numpy as np
import pandas as pd
from .features import FEATURE_HORIZONS, FEAT_MAX, compute_forward_target


def run_walk_forward_seasonality(
    ret_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    features_df: pd.DataFrame,
    bandwidth: float = 0.50,
    latency: int = 2,
    min_train_years: int = 10,
    oos_start_year: int = 1995,
):
    feat_positions = {
        f: pd.DataFrame(index=ret_df.index, columns=ret_df.columns, dtype=float)
        for f in FEATURE_HORIZONS
    }
    ensemble_positions = pd.DataFrame(index=ret_df.index, columns=ret_df.columns, dtype=float)

    grids = {f: np.arange(M, dtype=float) for f, M in FEAT_MAX.items()}
    grid_diff2 = {f: (g[:, None] - g[None, :]) ** 2 for f, g in grids.items()}
    all_horizons = sorted({m for hs in FEATURE_HORIZONS.values() for m in hs})

    for col in ret_df.columns:
        r_clean = ret_df[col].dropna()
        v_clean = vol_df.loc[r_clean.index, col].dropna()
        common_idx = r_clean.index.intersection(v_clean.index)
        r_vals = r_clean.loc[common_idx].values
        v_vals = v_clean.loc[common_idx].values

        if len(r_vals) < 252 * min_train_years:
            continue

        min_oos_year = max(oos_start_year, common_idx[0].year + min_train_years)
        year_arr = common_idx.year.values
        oos_years = [y for y in np.unique(year_arr) if y >= min_oos_year]
        if not oos_years:
            continue

        y_by_m = {m: compute_forward_target(r_vals, v_vals, m, latency) for m in all_horizons}
        feats_col = features_df.loc[common_idx]
        ens_signals = []

        for feat_name, horizons in FEATURE_HORIZONS.items():
            x_int = feats_col[feat_name].values
            M = FEAT_MAX[feat_name]
            D2 = grid_diff2[feat_name]
            H = len(horizons)
            oos_preds_mat = np.full((len(common_idx), H), np.nan)

            for yr in oos_years:
                test_pos = np.where(year_arr == yr)[0]
                if len(test_pos) == 0:
                    continue
                test_start = test_pos[0]
                if test_start < 252 * min_train_years * 0.7:
                    continue

                x_std = x_int[:test_start].std()
                if x_std == 0:
                    continue
                K = np.exp(-0.5 * D2 / ((bandwidth * x_std) ** 2))

                counts_mat = np.zeros((M, H))
                sums_mat = np.zeros((M, H))
                valid_h = np.zeros(H, dtype=bool)

                for hi, m in enumerate(horizons):
                    train_end = test_start - (m + 1)
                    if train_end <= 0:
                        continue
                    y_tr = y_by_m[m][:train_end]
                    vmask = ~np.isnan(y_tr)
                    if vmask.sum() < 252 * min_train_years * 0.7:
                        continue
                    y_v = y_tr[vmask]
                    y_std = y_v.std()
                    if y_std == 0:
                        continue
                    s_v = (y_v - y_v.mean()) / y_std
                    x_v = x_int[:train_end][vmask]
                    counts_mat[:, hi] = np.bincount(x_v, minlength=M)
                    sums_mat[:, hi] = np.bincount(x_v, weights=s_v, minlength=M)
                    valid_h[hi] = True

                if not valid_h.any():
                    continue

                num = K @ sums_mat
                den = K @ counts_mat
                pred_grid = np.divide(num, den, out=np.zeros_like(den), where=den > 0)
                x_te = x_int[test_pos]
                for hi in range(H):
                    if valid_h[hi]:
                        oos_preds_mat[test_pos, hi] = pred_grid[x_te, hi]

            feat_pair_list = []
            for hi, m in enumerate(horizons):
                s_pred = pd.Series(oos_preds_mat[:, hi], index=common_idx)
                sm_pred = s_pred.rolling(window=m, min_periods=1).mean()
                feat_pair_list.append(sm_pred)
                if feat_name != "day_of_week":
                    ens_signals.append(sm_pred)

            feat_avg = pd.concat(feat_pair_list, axis=1).mean(axis=1)
            feat_positions[feat_name].loc[common_idx, col] = feat_avg / v_vals

        if ens_signals:
            ens_avg = pd.concat(ens_signals, axis=1).mean(axis=1)
            ensemble_positions.loc[common_idx, col] = ens_avg / v_vals

    return feat_positions, ensemble_positions
