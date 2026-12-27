import numpy as np
import pandas as pd
import statsmodels.api as sm


def build_benchmark_positions(
    ret_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    carry_df: pd.DataFrame,
    active_mask: pd.DataFrame,
    carry_smooth_span: int = 20,
    lookback: int = 252,
):
    carry_pos = pd.DataFrame(index=ret_df.index, columns=ret_df.columns, dtype=float)
    mom_pos = pd.DataFrame(index=ret_df.index, columns=ret_df.columns, dtype=float)
    skew_pos = pd.DataFrame(index=ret_df.index, columns=ret_df.columns, dtype=float)

    for col in ret_df.columns:
        r_clean = ret_df[col].dropna()
        v_clean = vol_df.loc[r_clean.index, col]
        c_clean = carry_df[col].reindex(r_clean.index).ffill(limit=5)

        mom_sig = r_clean.rolling(lookback, min_periods=200).mean() / r_clean.rolling(lookback, min_periods=200).std()
        skew_sig = -r_clean.rolling(lookback, min_periods=200).skew()
        c_sm = c_clean.ewm(span=carry_smooth_span, min_periods=5).mean()
        carry_sig = (c_sm / (v_clean * np.sqrt(252))).clip(-3.0, 3.0)

        mom_pos.loc[r_clean.index, col] = mom_sig / v_clean
        skew_pos.loc[r_clean.index, col] = skew_sig / v_clean
        carry_pos.loc[r_clean.index, col] = carry_sig / v_clean

    return (
        carry_pos.where(active_mask),
        mom_pos.where(active_mask),
        skew_pos.where(active_mask),
    )


def run_multifactor_regression(season_res: dict, carry_gross: pd.Series, mom_gross: pd.Series, skew_gross: pd.Series) -> pd.DataFrame:
    X = pd.DataFrame({
        "Carry": carry_gross,
        "Momentum": mom_gross,
        "Skew": skew_gross,
    })
    X_const = sm.add_constant(X)

    rows = []
    for sec in sorted(season_res["sector_gross"].columns):
        y = season_res["sector_gross"][sec]
        mod = sm.OLS(y, X_const).fit()
        p = mod.pvalues["const"]
        stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
        rows.append({
            "Sector": sec,
            "Ann Alpha": f"{mod.params['const']*252:.2%}{stars} ({mod.bse['const']*252:.2%})",
            "Carry": round(mod.params["Carry"], 4),
            "Momentum": round(mod.params["Momentum"], 4),
            "Skew": round(mod.params["Skew"], 4),
            "R2": round(mod.rsquared, 4),
        })

    mod_p = sm.OLS(season_res["gross"], X_const).fit()
    p = mod_p.pvalues["const"]
    stars = "***" if p < 0.01 else ("**" if p < 0.05 else ("*" if p < 0.10 else ""))
    rows.append({
        "Sector": "Portfolio",
        "Ann Alpha": f"{mod_p.params['const']*252:.2%}{stars} ({mod_p.bse['const']*252:.2%})",
        "Carry": round(mod_p.params["Carry"], 4),
        "Momentum": round(mod_p.params["Momentum"], 4),
        "Skew": round(mod_p.params["Skew"], 4),
        "R2": round(mod_p.rsquared, 4),
    })
    return pd.DataFrame(rows)
