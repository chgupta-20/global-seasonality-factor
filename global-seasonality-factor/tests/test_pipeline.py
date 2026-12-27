import numpy as np
import pandas as pd

from src.features import build_calendar_features, compute_ewma_vol, compute_forward_target
from src.walk_forward import run_walk_forward_seasonality
from src.backtest import run_backtest


def _synthetic_returns(n_years: int = 14, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1990-01-01", periods=252 * n_years)
    data = rng.normal(0.0002, 0.01, size=(len(idx), 2))
    return pd.DataFrame(data, index=idx, columns=["MKT_A", "MKT_B"])


def test_calendar_feature_bounds():
    idx = pd.bdate_range("2000-01-01", "2004-12-31")
    feats = build_calendar_features(idx)
    assert feats["day_of_week"].between(0, 4).all()
    assert feats["day_of_month"].between(0, 30).all()
    assert feats["day_of_quarter"].between(0, 92).all()
    assert feats["day_of_half_year"].between(0, 184).all()
    assert feats["day_of_year"].between(0, 365).all()


def test_forward_target_latency_and_horizon():
    r = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    v = np.array([0.01, 0.01, 0.01, 0.01, 0.01])
    y = compute_forward_target(r, v, m=2, latency=2)
    # At t=0: (r[2]/v[0] + r[3]/v[1]) / sqrt(2) = (3 + 4) / sqrt(2)
    expected_0 = (3.0 + 4.0) / np.sqrt(2.0)
    assert np.isclose(y[0], expected_0)
    assert np.isnan(y[-1]) and np.isnan(y[-2])


def test_no_lookahead_leakage_in_walk_forward():
    ret_base = _synthetic_returns(n_years=13, seed=7)
    ret_shocked = ret_base.copy()
    # Shock returns strictly in the final year (2002)
    ret_shocked.loc["2002-01-01":] = ret_shocked.loc["2002-01-01":] * 5.0 + 0.05

    feats = build_calendar_features(ret_base.index)
    vol_base = compute_ewma_vol(ret_base, span=40)
    vol_shocked = compute_ewma_vol(ret_shocked, span=40)

    _, ens_base = run_walk_forward_seasonality(
        ret_base, vol_base, feats, min_train_years=10, oos_start_year=2000
    )
    _, ens_shocked = run_walk_forward_seasonality(
        ret_shocked, vol_shocked, feats, min_train_years=10, oos_start_year=2000
    )

    # All predictions prior to 2002 must be bit-for-bit identical
    pre_base = ens_base.loc[:"2001-12-31"].dropna()
    pre_shocked = ens_shocked.loc[:"2001-12-31"].dropna()
    assert len(pre_base) > 0
    pd.testing.assert_frame_equal(pre_base, pre_shocked)


def test_backtest_volatility_targeting_and_costs():
    ret = _synthetic_returns(n_years=12, seed=99)
    pos = pd.DataFrame(1.0, index=ret.index, columns=ret.columns)
    cost = pd.DataFrame(0.0005, index=ret.index, columns=ret.columns)
    sector_map = {"MKT_A": "Equity", "MKT_B": "Bond"}

    res = run_backtest(pos, ret, cost, sector_map, oos_start="1995-01-01", latency=2, target_vol=0.20)
    ann_vol = res["gross"].std() * np.sqrt(252)
    assert np.isclose(ann_vol, 0.20, atol=1e-6)
    assert (res["net"] <= res["gross"] + 1e-12).all()
