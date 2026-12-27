# Global Seasonality Factor Investing (Replication)

Walk-forward Python replication of **"Global Seasonality Factor Investing"** (Butler, Butler, & Zawadzki, ReSolve Asset Management, *arXiv:2611.15657v1*, Nov 2026) across 49 global futures markets (1970–2024).

## Overview
This project implements market-level non-parametric **Nadaraya-Watson Gaussian kernel regression** ($b = 0.50$) to forecast forward volatility-adjusted returns across five calendar seasonality features:
- **Day-of-Week** (`0–4`)
- **Day-of-Month** (`0–30`)
- **Day-of-Quarter** (`0–91`)
- **Day-of-Half-Year** (`0–182`)
- **Day-of-Year** (`0–365`)

All models are evaluated using **annual expanding walk-forward training** (10-year minimum warmup per market), an $(m + 1)$-day embargo to prevent label leakage, execution latency $l = 2$, $m$-day forecast smoothing, inverse-volatility sizing, and realistic Table A1 transaction costs.

## Empirical Results (Out-of-Sample: 1995–2024, 20% Target Vol)

| Factor | Gross Ann. Return | Gross Sharpe | Net Ann. Return | Net Sharpe | Avg Daily Turnover |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Day-of-Week | 11.63% | 0.58 | -89.98% | -4.41 | 570.59% |
| Day-of-Month | 14.40% | 0.72 | -15.80% | -0.79 | 214.31% |
| Day-of-Quarter | 4.50% | 0.22 | -5.38% | -0.27 | 64.34% |
| Day-of-Half-Year | 8.50% | 0.42 | 4.29% | 0.21 | 25.52% |
| Day-of-Year | 10.14% | 0.51 | 7.48% | 0.37 | 19.66% |
| **Seasonality Ensemble** | **13.30%** | **0.67** | **8.94%** | **0.45** | **30.23%** |
| Carry (20d EWMA) | 10.97% | 0.55 | 5.66% | 0.28 | 38.96% |
| Momentum (252d) | 19.68% | 0.98 | 14.62% | 0.73 | 33.84% |
| Skewness (252d) | 14.02% | 0.70 | 10.63% | 0.53 | 23.89% |

### Key Findings
- **Transaction Cost Asymmetry:** Fast anomalies (`Day-of-Week`, `Day-of-Month`) generate strong gross alpha (0.58–0.72 Sharpe) but collapse net of costs due to extreme turnover (-4.41 and -0.79 net Sharpe). Slower anomalies (`Day-of-Half-Year`, `Day-of-Year`) survive costs cleanly.
- **Uncorrelated Alpha:** The Seasonality Ensemble (excluding Day-of-Week) produces **12.15% annualized gross alpha** ($p < 0.01$, $R^2 = 0.0033$) against Carry, Momentum, and Skewness, with pairwise factor correlations all **below 0.05** (`Carry`: 0.045, `Momentum`: 0.048, `Skew`: 0.021).
- **Portfolio Value-Add:** Adding the Seasonality Ensemble as an equal-weight 4th pillar to a Global Factor Portfolio (Carry + Momentum + Skewness) improves full-period net Sharpe from **0.73 to 0.83 (+14.3%)**, and by **+39.0%** during 2005–2014.

![Seasonality Ensemble Performance](results/seasonality_ensemble_performance.png)
![Global Factor Portfolio Value-Add](results/global_factor_value_add.png)
![Day-of-Year Response Curves](results/seasonality_response_curves.png)

## Dataset & Attribution
Futures data is derived from [`pysystemtrade`](https://github.com/pst-group/pysystemtrade) (GPL-3.0), covering 49 of the 50 Table A1 futures markets (Palm Oil unavailable). Carry uses a two-contract annualized approximation (smoothed with a 20-day EWMA to reduce roll noise) rather than the paper's 1–12 month pairwise average.

## Quick Start
```bash
pip install -r requirements.txt
# Place the 4 CSV files inside data/
python run_experiment.py
```

## License
Distributed under the GNU General Public License v3.0 (see `LICENSE`).
