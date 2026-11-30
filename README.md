# Quantitative Equity Research & Portfolio Intelligence Platform

A Python-based equity research platform integrating fundamental valuation, multi-factor analysis, portfolio optimization, and historical backtesting.

## Architecture
- `app.py` — Interactive Streamlit web dashboard
- `src/` — Modular quantitative engines (`data_loader.py`, `fundamentals.py`, `valuation.py`, `factors.py`, `portfolio.py`, `backtest.py`)
- `notebooks/` — Step-by-step Jupyter research notebooks (`01_market_data.ipynb` to `05_backtester.ipynb`)
- `data/` — Processed cross-sectional factor rankings (`factor_scores.csv`)

## Methodology & Quantitative Models
- **Risk Analytics**: Annualized Volatility ($\sigma \sqrt{252}$), Beta ($\frac{\text{Cov}(R_i, R_m)}{\text{Var}(R_m)}$), Sharpe Ratio, Sortino Ratio, Maximum Drawdown, and 1-Day 95% Value at Risk ($\text{VaR}_{95\%}$).
- **Intrinsic & Relative Valuation**: 5-year Free Cash Flow (FCF) projection, CAPM-based WACC, Gordon Growth Terminal Value, $5 \times 4$ WACC-vs.-Growth sensitivity matrix, and sector peer multiples ($P/E$, $EV/EBITDA$, $P/B$, $P/S$).
- **Multi-Factor Scoring**: Cross-sectional Z-score normalization ($Z_i = \frac{x_i - \mu}{\sigma}$) across Value, Quality, Growth, Momentum, and Risk pillars.
- **Portfolio Optimization**: Markowitz Mean-Variance optimization (Maximum Sharpe, Minimum Volatility, and 50-point Efficient Frontier) via `scipy.optimize`.
- **Historical Backtesting**: Equal-weighted top-factor portfolio evaluated against the NIFTY 50 (`^NSEI`) benchmark using CAGR, Sharpe Ratio, and Maximum Drawdown.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
