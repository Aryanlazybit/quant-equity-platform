import numpy as np
import pandas as pd
import yfinance as yf


def run_factor_backtest(
    top_tickers: list[str],
    benchmark_ticker: str = "^NSEI",
    period: str = "3y",
) -> tuple[pd.DataFrame, dict]:
    """Execute historical factor backtest and compute CAGR, Sharpe, and Max Drawdown."""
    tickers_ns = [f"{t}.NS" if not t.endswith(".NS") else t for t in top_tickers]
    all_tickers = tickers_ns + [benchmark_ticker]

    data = yf.download(all_tickers, period=period, auto_adjust=True)["Close"].dropna()
    stock_prices = data[tickers_ns]
    benchmark_prices = data[benchmark_ticker]

    portfolio_val = [100000.0]
    bench_val = [100000.0]
    dates = [stock_prices.index[0]]

    for i in range(1, len(stock_prices)):
        current_date = stock_prices.index[i]

        daily_stock_ret = stock_prices.iloc[i] / stock_prices.iloc[i - 1] - 1
        daily_bench_ret = benchmark_prices.iloc[i] / benchmark_prices.iloc[i - 1] - 1

        strat_ret = daily_stock_ret.mean()

        portfolio_val.append(portfolio_val[-1] * (1 + strat_ret))
        bench_val.append(bench_val[-1] * (1 + daily_bench_ret))
        dates.append(current_date)

    perf_df = pd.DataFrame(
        {
            "Factor Strategy": portfolio_val,
            "NIFTY 50 Benchmark": bench_val,
        },
        index=dates,
    )

    n_years = (perf_df.index[-1] - perf_df.index[0]).days / 365.25
    strat_cagr = (perf_df["Factor Strategy"].iloc[-1] / perf_df["Factor Strategy"].iloc[0]) ** (1 / n_years) - 1
    bench_cagr = (perf_df["NIFTY 50 Benchmark"].iloc[-1] / perf_df["NIFTY 50 Benchmark"].iloc[0]) ** (1 / n_years) - 1

    strat_daily = perf_df["Factor Strategy"].pct_change().dropna()
    bench_daily = perf_df["NIFTY 50 Benchmark"].pct_change().dropna()
    rf = 0.07

    strat_sharpe = (strat_daily.mean() * 252 - rf) / (strat_daily.std() * np.sqrt(252))
    bench_sharpe = (bench_daily.mean() * 252 - rf) / (bench_daily.std() * np.sqrt(252))

    strat_dd = (perf_df["Factor Strategy"] / perf_df["Factor Strategy"].cummax() - 1).min()
    bench_dd = (perf_df["NIFTY 50 Benchmark"] / perf_df["NIFTY 50 Benchmark"].cummax() - 1).min()

    metrics = {
        "Strategy CAGR": strat_cagr,
        "Benchmark CAGR": bench_cagr,
        "Strategy Sharpe": strat_sharpe,
        "Benchmark Sharpe": bench_sharpe,
        "Strategy Max DD": strat_dd,
        "Benchmark Max DD": bench_dd,
    }

    return perf_df, metrics