import numpy as np
import pandas as pd
import yfinance as yf

def fetch_stock_data(ticker_symbol: str, period: str = "5y") -> pd.DataFrame:
    """Fetch historical daily OHLCV price data for a single stock."""
    stock = yf.Ticker(ticker_symbol)
    data = stock.history(period=period)
    data["Daily Return"] = data["Close"].pct_change()
    data["Cumulative Return"] = (1 + data["Daily Return"]).cumprod()
    return data

def fetch_universe_prices(tickers: list[str], period: str = "3y") -> pd.DataFrame:
    """Batch download adjusted close prices across a ticker universe."""
    data = yf.download(tickers, period=period, auto_adjust=True)["Close"]
    return data.dropna()

def compute_risk_metrics(returns_series: pd.Series, risk_free_rate: float = 0.07) -> dict:
    """Compute annualized return, volatility, Sharpe, Sortino, and 95% VaR."""
    clean_returns = returns_series.dropna()
    ann_return = clean_returns.mean() * 252
    ann_volatility = clean_returns.std() * np.sqrt(252)
    
    neg_returns = clean_returns[clean_returns < 0]
    downside_vol = neg_returns.std() * np.sqrt(252)
    
    sharpe = (ann_return - risk_free_rate) / ann_volatility if ann_volatility != 0 else np.nan
    sortino = (ann_return - risk_free_rate) / downside_vol if downside_vol != 0 else np.nan
    var_95 = np.percentile(clean_returns, 5)
    
    return {
        "Annual Return": ann_return,
        "Annual Volatility": ann_volatility,
        "Downside Volatility": downside_vol,
        "Sharpe Ratio": sharpe,
        "Sortino Ratio": sortino,
        "1-Day 95% VaR": var_95
    }