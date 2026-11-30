import numpy as np
import pandas as pd
import yfinance as yf

def compute_factor_rankings(universe_tickers: list[str]) -> pd.DataFrame:
    """Compute Z-score factor rankings across style pillars: Value, Quality, Growth, Momentum, Risk."""
    raw_metrics = []
    
    # Download 1-year historical prices for Momentum & Risk
    price_data = yf.download(universe_tickers, period="1y", auto_adjust=True)["Close"]
    daily_returns = price_data.pct_change().dropna()
    
    for ticker in universe_tickers:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        pe = info.get("trailingPE", np.nan)
        pb = info.get("priceToBook", np.nan)
        roe = info.get("returnOnEquity", np.nan)
        growth = info.get("revenueGrowth", np.nan)
        
        t_returns = daily_returns[ticker] if ticker in daily_returns.columns else pd.Series(dtype=float)
        volatility = t_returns.std() * np.sqrt(252) if len(t_returns) > 0 else np.nan
        
        t_prices = price_data[ticker].dropna() if ticker in price_data.columns else pd.Series(dtype=float)
        momentum_6m = (t_prices.iloc[-1] / t_prices.iloc[-126] - 1) if len(t_prices) >= 126 else np.nan
        
        raw_metrics.append({
            "Ticker": ticker.replace(".NS", ""),
            "P/E": pe,
            "P/B": pb,
            "ROE": roe,
            "Revenue Growth": growth,
            "6M Momentum": momentum_6m,
            "Volatility": volatility
        })
        
    df_raw = pd.DataFrame(raw_metrics).set_index("Ticker")
    df_filled = df_raw.fillna(df_raw.mean(numeric_only=True))
    
    z_scores = pd.DataFrame(index=df_raw.index)
    z_scores["Value_PE"] = -(df_filled["P/E"] - df_filled["P/E"].mean()) / df_filled["P/E"].std()
    z_scores["Value_PB"] = -(df_filled["P/B"] - df_filled["P/B"].mean()) / df_filled["P/B"].std()
    z_scores["Quality_ROE"] = (df_filled["ROE"] - df_filled["ROE"].mean()) / df_filled["ROE"].std()
    z_scores["Growth_Rev"] = (df_filled["Revenue Growth"] - df_filled["Revenue Growth"].mean()) / df_filled["Revenue Growth"].std()
    z_scores["Momentum"] = (df_filled["6M Momentum"] - df_filled["6M Momentum"].mean()) / df_filled["6M Momentum"].std()
    z_scores["Risk_Vol"] = -(df_filled["Volatility"] - df_filled["Volatility"].mean()) / df_filled["Volatility"].std()
    
    z_scores["Composite Score"] = z_scores.mean(axis=1)
    z_scores["Factor Rank"] = z_scores["Composite Score"].rank(ascending=False)
    
    return z_scores.sort_values("Factor Rank")