import numpy as np
import pandas as pd
from scipy.optimize import minimize


def portfolio_performance(
    weights: np.ndarray,
    annual_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    risk_free_rate: float = 0.07,
) -> tuple[float, float, float]:
    p_return = np.dot(weights, annual_returns)
    p_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (p_return - risk_free_rate) / p_volatility
    return p_return, p_volatility, sharpe


def optimize_portfolio(
    returns_df: pd.DataFrame,
    risk_free_rate: float = 0.07,
    num_frontier_points: int = 40,
) -> dict:
    annual_returns = returns_df.mean() * 252
    cov_matrix = returns_df.cov() * 252
    num_assets = len(annual_returns)

    init_weights = np.array([1.0 / num_assets] * num_assets)
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    sum_constraint = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

    def neg_sharpe(w):
        return -portfolio_performance(w, annual_returns, cov_matrix, risk_free_rate)[2]

    def port_vol(w):
        return portfolio_performance(w, annual_returns, cov_matrix, risk_free_rate)[1]

    max_sharpe_res = minimize(
        neg_sharpe, init_weights, method="SLSQP", bounds=bounds, constraints=sum_constraint
    )
    min_vol_res = minimize(
        port_vol, init_weights, method="SLSQP", bounds=bounds, constraints=sum_constraint
    )

    target_returns = np.linspace(annual_returns.min(), annual_returns.max(), num_frontier_points)
    frontier_vols = []

    for target in target_returns:
        constraints = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1},
            {"type": "eq", "fun": lambda w: np.dot(w, annual_returns) - target},
        )
        res = minimize(port_vol, init_weights, method="SLSQP", bounds=bounds, constraints=constraints)
        frontier_vols.append(res.fun if res.success else np.nan)

    clean_tickers = [t.replace(".NS", "") for t in returns_df.columns]
    weights_df = pd.DataFrame(
        {
            "Max Sharpe Weight": max_sharpe_res.x,
            "Min Volatility Weight": min_vol_res.x,
        },
        index=clean_tickers,
    )

    return {
        "Weights": weights_df,
        "Max Sharpe Performance": portfolio_performance(
            max_sharpe_res.x, annual_returns, cov_matrix, risk_free_rate
        ),
        "Min Vol Performance": portfolio_performance(
            min_vol_res.x, annual_returns, cov_matrix, risk_free_rate
        ),
        "Frontier Returns": target_returns,
        "Frontier Volatilities": np.array(frontier_vols),
    }