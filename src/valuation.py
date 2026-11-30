import numpy as np
import pandas as pd
import yfinance as yf


def calculate_wacc(
    ticker_symbol: str,
    latest_debt: float,
    risk_free_rate: float = 0.07,
    equity_risk_premium: float = 0.06,
    tax_rate: float = 0.25,
) -> dict:
    stock = yf.Ticker(ticker_symbol)
    market_cap = stock.info.get("marketCap") or stock.fast_info["marketCap"]
    beta = stock.info.get("beta", 1.05)

    cost_of_equity = risk_free_rate + (beta * equity_risk_premium)

    try:
        interest_expense = abs(stock.financials.loc["Interest Expense"].iloc[0])
    except KeyError:
        interest_expense = latest_debt * 0.075

    cost_of_debt = interest_expense / latest_debt if latest_debt > 0 else 0.0

    total_capital = market_cap + latest_debt
    weight_equity = market_cap / total_capital
    weight_debt = latest_debt / total_capital

    wacc = (weight_equity * cost_of_equity) + (
        weight_debt * cost_of_debt * (1 - tax_rate)
    )

    return {
        "Market Cap": market_cap,
        "Beta": beta,
        "Cost of Equity": cost_of_equity,
        "Cost of Debt": cost_of_debt,
        "Weight Equity": weight_equity,
        "Weight Debt": weight_debt,
        "WACC": wacc,
    }


def run_dcf_valuation(
    ticker_symbol: str,
    latest_fcf: float,
    latest_debt: float,
    latest_cash: float,
    wacc: float,
    fcf_growth_rate: float = 0.08,
    terminal_growth_rate: float = 0.04,
    forecast_years: int = 5,
) -> dict:
    stock = yf.Ticker(ticker_symbol)
    shares_outstanding = stock.info.get("sharesOutstanding") or stock.fast_info["shares"]
    current_price = stock.history(period="5d")["Close"].iloc[-1]

    forecast_fcfs = []
    current_fcf = latest_fcf
    for _ in range(forecast_years):
        current_fcf = current_fcf * (1 + fcf_growth_rate)
        forecast_fcfs.append(current_fcf)

    discounted_fcfs = [
        fcf / ((1 + wacc) ** year)
        for year, fcf in enumerate(forecast_fcfs, start=1)
    ]
    sum_pv_fcfs = sum(discounted_fcfs)

    fcf_terminal = forecast_fcfs[-1] * (1 + terminal_growth_rate)
    terminal_value = fcf_terminal / (wacc - terminal_growth_rate)
    pv_terminal_value = terminal_value / ((1 + wacc) ** forecast_years)

    enterprise_value = sum_pv_fcfs + pv_terminal_value
    equity_value = enterprise_value - latest_debt + latest_cash
    intrinsic_value_per_share = equity_value / shares_outstanding

    return {
        "Shares Outstanding": shares_outstanding,
        "Forecast FCFs": forecast_fcfs,
        "Discounted FCFs": discounted_fcfs,
        "PV of FCFs": sum_pv_fcfs,
        "PV of Terminal Value": pv_terminal_value,
        "Enterprise Value": enterprise_value,
        "Equity Value": equity_value,
        "Intrinsic Value Per Share": intrinsic_value_per_share,
        "Current Price": current_price,
        "Upside": (intrinsic_value_per_share / current_price) - 1,
    }


def dcf_sensitivity_matrix(
    forecast_fcfs: list[float],
    latest_debt: float,
    latest_cash: float,
    shares_outstanding: float,
    wacc_range: list[float] = [0.09, 0.10, 0.11, 0.12, 0.13],
    growth_range: list[float] = [0.02, 0.03, 0.04, 0.05],
) -> pd.DataFrame:
    forecast_years = len(forecast_fcfs)
    matrix = []

    for w_val in wacc_range:
        row = []
        for g_val in growth_range:
            if w_val <= g_val:
                row.append(np.nan)
                continue

            pv_fcfs = sum(
                fcf / ((1 + w_val) ** year)
                for year, fcf in enumerate(forecast_fcfs, start=1)
            )
            tv = (forecast_fcfs[-1] * (1 + g_val)) / (w_val - g_val)
            pv_tv = tv / ((1 + w_val) ** forecast_years)

            eq_val = (pv_fcfs + pv_tv) - latest_debt + latest_cash
            row.append(eq_val / shares_outstanding)

        matrix.append(row)

    return pd.DataFrame(
        matrix,
        index=[f"WACC {w * 100:.1f}%" for w in wacc_range],
        columns=[f"Growth {g * 100:.1f}%" for g in growth_range],
    )