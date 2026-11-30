import numpy as np
import pandas as pd
import yfinance as yf


def get_financial_statements(ticker_symbol: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stock = yf.Ticker(ticker_symbol)
    return stock.financials, stock.balance_sheet, stock.cashflow


def compute_fundamental_ratios(ticker_symbol: str, tax_rate: float = 0.25) -> dict:
    stock = yf.Ticker(ticker_symbol)
    income_stmt = stock.financials
    balance_sheet = stock.balance_sheet
    cash_flow = stock.cashflow

    revenue = income_stmt.loc["Total Revenue"]
    ebit = income_stmt.loc["EBIT"]
    net_income = income_stmt.loc["Net Income"]

    latest_revenue = revenue.iloc[0]
    previous_revenue = revenue.iloc[1]
    revenue_growth = (latest_revenue - previous_revenue) / previous_revenue

    latest_ebit = ebit.iloc[0]
    latest_net_income = net_income.iloc[0]
    ebit_margin = latest_ebit / latest_revenue
    net_profit_margin = latest_net_income / latest_revenue

    total_debt = balance_sheet.loc["Total Debt"]
    cash = balance_sheet.loc["Cash Cash Equivalents And Short Term Investments"]
    equity = balance_sheet.loc["Stockholders Equity"]

    latest_debt = total_debt.iloc[0]
    latest_cash = cash.iloc[0]
    latest_equity = equity.iloc[0]
    net_debt = latest_debt - latest_cash

    debt_to_equity = latest_debt / latest_equity
    roe = latest_net_income / latest_equity

    nopat = latest_ebit * (1 - tax_rate)
    invested_capital = latest_equity + latest_debt - latest_cash
    roic = nopat / invested_capital

    ocf = cash_flow.loc["Operating Cash Flow"]
    capex = cash_flow.loc["Capital Expenditure"]
    fcf_history = (ocf + capex).sort_index()
    latest_fcf = fcf_history.iloc[-1]

    return {
        "Latest Revenue": latest_revenue,
        "Revenue Growth": revenue_growth,
        "EBIT Margin": ebit_margin,
        "Net Profit Margin": net_profit_margin,
        "Latest Debt": latest_debt,
        "Latest Cash": latest_cash,
        "Net Debt": net_debt,
        "Debt to Equity": debt_to_equity,
        "ROE": roe,
        "ROIC": roic,
        "Latest FCF": latest_fcf,
        "FCF History": fcf_history,
    }


def get_peer_multiples(peer_tickers: list[str]) -> pd.DataFrame:
    peer_data = []

    for ticker_symbol in peer_tickers:
        info = yf.Ticker(ticker_symbol).info
        peer_data.append({
            "Ticker": ticker_symbol.replace(".NS", ""),
            "P/E Ratio": info.get("trailingPE", np.nan),
            "EV/EBITDA": info.get("enterpriseToEbitda", np.nan),
            "P/B Ratio": info.get("priceToBook", np.nan),
            "P/S Ratio": info.get("priceToSalesTrailing12Months", np.nan),
        })

    peer_df = pd.DataFrame(peer_data).set_index("Ticker")
    peer_df.loc["Peer Average"] = peer_df.mean(numeric_only=True)
    peer_df.loc["Peer Median"] = peer_df.median(numeric_only=True)

    return peer_df