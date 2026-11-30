import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.backtest import run_factor_backtest
from src.data_loader import compute_risk_metrics, fetch_stock_data, fetch_universe_prices
from src.factors import compute_factor_rankings
from src.fundamentals import compute_fundamental_ratios, get_peer_multiples
from src.portfolio import optimize_portfolio
from src.valuation import calculate_wacc, dcf_sensitivity_matrix, run_dcf_valuation

st.set_page_config(page_title="Quantitative Equity Research Platform", layout="wide")
st.title("Quantitative Equity Research & Portfolio Intelligence Platform")

DEFAULT_UNIVERSE = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "NTPC.NS",
    "ONGC.NS",
]

st.sidebar.header("Navigation & Parameters")
page = st.sidebar.radio(
    "Select Module",
    [
        "1. Company Overview & Risk",
        "2. Fundamentals & DCF Valuation",
        "3. Multi-Factor Stock Ranking",
        "4. Markowitz Portfolio Optimizer",
        "5. Historical Factor Backtest",
    ],
)
selected_ticker = st.sidebar.selectbox("Primary Stock Ticker", DEFAULT_UNIVERSE)
risk_free_rate = st.sidebar.slider("Risk-Free Rate (%)", 4.0, 9.0, 7.0, 0.25) / 100

if page == "1. Company Overview & Risk":
    st.subheader(f"Market Data & Risk Analytics — {selected_ticker}")
    period = st.selectbox("Historical Period", ["1y", "3y", "5y"], index=2)
    df = fetch_stock_data(selected_ticker, period=period)
    metrics = compute_risk_metrics(df["Daily Return"], risk_free_rate=risk_free_rate)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annual Return", f"{metrics['Annual Return'] * 100:.2f}%")
    c2.metric("Annual Volatility", f"{metrics['Annual Volatility'] * 100:.2f}%")
    c3.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.2f}")
    c4.metric("1-Day 95% VaR", f"{metrics['1-Day 95% VaR'] * 100:.2f}%")

    st.line_chart(df["Close"], use_container_width=True)

elif page == "2. Fundamentals & DCF Valuation":
    st.subheader(f"Fundamental Ratios & DCF Valuation — {selected_ticker}")
    ratios = compute_fundamental_ratios(selected_ticker)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("EBIT Margin", f"{ratios['EBIT Margin'] * 100:.2f}%")
    c2.metric("ROE", f"{ratios['ROE'] * 100:.2f}%")
    c3.metric("ROIC", f"{ratios['ROIC'] * 100:.2f}%")
    c4.metric("Debt / Equity", f"{ratios['Debt to Equity']:.2f}")

    st.markdown("#### DCF Model Assumptions")
    col_a, col_b = st.columns(2)
    fcf_growth = col_a.slider("5-Year FCF Growth Rate (%)", 2.0, 20.0, 8.0, 0.5) / 100
    term_growth = col_b.slider("Terminal Growth Rate (%)", 1.5, 6.0, 4.0, 0.25) / 100

    wacc_data = calculate_wacc(
        selected_ticker,
        latest_debt=ratios["Latest Debt"],
        risk_free_rate=risk_free_rate,
    )
    dcf_res = run_dcf_valuation(
        selected_ticker,
        latest_fcf=ratios["Latest FCF"],
        latest_debt=ratios["Latest Debt"],
        latest_cash=ratios["Latest Cash"],
        wacc=wacc_data["WACC"],
        fcf_growth_rate=fcf_growth,
        terminal_growth_rate=term_growth,
    )

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Calculated WACC", f"{wacc_data['WACC'] * 100:.2f}%")
    v2.metric("Intrinsic Value / Share", f"₹{dcf_res['Intrinsic Value Per Share']:,.2f}")
    v3.metric("Current Market Price", f"₹{dcf_res['Current Price']:,.2f}")
    v4.metric("Model Implied Upside", f"{dcf_res['Upside'] * 100:+.2f}%")

    st.markdown("#### DCF Sensitivity Matrix (₹ Per Share)")
    sens_df = dcf_sensitivity_matrix(
        forecast_fcfs=dcf_res["Forecast FCFs"],
        latest_debt=ratios["Latest Debt"],
        latest_cash=ratios["Latest Cash"],
        shares_outstanding=dcf_res["Shares Outstanding"],
    )
    st.dataframe(sens_df.style.format("₹{:,.2f}"), use_container_width=True)

    st.markdown("#### Sector Peer Multiples")
    peer_df = get_peer_multiples(DEFAULT_UNIVERSE[:5])
    st.dataframe(peer_df.style.format("{:.2f}"), use_container_width=True)

elif page == "3. Multi-Factor Stock Ranking":
    st.subheader("Cross-Sectional Multi-Factor Z-Score Rankings")
    with st.spinner("Computing cross-sectional factor scores..."):
        scores_df = compute_factor_rankings(DEFAULT_UNIVERSE)

    st.dataframe(scores_df.style.format("{:.2f}"), use_container_width=True)
    st.bar_chart(scores_df["Composite Score"], use_container_width=True)

elif page == "4. Markowitz Portfolio Optimizer":
    st.subheader("Mean-Variance Optimization & Efficient Frontier")
    prices = fetch_universe_prices(DEFAULT_UNIVERSE, period="3y")
    returns = prices.pct_change().dropna()
    opt_res = optimize_portfolio(returns, risk_free_rate=risk_free_rate)

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.markdown("#### Optimal Asset Weights")
        st.dataframe(
            opt_res["Weights"].style.format("{:.2%}"),
            use_container_width=True,
        )

    with col_right:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(
            opt_res["Frontier Volatilities"],
            opt_res["Frontier Returns"],
            "r--",
            linewidth=2,
            label="Efficient Frontier",
        )
        ms_ret, ms_vol, _ = opt_res["Max Sharpe Performance"]
        mv_ret, mv_vol, _ = opt_res["Min Vol Performance"]
        ax.scatter(ms_vol, ms_ret, color="blue", marker="D", s=90, label="Max Sharpe")
        ax.scatter(mv_vol, mv_ret, color="green", marker="X", s=90, label="Min Volatility")
        ax.set_xlabel("Annualized Volatility")
        ax.set_ylabel("Annualized Return")
        ax.set_title("Markowitz Efficient Frontier")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

elif page == "5. Historical Factor Backtest":
    st.subheader("Factor Strategy Backtest vs. NIFTY 50 (^NSEI)")
    top_n = st.slider("Number of Top-Ranked Stocks to Hold", 2, 5, 3)
    with st.spinner("Running factor ranking & historical simulation..."):
        scores_df = compute_factor_rankings(DEFAULT_UNIVERSE)
        top_tickers = scores_df.head(top_n).index.tolist()
        perf_df, bt_metrics = run_factor_backtest(top_tickers)

    st.write("**Selected Top-Ranked Portfolio:**", ", ".join(top_tickers))
    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Strategy CAGR",
        f"{bt_metrics['Strategy CAGR'] * 100:.2f}%",
        f"{(bt_metrics['Strategy CAGR'] - bt_metrics['Benchmark CAGR']) * 100:+.2f}% vs NIFTY",
    )
    m2.metric("Strategy Sharpe", f"{bt_metrics['Strategy Sharpe']:.2f}")
    m3.metric("Strategy Max Drawdown", f"{bt_metrics['Strategy Max DD'] * 100:.2f}%")

    st.line_chart(perf_df, use_container_width=True)