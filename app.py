# app.py

import streamlit as st
import matplotlib.pyplot as plt

from data_loader import fetch_prices
from preprocess import (
    compute_log_returns,
    annualize_returns,
    annualize_cov,
)
from optimizer import optimize_sharpe
from visualization import plot_weights, plot_efficient_frontier


st.title("FinOptix — Portfolio Optimizer")

# ---- Inputs from user ----
tickers_input = st.text_input(
    "Tickers (comma separated)", "AAPL,MSFT,GOOG,AMZN"
)

# (We are not using the start date directly; data_loader already has a default)
start_date = st.date_input("Start date (optional)")
period = st.selectbox("Data interval", ("1d", "1wk", "1mo"))

if st.button("Run Optimization"):
    # -------- Step 1: Prepare tickers --------
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    if not tickers:
        st.error("Please enter at least one valid ticker.")
        st.stop()

    st.write("Fetching data...")

    # -------- Step 2: Fetch prices --------
    # NOTE: using a fixed start date for consistency
    prices = fetch_prices(tickers, start="2019-01-01")

    if prices is None or prices.empty:
        st.error("No price data found for the given tickers.")
        st.stop()

    # -------- Step 3: Compute returns & risk inputs --------
    returns = compute_log_returns(prices)
    exp_returns = annualize_returns(returns.mean().values)
    cov_matrix = annualize_cov(returns.cov().values)

    # -------- Step 4: Optimize portfolio (max Sharpe) --------
    result = optimize_sharpe(exp_returns, cov_matrix)

    st.subheader("Optimized Portfolio Weights")
    for t, w in zip(tickers, result["weights"]):
        st.write(f"{t}: {w:.4f}")

    st.write(f"Expected annual return: {result['return']:.2%}")
    st.write(f"Annual volatility: {result['volatility']:.2%}")
    st.write(f"Sharpe ratio: {result['sharpe']:.2f}")

    # =========================================================
    #  Chart 1 – Portfolio Allocation (bar chart)
    # =========================================================
    st.subheader("Portfolio Allocation")

    # plot_weights modifies the current matplotlib figure
    plot_weights(result["weights"], tickers)
    st.pyplot()   # uses the latest active figure

    # =========================================================
    #  Chart 2 – Efficient Frontier
    # =========================================================
    st.subheader("Efficient Frontier Simulation")

    # This function runs the Monte Carlo simulation + plot
    plot_efficient_frontier(exp_returns, cov_matrix)
    st.pyplot()

    # =========================================================
    #  Chart 3 – Backtest Equity Curve
    # =========================================================
    st.subheader("Backtest Equity Curve")

    # Simple backtest inside app: portfolio built with fixed weights
    # daily portfolio returns = returns_matrix @ weights_vector
    port_daily = returns.values @ result["weights"]
    equity = (1 + port_daily).cumprod()

    plt.figure()
    plt.plot(returns.index, equity)
    plt.title("Portfolio Backtest Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Portfolio Value (starting at 1.0)")
    st.pyplot()
