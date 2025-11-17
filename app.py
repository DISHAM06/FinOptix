# app.py
import streamlit as st
from data_loader import fetch_prices
from preprocess import compute_log_returns, annualize_returns, annualize_cov
from optimizer import optimize_sharpe
from visualization import plot_weights, plot_efficient_frontier

st.title("FinOptix — Portfolio Optimizer")

tickers_input = st.text_input("Tickers (comma separated)", "AAPL,MSFT,GOOG,AMZN")
start = st.date_input("Start date", value=None)  # leave none for default
period = st.selectbox("Data interval", ("1d","1wk","1mo"))

if st.button("Run Optimization"):
    tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]
    st.write("Fetching data...")
    prices = fetch_prices(tickers, start="2019-01-01")
    returns = compute_log_returns(prices)
    exp_returns = annualize_returns(returns.mean().values)
    cov_matrix = annualize_cov(returns.cov().values)
    result = optimize_sharpe(exp_returns, cov_matrix)
    st.write("Optimized weights:")
    for t, w in zip(tickers, result["weights"]):
        st.write(f"{t}: {w:.4f}")
    st.write(f"Expected annual return: {result['return']:.2%}")
    st.write(f"Annual volatility: {result['volatility']:.2%}")
    st.write(f"Sharpe ratio: {result['sharpe']:.2f}")
    st.pyplot(plot_weights(result["weights"], tickers))
