import numpy as np
from data_loader import fetch_prices
from preprocess import compute_log_returns, annualize_returns, annualize_cov
from optimizer import optimize_sharpe
from backtesting import backtest
from visualization import plot_weights, plot_efficient_frontier
import matplotlib.pyplot as plt

TICKERS = ["AAPL","MSFT","GOOG","AMZN"]

# 1) Fetch data
prices = fetch_prices(TICKERS, start="2019-01-01")
returns = compute_log_returns(prices)

# 2) Compute stats
daily_mean = returns.mean()
daily_cov = returns.cov()

exp_returns = annualize_returns(daily_mean.values)
cov_matrix = annualize_cov(daily_cov.values)

# 3) Optimize portfolio
result = optimize_sharpe(exp_returns, cov_matrix, risk_free_rate=0.0)

print("Optimized weights:")
for t, w in zip(TICKERS, result["weights"]):
    print(f"{t}: {w:.4f}")
print(f"Expected annual return: {result['return']:.2%}")
print(f"Annual volatility: {result['volatility']:.2%}")
print(f"Sharpe ratio: {result['sharpe']:.2f}")

# 4) Visualizations
plot_weights(result["weights"], TICKERS)
plot_efficient_frontier(exp_returns, cov_matrix)

# 5) Backtesting
bt = backtest(prices, result["weights"])

print("\n========= BACKTEST RESULTS =========")
print(f"Annual Return: {bt['annual_return']:.2%}")
print(f"Annual Volatility: {bt['annual_vol']:.2%}")
print(f"Sharpe Ratio: {bt['sharpe']:.2f}")
print(f"Max Drawdown: {bt['max_drawdown']:.2%}")

# Plot equity curve
plt.figure(figsize=(10,5))
bt["cumulative"].plot()
plt.title("Portfolio Backtest Equity Curve")
plt.xlabel("Date")
plt.ylabel("Portfolio Value (starting at 1.0)")
plt.grid(True)
plt.show()
