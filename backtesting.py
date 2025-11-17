# backtesting.py
import pandas as pd
import numpy as np

def backtest(prices, weights):
    """
    Backtest portfolio performance using fixed weights.
    """
    returns = prices.pct_change().dropna()

    # portfolio daily returns
    port_daily_returns = (returns * weights).sum(axis=1)

    # cumulative return curve
    cumulative = (1 + port_daily_returns).cumprod()

    # performance metrics
    annual_return = port_daily_returns.mean() * 252
    annual_vol = port_daily_returns.std() * 252**0.5
    sharpe = annual_return / annual_vol if annual_vol != 0 else 0

    # drawdown
    peak = cumulative.cummax()
    drawdown = (cumulative - peak) / peak
    max_drawdown = drawdown.min()

    return {
        "cumulative": cumulative,
        "annual_return": annual_return,
        "annual_vol": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown
    }
