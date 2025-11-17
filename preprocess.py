
import numpy as np

def compute_log_returns(prices):
    """Compute daily log returns (preferred for stats)."""
    return np.log(prices / prices.shift(1)).dropna()

def annualize_returns(daily_mean, periods_per_year=252):
    return daily_mean * periods_per_year

def annualize_cov(daily_cov, periods_per_year=252):
    return daily_cov * periods_per_year
