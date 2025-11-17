
import numpy as np
from scipy.optimize import minimize

def portfolio_performance(weights, exp_returns, cov_matrix):
    """Return expected portfolio return and volatility (annualized)."""
    port_return = np.dot(weights, exp_returns)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    return port_return, port_vol

def neg_sharpe(weights, exp_returns, cov_matrix, risk_free_rate=0.0):
    port_return, port_vol = portfolio_performance(weights, exp_returns, cov_matrix)
    # avoid division by zero
    if port_vol == 0:
        return 1e6
    sharpe = (port_return - risk_free_rate) / port_vol
    return -sharpe

def optimize_sharpe(exp_returns, cov_matrix, risk_free_rate=0.0, bounds=None):
    n = len(exp_returns)
    if bounds is None:
        bounds = tuple((0.0, 1.0) for _ in range(n))  # long only
    constraints = ({'type':'eq', 'fun': lambda w: np.sum(w) - 1})
    x0 = np.repeat(1/n, n)
    result = minimize(neg_sharpe, x0,
                      args=(exp_returns, cov_matrix, risk_free_rate),
                      method='SLSQP',
                      bounds=bounds,
                      constraints=constraints)
    if not result.success:
        raise ValueError("Optimization failed: " + result.message)
    weights = result.x
    ret, vol = portfolio_performance(weights, exp_returns, cov_matrix)
    sharpe = (ret - risk_free_rate) / vol
    return {
        "weights": weights,
        "return": ret,
        "volatility": vol,
        "sharpe": sharpe
    }
