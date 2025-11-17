# visualization.py
import numpy as np
import matplotlib.pyplot as plt

def plot_weights(weights, tickers):
    plt.figure(figsize=(8,4))
    plt.bar(tickers, weights)
    plt.title("Portfolio Weights")
    plt.ylabel("Weight")
    plt.show()

def plot_efficient_frontier(exp_returns, cov_matrix, num_ports=2000, tickers=None):
    n = len(exp_returns)
    results = np.zeros((3, num_ports))
    weights_record = []
    for i in range(num_ports):
        w = np.random.random(n)
        w /= np.sum(w)
        ret = np.dot(w, exp_returns)
        vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
        results[0,i] = vol
        results[1,i] = ret
        results[2,i] = (ret / vol) if vol!=0 else 0
        weights_record.append(w)
    plt.figure(figsize=(8,6))
    plt.scatter(results[0,:], results[1,:], c=results[2,:])
    plt.xlabel("Volatility")
    plt.ylabel("Return")
    plt.title("Simulated Portfolios (color = Sharpe)")
    plt.colorbar(label='Sharpe ratio')
    plt.show()
