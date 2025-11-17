# data_loader.py
import yfinance as yf
import pandas as pd

def fetch_prices(tickers, start="2018-01-01", end=None, interval="1d", auto_adjust=False):
    """
    Fetch adjusted close prices (or close if adjusted not available) for given tickers.
    auto_adjust=False ensures 'Adj Close' is returned by yfinance when available.
    Returns a DataFrame with tickers as columns and DatetimeIndex as rows.
    """
    # make tickers into the format yfinance expects
    tickers_arg = tickers if isinstance(tickers, (list, tuple)) else [tickers]

    # explicit auto_adjust to avoid the future-default change causing unpredictable columns
    data = yf.download(tickers=tickers_arg, start=start, end=end, interval=interval,
                       progress=False, auto_adjust=auto_adjust)

    if data is None or data.empty:
        raise ValueError("No data returned by yfinance. Check tickers, internet, or date range.")

    # Prefer 'Adj Close' if present, otherwise fall back to 'Close'
    if "Adj Close" in data.columns:
        prices = data["Adj Close"]
    elif "Close" in data.columns:
        prices = data["Close"]
    else:
        # If it's a single-level DataFrame with price-like columns, try to pick a sensible column
        # e.g. sometimes yfinance returns a Series for one ticker; handle that below
        # as a last resort, take the first numeric column
        numeric_cols = data.select_dtypes(include='number').columns
        if len(numeric_cols) == 0:
            raise ValueError("Could not find price columns in downloaded data.")
        prices = data[numeric_cols[0]]

    # If we got a Series (single ticker), convert to DataFrame and name the column
    if isinstance(prices, pd.Series):
        name = tickers if isinstance(tickers, str) else tickers_arg[0]
        prices = prices.to_frame(name)

    # Drop rows where all tickers are NaN (e.g., holidays)
    prices = prices.dropna(how="all")

    # If any column is all NaN, warn or drop it
    all_nan_cols = [c for c in prices.columns if prices[c].isna().all()]
    if all_nan_cols:
        # drop those tickers (they have no data)
        prices = prices.drop(columns=all_nan_cols)
        if prices.empty:
            raise ValueError(f"After dropping empty tickers, no price data remains. Dropped: {all_nan_cols}")

    return prices
