import yfinance as yf
import pandas as pd
from pathlib import Path

# Create folder for our datasets
Path("data").mkdir(exist_ok=True)

# Six ETFs for our NBA Wealth Management portfolio
tickers = ["SPY", "EFA", "IEF", "LQD", "TIP", "GLD"]

# Download historical adjusted prices
data = yf.download(
    tickers,
    start="2006-01-01",
    end="2026-11-01",
    auto_adjust=True,
    progress=False
)

# Extract adjusted closing prices
prices = data["Close"]

# Convert daily prices to monthly prices
monthly_prices = prices.resample("ME").last()

# Calculate monthly returns
monthly_returns = monthly_prices.pct_change(
    fill_method=None
).dropna()

# Check data
print("Number of monthly observations:", len(monthly_returns))
print("\nFirst 5 observations:")
print(monthly_returns.head())

print("\nMissing values:")
print(monthly_returns.isna().sum())

# Save datasets
monthly_prices.to_csv("data/monthly_prices.csv")
monthly_returns.to_csv("data/monthly_returns.csv")


