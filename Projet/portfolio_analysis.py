
import pandas as pd
import numpy as np
from pathlib import Path

# Load monthly ETF returns
returns = pd.read_csv(
    "data/monthly_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# Training period only, consistent with the optimisation scripts
# (the test period from February 2022 is kept for the backtest)
returns = returns.loc[returns.index < "2022-02-01"]

# Verify dataset
assert len(returns.columns) == 6, "Expected six ETFs"
assert not returns.isna().any().any(), "Missing return values"

# Calculate annualized statistics
expected_returns = returns.mean() * 12
volatility = returns.std() * np.sqrt(12)
cov_matrix = returns.cov() * 12
correlation_matrix = returns.corr()

# Display results
print(f"Training period: {returns.index.min().date()} "
      f"to {returns.index.max().date()}")
print("\n=== ANNUALIZED EXPECTED RETURNS (%) ===")
print((expected_returns * 100).round(2))

print("\n=== ANNUALIZED VOLATILITY (%) ===")
print((volatility * 100).round(2))

print("\n=== ANNUALIZED COVARIANCE MATRIX ===")
print(cov_matrix.round(4))

print("\n=== CORRELATION MATRIX ===")
print(correlation_matrix.round(2))

# Save results 
Path("data").mkdir(exist_ok=True)

expected_returns.to_csv("data/expected_returns.csv")
volatility.to_csv("data/volatility.csv")
cov_matrix.to_csv("data/covariance_matrix.csv")
correlation_matrix.to_csv("data/correlation_matrix.csv")

