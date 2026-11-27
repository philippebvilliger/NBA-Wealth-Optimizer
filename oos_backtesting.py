
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from macro_data import load_monthly_risk_free

# load monthly returns data

DATA_DIR = Path("data")

returns = pd.read_csv(
    DATA_DIR / "monthly_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

returns.columns.name = None

# Split at February 2022
train = returns.loc[returns.index < "2022-02-01"]
test = returns.loc[returns.index >= "2022-02-01"]

assets = train.columns.tolist()

if train.empty or test.empty:
    raise ValueError("Training or testing data is empty.")

print("=== DATA PERIODS ===")
print(f"Training: {train.index.min().date()} "
      f"to {train.index.max().date()}")
print(f"Testing:  {test.index.min().date()} "
      f"to {test.index.max().date()}")
print(f"Testing months: {len(test)}")

# load optimal weights from each strategy

# MVO weights: saved by constrained_MVO.py
mvo_df = pd.read_csv(
    DATA_DIR / "optimal_weights.csv"
)

# ERC weights: saved by ERC.py
erc_df = pd.read_csv(
    DATA_DIR / "erc_weights.csv"
)

mvo_weights = (
    mvo_df.set_index("ETF")["Weight"]
    .reindex(assets)
)

erc_weights = (
    erc_df.set_index("ETF")["Weight"]
    .reindex(assets)
)

portfolios = {
    "Constrained MVO": mvo_weights,
    "ERC": erc_weights
}

# Verify that saved weights are valid
for name, weights in portfolios.items():

    if weights.isna().any():
        raise ValueError(
            f"{name}: missing ETF weights."
        )

    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"{name}: weights do not sum to 1."
        )

    if (weights < -1e-8).any():
        raise ValueError(
            f"{name}: negative weights detected."
        )

# monthly backtest with annual rebalancing

def backtest_annual_rebalancing(
    asset_returns,
    target_weights
):
    """
    Start at target weights.
    Allow weights to drift during each calendar year.
    Rebalance at the beginning of each new year.

    No fees, taxes, contributions or withdrawals.
    """

    target = target_weights.to_numpy(dtype=float)
    weights = target.copy()

    portfolio_returns = []
    current_year = None

    for date, row in asset_returns.iterrows():

        # Rebalance before first month of each new year
        if current_year is not None:
            if date.year != current_year:
                weights = target.copy()

        current_year = date.year

        r = row.to_numpy(dtype=float)

        # This calculates the portfolio return for the current month.
        # We multiply each ETF's weight by its actual monthly return
        # and add everything together.
        #
        # The weights can change slightly during the year because some ETFs
        # perform better than others. We only reset them to the original
        # target allocation when a new calendar year begins.        
        
        port_ret = float(weights @ r)

        if port_ret <= -1:
            raise ValueError(
                "Portfolio lost 100% or more in a month."
            )

        portfolio_returns.append(port_ret)

        # Update weights after asset returns
        weights = (
            weights * (1 + r) / (1 + port_ret)
        )

    return pd.Series(
        portfolio_returns,
        index=asset_returns.index
    )

# Here we test how the portfolios would have performed on data
# that was not used when calculating their optimal weights.
#
# We load the weights previously obtained from MVO
# and ERC using the training period (2006-2022), and apply them
# to the actual monthly ETF returns from the testing period (2022-2026).
#
# For each strategy, the function calculates the portfolio's monthly
# returns based on the ETF weights and their historical returns.
#
# We do not calculate new optimal weights during the testing period.
# However, the portfolio is rebalanced back to its original allocation
# at the beginning of each new calendar year.
#
# This allows us to compare how the strategies perform on unseen
# historical data and see whether they work well beyond the training period.
# run all strategies

strategy_returns = pd.DataFrame(index=test.index)

for name, weights in portfolios.items():

    strategy_returns[name] = (
        backtest_annual_rebalancing(test, weights)
    )

# Add a simple equal-weight benchmark
equal_weights = pd.Series(
    np.ones(len(assets)) / len(assets),
    index=assets
)

strategy_returns["Equal Weight Benchmark"] = (
    backtest_annual_rebalancing(
        test,
        equal_weights
    )
)

# performance metrics

# Historical risk-free rate: 3-Month Treasury Bill (FRED TB3MS),
# converted to a monthly rate for each month of the testing period.
# T-bill rates averaged about 4% over 2022-2026, so a constant 2%
# would overstate the Sharpe ratios.
monthly_rf = load_monthly_risk_free(test.index)

print("\n=== RISK-FREE RATE (TB3MS) ===")
print(
    f"Average annualized T-bill rate over the test period: "
    f"{((1 + monthly_rf.mean()) ** 12 - 1) * 100:.2f}%"
)

def calculate_metrics(monthly_returns):

    n_months = len(monthly_returns)

    wealth = (1 + monthly_returns).cumprod()

    final_growth = wealth.iloc[-1]

    cagr = final_growth ** (12 / n_months) - 1

    volatility = (
        monthly_returns.std(ddof=1) * np.sqrt(12)
    )

    excess_returns = (
        monthly_returns - monthly_rf.reindex(monthly_returns.index)
    )

    sharpe = (
        excess_returns.mean() * 12 / volatility
        if volatility > 0 else np.nan
    )

    # Include initial wealth of 1 for drawdown
    wealth_with_start = pd.concat([
        pd.Series([1.0]),
        wealth.reset_index(drop=True)
    ], ignore_index=True)

    running_peak = wealth_with_start.cummax()

    drawdown = (
        wealth_with_start / running_peak - 1
    )

    max_drawdown = drawdown.min()

    final_wealth = 1_000_000 * final_growth

    return {
        "CAGR (%)": cagr * 100,
        "Volatility (%)": volatility * 100,
        "Sharpe Ratio": sharpe,
        "Max Drawdown (%)": max_drawdown * 100,
        "Final Wealth ($)": final_wealth
    }

metrics = pd.DataFrame({
    name: calculate_metrics(strategy_returns[name])
    for name in strategy_returns.columns
}).T

print("\n=== OUT-OF-SAMPLE PERFORMANCE ===")
print(metrics.round(3).to_string())

# cumulative wealth

INITIAL_WEALTH = 1_000_000

wealth = (
    1 + strategy_returns
).cumprod() * INITIAL_WEALTH

plt.figure(figsize=(11, 6))

for name in wealth.columns:
    plt.plot(
        wealth.index,
        wealth[name],
        label=name,
        linewidth=2
    )

plt.title(
    "Out-of-Sample Portfolio Performance"
)
plt.xlabel("Date")
plt.ylabel("Portfolio Wealth ($)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "backtest_wealth.png",
    dpi=300
)

plt.show()

# drawdown comparison

# Include the initial investment level
wealth_index = (1 + strategy_returns).cumprod()

wealth_index = pd.concat([
    pd.DataFrame(
        [np.ones(len(wealth_index.columns))],
        columns=wealth_index.columns,
        index=[test.index[0] - pd.Timedelta(days=1)]
    ),
    wealth_index
])

drawdowns = (
    wealth_index / wealth_index.cummax() - 1
) * 100

plt.figure(figsize=(11, 6))

for name in drawdowns.columns:
    plt.plot(
        drawdowns.index,
        drawdowns[name],
        label=name,
        linewidth=2
    )

plt.title("Out-of-Sample Drawdowns")
plt.xlabel("Date")
plt.ylabel("Drawdown (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "backtest_drawdowns.png",
    dpi=300
)

plt.show()

# save results

strategy_returns.to_csv(
    DATA_DIR / "backtest_monthly_returns.csv"
)

wealth.to_csv(
    DATA_DIR / "backtest_wealth.csv"
)

metrics.to_csv(
    DATA_DIR / "backtest_metrics.csv"
)

print("\nBacktesting completed successfully!")
