
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from pathlib import Path

# load training data

returns = pd.read_csv(
    "data/monthly_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

train = returns.loc[returns.index < "2022-02-01"]

assets = train.columns.tolist()
n = len(assets)

mu = train.mean().to_numpy() * 12
cov = train.cov().to_numpy() * 12

# investment constraints

MAX_EQUITY = 0.65
MAX_GOLD = 0.10
MAX_SINGLE_ETF = 0.40

bounds = [
    (0.0, MAX_GOLD if asset == "GLD"
     else MAX_SINGLE_ETF)
    for asset in assets
]

equity_idx = [
    assets.index("SPY"),
    assets.index("EFA")
]

constraints = [
    {
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1.0
    },
    {
        "type": "ineq",
        "fun": lambda w: (
            MAX_EQUITY - np.sum(w[equity_idx])
        )
    }
]

# risk contribtion functions

def portfolio_volatility(w):
    return np.sqrt(w @ cov @ w)

# Here we calculate how much each ETF contributes to the total
# risk of the portfolio.
#
# Unlike MVO, ERC does not try to find the best trade-off between
# expected return and volatility. Instead, the goal is to have
# each ETF contribute equally to the portfolio's risk.
#
# The risk contribution depends on the ETF's weight, its volatility,
# and how its returns move in relation to the other ETFs.
#
# Since we have 6 ETFs, the target is for each one to contribute
# 1/6 = 16.67% of the total portfolio risk.
#
# The optimizer adjusts the weights to get as close as possible
# to this target while respecting our portfolio constraints.
# This means equal risk contributions, not equal ETF weights.

def risk_contributions(w):
    vol = portfolio_volatility(w)

    if vol <= 0:
        raise ValueError("Portfolio volatility must be positive")

    marginal_risk = cov @ w
    return w * marginal_risk / vol


def percentage_risk_contributions(w):
    rc = risk_contributions(w)
    return rc / portfolio_volatility(w)


# ERC optimization 

# Target: each ETF contributes 1/n of total risk
target_risk = np.ones(n) / n

def erc_objective(w):
    risk_pct = percentage_risk_contributions(w)
    return np.sum((risk_pct - target_risk) ** 2)


result = minimize(
    erc_objective,
    x0=np.ones(n) / n,
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={
        "ftol": 1e-12,
        "maxiter": 5000
    }
)

if not result.success:
    raise RuntimeError(result.message)

erc_weights = result.x

# portfolio stats 

expected_return = erc_weights @ mu
volatility = portfolio_volatility(erc_weights)
risk_pct = percentage_risk_contributions(erc_weights)

results = pd.DataFrame({
    "Weight": erc_weights,
    "Risk_Contribution": risk_pct
}, index=assets)

results.index.name = "ETF"

print("\n=== ERC PORTFOLIO WEIGHTS (%) ===")
print((results["Weight"] * 100).round(2))

print("\n=== RISK CONTRIBUTIONS (%) ===")
print((results["Risk_Contribution"] * 100).round(2))

print("\n=== ERC PORTFOLIO STATISTICS ===")
print(f"Expected annual return: {expected_return * 100:.2f}%")
print(f"Annual volatility: {volatility * 100:.2f}%")
print(f"Total equity allocation: {erc_weights[equity_idx].sum() * 100:.2f}%")
print(f"Gold allocation: {erc_weights[assets.index('GLD')] * 100:.2f}%")
print(f"Sum of weights: {erc_weights.sum() * 100:.2f}%")

# Check how close we got to equal risk contributions
max_deviation = np.max(np.abs(risk_pct - target_risk))

print(
    f"Maximum deviation from equal risk: "
    f"{max_deviation * 100:.2f} percentage points"
)

# visualize portfolios

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

(results["Weight"] * 100).plot(
    kind="bar",
    ax=axes[0],
    title="ERC Portfolio Weights"
)

(results["Risk_Contribution"] * 100).plot(
    kind="bar",
    ax=axes[1],
    title="Percentage Risk Contributions"
)

axes[0].set_ylabel("Portfolio Weight (%)")
axes[1].set_ylabel("Risk Contribution (%)")

axes[1].axhline(
    100 / n,
    linestyle="--",
    label="Equal Risk Target"
)

axes[1].legend()

for ax in axes:
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)

plt.tight_layout()

Path("data").mkdir(exist_ok=True)

plt.savefig(
    "data/erc_analysis.png",
    dpi=300
)

plt.show()

# save results
results.to_csv("data/erc_results.csv")

pd.DataFrame({
    "ETF": assets,
    "Weight": erc_weights
}).to_csv(
    "data/erc_weights.csv",
    index=False
)