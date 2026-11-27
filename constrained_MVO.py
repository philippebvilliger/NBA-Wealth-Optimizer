
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# Load data 

returns = pd.read_csv(
    "data/monthly_returns.csv",
    index_col=0,
    parse_dates=True
)

# Training sample only
train = returns.loc[returns.index < "2022-02-01"]

assets = train.columns.tolist()
mu = train.mean().to_numpy() * 12
cov = train.cov().to_numpy() * 12

n = len(assets)

# Client investment constraints

MAX_EQUITY = 0.65
MAX_GOLD = 0.10
MAX_SINGLE_ETF = 0.40

bounds = []

for asset in assets:
    upper = MAX_GOLD if asset == "GLD" else MAX_SINGLE_ETF
    bounds.append((0.0, upper))

equity_indices = [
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
            MAX_EQUITY - np.sum(w[equity_indices])
        )
    }
]


# Portfolio functions

def portfolio_return(w):
    return float(w @ mu)


def portfolio_volatility(w):
    return float(np.sqrt(w @ cov @ w))


# This function evaluates the trade-off between portfolio risk and return.
# The first term, 0.5 * w @ cov @ w, penalizes portfolio variance (risk).
# The second term, gamma * w @ mu, rewards expected portfolio return.
#
# Since scipy minimizes the objective, subtracting expected return
# encourages portfolios with higher expected returns, while the
# variance term penalizes portfolios that are too risky.
#
# Gamma controls the trade-off: a higher gamma puts more emphasis
# on expected return relative to risk.
#
# The optimizer changes the ETF weights while respecting the
# investment constraints defined above.

def objective(w, gamma):
    # Gamma controls the return preference
    # Larger gamma = more emphasis on return
    return (
        0.5 * w @ cov @ w
        - gamma * w @ mu
    )


# 4. OPTIMIZE PORTFOLIO

gamma = 0.10

initial_weights = np.ones(n) / n

result = minimize(
    objective,
    initial_weights,
    args=(gamma,),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"ftol": 1e-12, "maxiter": 2000}
)

if not result.success:
    raise RuntimeError(result.message)

optimal_weights = result.x

# Results

print("\n=== OPTIMAL PORTFOLIO WEIGHTS ===")

for asset, weight in zip(assets, optimal_weights):
    print(f"{asset}: {weight * 100:.2f}%")

print("\n=== PORTFOLIO STATISTICS ===")

print(
    f"Expected annual return: "
    f"{portfolio_return(optimal_weights) * 100:.2f}%"
)

print(
    f"Annual volatility: "
    f"{portfolio_volatility(optimal_weights) * 100:.2f}%"
)

print(
    f"Total equity allocation: "
    f"{sum(optimal_weights[equity_indices]) * 100:.2f}%"
)

print(
    f"Gold allocation: "
    f"{optimal_weights[assets.index('GLD')] * 100:.2f}%"
)

print(
    f"Sum of weights: "
    f"{optimal_weights.sum() * 100:.2f}%"
)

# ---------------------------------------
# Save Optimal Weights
# ---------------------------------------

weights_df = pd.DataFrame({
    "ETF": assets,
    "Weight": optimal_weights
})

weights_df.to_csv(
    "data/optimal_weights.csv",
    index=False
)
