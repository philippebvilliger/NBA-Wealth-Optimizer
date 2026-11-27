
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize


# load data for training period 


returns = pd.read_csv(
    "data/monthly_returns.csv",
    index_col=0,
    parse_dates=True
)

train = returns.loc[returns.index < "2022-02-01"]

assets = train.columns.tolist()
mu = train.mean().to_numpy() * 12
cov = train.cov().to_numpy() * 12

n = len(assets)

# account for client investment constraints

MAX_EQUITY = 0.65
MAX_GOLD = 0.10
MAX_SINGLE_ETF = 0.40

bounds = [
    (0.0, MAX_GOLD if asset == "GLD" else MAX_SINGLE_ETF)
    for asset in assets
]

equity_idx = [assets.index("SPY"), assets.index("EFA")]

constraints = [
    {"type": "eq", "fun": lambda w: np.sum(w) - 1},
    {
        "type": "ineq",
        "fun": lambda w: MAX_EQUITY - np.sum(w[equity_idx])
    }
]

initial_weights = np.ones(n) / n


# portfolio functions

def portfolio_return(w):
    return float(w @ mu)


def portfolio_volatility(w):
    return float(np.sqrt(w @ cov @ w))


def portfolio_variance(w):
    return float(w @ cov @ w)


def solve(objective, extra_constraints=None):
    all_constraints = constraints.copy()

    if extra_constraints is not None:
        all_constraints += extra_constraints

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=all_constraints,
        options={"ftol": 1e-10, "maxiter": 3000}
    )

    if not result.success:
        raise RuntimeError(result.message)

    return result.x

# GMV Portfolio

gmv_weights = solve(portfolio_variance)
gmv_return = portfolio_return(gmv_weights)
gmv_vol = portfolio_volatility(gmv_weights)

# Maximum Return Portfolio

max_return_weights = solve(
    lambda w: -portfolio_return(w)
)

max_return = portfolio_return(max_return_weights)

# efficient frontier

target_returns = np.linspace(
    gmv_return,
    max_return,
    40
)

frontier_vols = []
frontier_returns = []
frontier_weights = []

# Here we construct the efficient frontier, which shows the portfolios
# with the lowest possible risk for different expected returns.
#
# We first choose 40 target returns, starting from the return of the
# minimum variance portfolio up to the maximum feasible return.
#
# For each target return, we find the portfolio weights that minimize
# variance while achieving that return and respecting our constraints.
#
# We then plot the resulting combinations of expected return and
# volatility to obtain the efficient frontier.
#
# This allows us to see where our MVO portfolio is compared to
# the other efficient portfolios.

for target in target_returns:

    target_constraint = [{
        "type": "eq",
        "fun": lambda w, t=target: portfolio_return(w) - t
    }]

    w = solve(
        portfolio_variance,
        extra_constraints=target_constraint
    )

    frontier_vols.append(portfolio_volatility(w))
    frontier_returns.append(portfolio_return(w))
    frontier_weights.append(w)

# our existing MVO portfolio

gamma = 0.10

mvo_weights = solve(
    lambda w: (
        0.5 * portfolio_variance(w)
        - gamma * portfolio_return(w)
    )
)

mvo_return = portfolio_return(mvo_weights)
mvo_vol = portfolio_volatility(mvo_weights)

# plotting the efficient frontier 

plt.figure(figsize=(10, 6))

plt.plot(
    np.array(frontier_vols) * 100,
    np.array(frontier_returns) * 100,
    linewidth=2.5,
    label="Constrained Efficient Frontier"
)

plt.scatter(
    gmv_vol * 100,
    gmv_return * 100,
    s=120,
    marker="o",
    label="Global Minimum Variance"
)

plt.scatter(
    mvo_vol * 100,
    mvo_return * 100,
    s=150,
    marker="*",
    label="Our NBA Client MVO"
)

plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Expected Annual Return (%)")
plt.title("Constrained Markowitz Efficient Frontier")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/efficient_frontier.png",
    dpi=300
)

plt.show()

# save results

frontier_df = pd.DataFrame({
    "Expected_Return": frontier_returns,
    "Volatility": frontier_vols
})

frontier_df.to_csv(
    "data/efficient_frontier.csv",
    index=False
)

weights_df = pd.DataFrame(
    frontier_weights,
    columns=assets
)

weights_df.to_csv(
    "data/frontier_weights.csv",
    index=False
)

print("\n=== GLOBAL MINIMUM VARIANCE ===")
print(f"Expected return: {gmv_return * 100:.2f}%")
print(f"Volatility: {gmv_vol * 100:.2f}%")

print("\n=== NBA CLIENT MVO ===")
print(f"Expected return: {mvo_return * 100:.2f}%")
print(f"Volatility: {mvo_vol * 100:.2f}%")

print("\n=== MAXIMUM EXPECTED RETURN ===")
print(f"Expected return: {max_return * 100:.2f}%")
