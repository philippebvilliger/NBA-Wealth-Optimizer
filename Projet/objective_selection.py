import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import retirement_simulation as rs
from mvo_optimizer import optimize_mvo


# Portfolio selection based on the client's retirement objective
#
# Our MVO chooses weights by trading off expected return and variance,
# but the client's real objective is different: maintain $750,000 of
# annual spending (in today's dollars) until age 95, with at most a 10%
# probability of running out of money.
#
# Here we generate a set of candidate MVO portfolios (different gamma
# values and maximum single-ETF allocations) and run the same Monte
# Carlo retirement simulation for each of them. All portfolios use the
# same random seed, so they are compared under identical market
# scenarios.
#
# For each portfolio we report:
# - the probability of ruin at the target spending of $750,000;
# - the highest sustainable spending, i.e. the highest annual spending
#   with a probability of ruin of at most 10%;
# - the same sustainable spending if expected returns are 1 percentage
#   point lower (see return_sensitivity.py).
#
# If no portfolio meets the objective under the client's constraints,
# we recommend a lower, sustainable spending level instead.


# 1. SETTINGS

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

TARGET_SPENDING = rs.ANNUAL_SPENDING
MAX_RUIN_PROBABILITY = 10.0  # percent

GAMMAS = [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
MAX_SINGLE_ETF_VALUES = [0.30, 0.40, 0.50]

# Client constraints used everywhere else in the project
CLIENT_MAX_SINGLE_ETF = 0.40
CLIENT_GAMMA = 0.10
MAX_EQUITY = 0.65
MAX_GOLD = 0.10

# Spending levels tested when searching for the sustainable spending
SPENDING_GRID = np.arange(400_000, 1_200_001, 10_000)

# 2. CANDIDATE PORTFOLIOS

# Same optimisation and training data as constrained_MVO.py.
# The maximum equity constraint (65%) never binds in this grid, since
# EFA is never selected and SPY is already limited by the single-ETF cap.

train = rs.train
assets = train.columns.tolist()

mu = train.mean().to_numpy() * 12
cov = train.cov().to_numpy() * 12


def optimize_portfolio(gamma, max_single_etf):
    return optimize_mvo(
        mu, cov, assets, gamma,
        max_single_etf=max_single_etf,
        max_equity=MAX_EQUITY,
        max_gold=MAX_GOLD
    )


# 3. SUSTAINABLE SPENDING

def ruin_probability(weights, spending, return_shift=0.0):
    result, _, _ = rs.simulate_portfolio(
        weights,
        annual_spending=spending,
        return_shift=return_shift
    )
    return result["Ruin Probability (%)"]


def sustainable_spending(weights, return_shift=0.0):
    # With the same random scenarios, the probability of ruin can only
    # increase when spending increases. We can therefore use a binary
    # search on the spending grid instead of testing every level.
    low, high = 0, len(SPENDING_GRID) - 1

    if ruin_probability(
        weights, SPENDING_GRID[low], return_shift
    ) > MAX_RUIN_PROBABILITY:
        return np.nan

    while low < high:
        mid = (low + high + 1) // 2
        ruin = ruin_probability(
            weights, SPENDING_GRID[mid], return_shift
        )
        if ruin <= MAX_RUIN_PROBABILITY:
            low = mid
        else:
            high = mid - 1

    return float(SPENDING_GRID[low])


# 4. RUN ALL CANDIDATES

rows = []

print("\n=== OBJECTIVE-BASED PORTFOLIO SELECTION ===")

for gamma, max_single in itertools.product(
    GAMMAS, MAX_SINGLE_ETF_VALUES
):
    weights = optimize_portfolio(gamma, max_single)

    print(f"Gamma {gamma:.2f} | Max single ETF {max_single:.0%}")

    result, _, _ = rs.simulate_portfolio(weights)

    rows.append({
        "Gamma": gamma,
        "Max Single ETF (%)": max_single * 100,
        "Client Constraints": np.isclose(
            max_single, CLIENT_MAX_SINGLE_ETF
        ),
        "Expected Return (%)": weights @ mu * 100,
        "Volatility (%)": np.sqrt(weights @ cov @ weights) * 100,
        "Ruin at Target Spending (%)":
            result["Ruin Probability (%)"],
        "Meets Objective": (
            result["Ruin Probability (%)"] <= MAX_RUIN_PROBABILITY
        ),
        "Median Final Real Wealth ($M)":
            result["Median Final Real Wealth ($M)"],
        "Sustainable Spending ($)": sustainable_spending(weights),
        "Sustainable Spending, -1 pp Returns ($)":
            sustainable_spending(weights, return_shift=0.01),
        **{
            f"{asset} (%)": weight * 100
            for asset, weight in zip(assets, weights)
        },
    })

# Some gamma values give the same portfolio once all limits bind.
# On ties, we keep the lowest gamma (the least return-seeking one).
results_df = pd.DataFrame(rows).sort_values(
    ["Sustainable Spending ($)", "Gamma"],
    ascending=[False, True]
)

results_df.to_csv(
    DATA_DIR / "objective_selection.csv",
    index=False
)

display_cols = [
    "Gamma", "Max Single ETF (%)", "Expected Return (%)",
    "Volatility (%)", "Ruin at Target Spending (%)",
    "Sustainable Spending ($)",
    "Sustainable Spending, -1 pp Returns ($)",
]

pd.set_option("display.width", 200)
print("\n=== RESULTS (sorted by sustainable spending) ===")
print(results_df[display_cols].round(2).to_string(index=False))

# 5. RECOMMENDATION

current = results_df[
    np.isclose(results_df["Gamma"], CLIENT_GAMMA)
    & results_df["Client Constraints"]
].iloc[0]

client_set = results_df[results_df["Client Constraints"]]
best_client = client_set.iloc[0]
best_overall = results_df.iloc[0]

print("\n=== RECOMMENDATION ===")
print(
    f"Current portfolio (gamma {CLIENT_GAMMA}, max single ETF "
    f"{CLIENT_MAX_SINGLE_ETF:.0%}): ruin at "
    f"${TARGET_SPENDING:,.0f} = "
    f"{current['Ruin at Target Spending (%)']:.2f}%"
)

if client_set["Meets Objective"].any():
    print(
        "At least one portfolio meets the objective under the "
        "client's constraints."
    )
else:
    print(
        f"No portfolio supports ${TARGET_SPENDING:,.0f} per year "
        f"with ruin <= {MAX_RUIN_PROBABILITY:.0f}% under the "
        "client's constraints."
    )

print(
    f"Option A - keep the client's constraints: spend at most "
    f"${best_client['Sustainable Spending ($)']:,.0f} per year "
    f"(gamma {best_client['Gamma']:.2f})."
)
print(
    f"Option B - relax the single-ETF limit to "
    f"{best_overall['Max Single ETF (%)']:.0f}%: ruin at "
    f"${TARGET_SPENDING:,.0f} = "
    f"{best_overall['Ruin at Target Spending (%)']:.2f}%, "
    f"sustainable spending "
    f"${best_overall['Sustainable Spending ($)']:,.0f} "
    f"(gamma {best_overall['Gamma']:.2f})."
)
print(
    "With expected returns 1 pp lower, the best sustainable spending "
    "is "
    f"${results_df['Sustainable Spending, -1 pp Returns ($)'].max():,.0f}"
    " per year."
)

# 6. PLOT: EXPECTED RETURN VS SUSTAINABLE SPENDING

plt.figure(figsize=(11, 6))

for max_single in MAX_SINGLE_ETF_VALUES:
    subset = results_df[
        np.isclose(results_df["Max Single ETF (%)"], max_single * 100)
    ]
    plt.scatter(
        subset["Expected Return (%)"],
        subset["Sustainable Spending ($)"] / 1e3,
        s=70,
        label=f"Max single ETF {max_single:.0%}"
    )

plt.scatter(
    current["Expected Return (%)"],
    current["Sustainable Spending ($)"] / 1e3,
    s=250,
    facecolors="none",
    edgecolors="black",
    linewidths=2,
    label="Current portfolio (gamma 0.10, 40%)"
)

plt.axhline(
    TARGET_SPENDING / 1e3,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label="Target spending ($750k)"
)

plt.xlabel("Expected Annual Return (%)")
plt.ylabel("Sustainable Spending, Ruin <= 10% ($ thousands)")
plt.title(
    "NBA Retirement Wealth Management\n"
    "Objective-Based Portfolio Selection"
)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    DATA_DIR / "objective_selection.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
