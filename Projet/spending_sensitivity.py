
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import retirement_simulation as rs


# 1. SETTINGS

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Annual retirement spending, expressed in today's dollars
SPENDING_LEVELS = np.arange(
    500_000,
    1_500_001,
    100_000
)

# Maximum acceptable probability of running out of money
MAX_RUIN_PROBABILITY = 10.0  # percent

# Use the portfolio weights defined in retirement_simulation.py
portfolios = rs.portfolios

# 2. RUN SPENDING SENSITIVITY ANALYSIS

results = []

print("\n=== NBA SPENDING SENSITIVITY ANALYSIS ===")

for spending in SPENDING_LEVELS:

    for portfolio_name, weights in portfolios.items():

        print(
            f"Running {portfolio_name} | "
            f"Annual spending: ${spending:,.0f}"
        )

        # The function returns three objects:result, wealth paths, and ruin ages
        result, paths, ruin_age = rs.simulate_portfolio(
            weights,
            annual_spending=spending
        )

        # Check the actual result structure
        if not isinstance(result, dict):
            raise TypeError(
                "Expected the first simulation output "
                "to be a dictionary."
            )

        # Support either a fractional or percentage key
        if "ruin_probability" in result:
            ruin_probability = float(
                result["ruin_probability"]
            )

            # Assumes the stored value is a fraction (0 to 1), verify this against your retirement simulation
            ruin_probability *= 100

        elif "Ruin Probability (%)" in result:
            ruin_probability = float(
                result["Ruin Probability (%)"]
            )

        else:
            raise KeyError(
                "Ruin probability key not found. "
                f"Available keys: {list(result.keys())}"
            )

        results.append({
            "Annual Spending": spending,
            "Portfolio": portfolio_name,
            "Ruin Probability (%)": ruin_probability
        })

# 3. CREATE RESULTS TABLE

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA_DIR / "spending_sensitivity.csv",
    index=False
)

print("\n=== SPENDING SENSITIVITY RESULTS ===")

summary = results_df.pivot(
    index="Annual Spending",
    columns="Portfolio",
    values="Ruin Probability (%)"
)

print(summary.round(2).to_string())

# 4. SUSTAINABLE SPENDING THRESHOLD

# Here we determine how much the NBA player can spend each year
# while keeping the probability of running out of money at or below 10%.
#
# We have already run the retirement simulation for different annual
# spending levels, from $500,000 to $1.5 million in $100,000 steps.
#
# For each investment strategy, we select the spending levels where
# the simulated probability of ruin is less than or equal to 10%.
#
# We then take the highest spending amount that satisfies this
# condition and consider it our sustainable spending estimate.
#
# We only select from the spending levels we tested. 
# For example, the highest tested sustainable
# spending for MVO is $700,000 annually, while the separate
# retirement simulation at $750,000 produced a ruin probability
# of 10.57%, slightly above our limit.
#
# This allows us to compare which strategy supports the highest
# retirement spending without exceeding our chosen risk threshold.
#
# Because of the $100,000 steps, this is a lower bound. For a more
# precise estimate, objective_selection.py searches in $10,000 steps
# and finds a sustainable spending of $740,000 for the MVO portfolio.

print("\n=== MAXIMUM TESTED SUSTAINABLE SPENDING ===")
print(
    f"Target: Ruin probability <= "
    f"{MAX_RUIN_PROBABILITY:.0f}%"
)

for portfolio_name in portfolios:

    subset = results_df[
        (results_df["Portfolio"] == portfolio_name)
        &
        (
            results_df["Ruin Probability (%)"]
            <= MAX_RUIN_PROBABILITY
        )
    ]

    if subset.empty:
        print(
            f"{portfolio_name}: No tested spending level "
            "satisfies the risk threshold."
        )
    else:
        maximum_spending = subset[
            "Annual Spending"
        ].max()

        print(
            f"{portfolio_name}: "
            f"${maximum_spending:,.0f} per year"
        )

# 5. PLOT SPENDING VS PROBABILITY OF RUIN

plt.figure(figsize=(11, 6))

for portfolio_name in portfolios:

    subset = results_df[
        results_df["Portfolio"] == portfolio_name
    ].sort_values("Annual Spending")

    plt.plot(
        subset["Annual Spending"] / 1_000_000,
        subset["Ruin Probability (%)"],
        marker="o",
        linewidth=2,
        label=portfolio_name
    )

# Client's maximum acceptable probability of ruin
plt.axhline(
    MAX_RUIN_PROBABILITY,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label="10% Ruin Probability Threshold"
)

# Client's original spending objective
plt.axvline(
    0.75,
    color="gray",
    linestyle=":",
    linewidth=1.5,
    label="Original Spending Target ($750k)"
)

plt.xlabel("Annual Retirement Spending ($ Millions)")
plt.ylabel("Probability of Ruin Before Age 95 (%)")

plt.title(
    "NBA Retirement Wealth Management\n"
    "Spending Sensitivity Analysis"
)

plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    DATA_DIR / "spending_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()