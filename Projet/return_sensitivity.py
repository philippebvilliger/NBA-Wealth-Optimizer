import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import retirement_simulation as rs


# 1. SETTINGS

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Expected return scenarios (portfolio weights unchanged):
# - Baseline: historical average returns of the training period
# - Conservative: expected annual return minus 1 percentage point
# - Pessimistic: expected annual return minus 2 percentage points
#
# Why: the training period (2006 to January 2022) was very favourable
# to bonds, since interest rates fell for most of it and bond prices
# rose. Over a 61-year horizon (age 34 to 95), future returns may be
# lower than this historical average.
#
# The scenarios are deliberately asymmetric (no "+1 pp" case):
# the 2006-2022 historical average is already a favourable assumption,
# and for a retiree the relevant risk is the downside (running out of
# money), not a larger surplus.
RETURN_SCENARIOS = {
    "Baseline": 0.00,
    "Conservative (-1 pp)": 0.01,
    "Pessimistic (-2 pp)": 0.02,
}

MAX_RUIN_PROBABILITY = 10.0  # percent

portfolios = rs.portfolios

# 2. RUN THE RETIREMENT SIMULATION FOR EACH SCENARIO

# Only the expected return changes: volatility, correlations,
# inflation, fees, contributions and spending stay the same.

results = []

print("\n=== EXPECTED RETURN SENSITIVITY ANALYSIS ===")

for scenario, shift in RETURN_SCENARIOS.items():

    for portfolio_name, weights in portfolios.items():

        result, _, _ = rs.simulate_portfolio(
            weights,
            return_shift=shift
        )

        expected_return = (
            float(np.asarray(weights) @ rs.mu) * 12 - shift
        )

        results.append({
            "Scenario": scenario,
            "Portfolio": portfolio_name,
            "Expected Annual Return (%)": expected_return * 100,
            "Ruin Probability (%)":
                result["Ruin Probability (%)"],
            "Median Final Real Wealth ($M)":
                result["Median Final Real Wealth ($M)"],
            "95th Percentile Real Wealth ($M)":
                result["95th Percentile Real Wealth ($M)"],
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA_DIR / "return_sensitivity.csv",
    index=False
)

for metric in [
    "Expected Annual Return (%)",
    "Ruin Probability (%)",
    "Median Final Real Wealth ($M)"
]:
    print(f"\n{metric}")
    print(
        results_df.pivot(
            index="Portfolio",
            columns="Scenario",
            values=metric
        ).reindex(
            index=list(portfolios),
            columns=list(RETURN_SCENARIOS)
        ).round(2).to_string()
    )

# 3. PLOT RUIN PROBABILITY BY SCENARIO

summary = results_df.pivot(
    index="Portfolio",
    columns="Scenario",
    values="Ruin Probability (%)"
).reindex(
    index=list(portfolios),
    columns=list(RETURN_SCENARIOS)
)

x = np.arange(len(summary.index))
width = 0.25

plt.figure(figsize=(11, 6))

for i, scenario in enumerate(summary.columns):
    plt.bar(
        x + (i - 1) * width,
        summary[scenario],
        width=width,
        label=scenario
    )

plt.axhline(
    MAX_RUIN_PROBABILITY,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label="10% Ruin Probability Threshold"
)

plt.xticks(x, summary.index)
plt.ylabel("Probability of Ruin Before Age 95 (%)")
plt.title(
    "NBA Retirement Wealth Management\n"
    "Expected Return Sensitivity Analysis"
)
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    DATA_DIR / "return_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
