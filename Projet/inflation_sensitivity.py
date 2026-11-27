import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import retirement_simulation as rs


# 1. SETTINGS

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Annual inflation scenarios:
# - 2.0%: return to the Federal Reserve target
# - 2.5%: base case, close to the 2006-2026 CPI average (macro_data.py)
# - 3.5%: long-run US CPI average since 1947 (macro_data.py),
#   i.e. a persistently higher inflation regime
INFLATION_SCENARIOS = [0.020, 0.025, 0.035]

MAX_RUIN_PROBABILITY = 10.0  # percent

portfolios = rs.portfolios

# 2. RUN THE RETIREMENT SIMULATION FOR EACH SCENARIO

# Inflation affects the simulation in two ways:
# - retirement spending grows with inflation every month, so higher
#   inflation means larger nominal withdrawals;
# - final wealth is reported in today's dollars, so higher inflation
#   also reduces its real value.
#
# Portfolio returns are still drawn from the same nominal distribution
# estimated on the training period. In practice, higher inflation would
# probably come with higher nominal yields (especially for TIP), so the
# 3.5% scenario should be read as a stress test, not as a forecast.

results = []

print("\n=== INFLATION SENSITIVITY ANALYSIS ===")

for inflation in INFLATION_SCENARIOS:

    for portfolio_name, weights in portfolios.items():

        result, _, _ = rs.simulate_portfolio(
            weights,
            inflation=inflation
        )

        results.append({
            "Inflation (%)": inflation * 100,
            "Portfolio": portfolio_name,
            "Ruin Probability (%)":
                result["Ruin Probability (%)"],
            "Median Final Real Wealth ($M)":
                result["Median Final Real Wealth ($M)"],
            "5th Percentile Real Wealth ($M)":
                result["5th Percentile Real Wealth ($M)"],
        })

results_df = pd.DataFrame(results)

results_df.to_csv(
    DATA_DIR / "inflation_sensitivity.csv",
    index=False
)

for metric in [
    "Ruin Probability (%)",
    "Median Final Real Wealth ($M)"
]:
    print(f"\n{metric}")
    print(
        results_df.pivot(
            index="Portfolio",
            columns="Inflation (%)",
            values=metric
        ).reindex(list(portfolios)).round(2).to_string()
    )

# 3. PLOT RUIN PROBABILITY BY INFLATION SCENARIO

summary = results_df.pivot(
    index="Portfolio",
    columns="Inflation (%)",
    values="Ruin Probability (%)"
).reindex(list(portfolios))

x = np.arange(len(summary.index))
width = 0.25

plt.figure(figsize=(11, 6))

for i, inflation in enumerate(summary.columns):
    plt.bar(
        x + (i - 1) * width,
        summary[inflation],
        width=width,
        label=f"Inflation {inflation:.1f}%"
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
    "Inflation Sensitivity Analysis"
)
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    DATA_DIR / "inflation_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
