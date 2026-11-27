
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from functools import lru_cache

from scipy import stats

# 1. CLIENT ASSUMPTIONS

CURRENT_AGE = 34
RETIREMENT_AGE = 37
FINAL_AGE = 95

INITIAL_WEALTH = 15_000_000
ANNUAL_CONTRIBUTION = 1_500_000
ANNUAL_SPENDING = 750_000

# Long-term US inflation, justified with FRED CPI data in macro_data.py
INFLATION = 0.025
ANNUAL_FEES = 0.005

N_SIMULATIONS = 10_000
RANDOM_SEED = 42

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# 2. LOAD HISTORICAL RETURNS

returns = pd.read_csv(
    DATA_DIR / "monthly_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

train = returns.loc[returns.index < "2022-02-01"].copy()

if train.empty:
    raise ValueError("Training data is empty.")

assets = train.columns.tolist()

# 3. LOAD PORTFOLIO WEIGHTS

def load_weights(filename, column=None):
    df = pd.read_csv(DATA_DIR / filename, index_col=0)

    # Choose the requested portfolio column
    if column is not None:
        if column not in df.columns:
            raise ValueError(
                f"Column '{column}' not found in {filename}. "
                f"Available columns: {df.columns.tolist()}"
            )
        series = df[column]

    else:
        numeric = df.select_dtypes(include="number")

        if numeric.shape[1] == 1:
            series = numeric.iloc[:, 0]
        else:
            raise ValueError(
                f"Multiple numeric columns in {filename}. "
                "Specify which portfolio column to use."
            )

    series.index = series.index.astype(str).str.strip()
    series = series.reindex(assets).fillna(0).astype(float)

    # Convert percentages to decimal weights if needed
    if series.sum() > 1.5:
        series = series / 100

    if not np.isclose(series.sum(), 1.0, atol=0.01):
        raise ValueError(
            f"Weights in {filename} sum to {series.sum():.4f}, "
            "not 1.0."
        )

    return series / series.sum()


portfolios = {
    "Constrained MVO": load_weights("optimal_weights.csv"),

    "ERC": load_weights("erc_weights.csv"),

    "Equal Weight Benchmark": pd.Series(
        1 / len(assets),
        index=assets
    )
}

# Alias for compatibility with other scripts
weights = portfolios

# 4. ESTIMATE RETURN DISTRIBUTION

# The return distribution is estimated on the training period
# (2006 to January 2022), the same data used to optimise the MVO weights.
# This favours the MVO portfolio in the simulation (in-sample bias):
# out of sample (2022-2026), the Equal Weight benchmark performed about
# as well as the MVO (see oos_backtesting.py). The gap in ruin
# probabilities between strategies should therefore be read as an upper
# bound, and return_sensitivity.py tests lower expected returns.

mu = train.mean().to_numpy()
cov = train.cov().to_numpy()

# Monthly returns have fatter tails than a normal distribution
# (more extreme months, e.g. 2008 or March 2020). We therefore draw
# portfolio returns from a Student-t distribution.
#
# The degrees of freedom are estimated by maximum likelihood on the
# portfolio's historical monthly returns over the training period
# (about 4.6 to 4.8 for our portfolios, i.e. clearly fat tails).
# They are bounded between 3 and 100 so that the variance stays finite
# (it requires more than 2 degrees of freedom); a value of 100 is
# practically a normal distribution.
MIN_T_DF = 3.0
MAX_T_DF = 100.0


@lru_cache(maxsize=512)
def _fit_t_df(weights_key):
    portfolio_history = train.to_numpy() @ np.asarray(weights_key)
    df, _, _ = stats.t.fit(portfolio_history)
    return float(np.clip(df, MIN_T_DF, MAX_T_DF))


def estimate_t_df(weights):
    # Rounded weights as cache key, so the fit is done once per portfolio
    return _fit_t_df(tuple(np.round(np.asarray(weights, dtype=float), 10)))

# 5. RETIREMENT MONTE CARLO SIMULATION


def simulate_portfolio(
    portfolio_weights,
    annual_spending=None,
    n_simulations=N_SIMULATIONS,
    seed=RANDOM_SEED,
    final_age=None,
    current_age=None,
    retirement_age=None,
    initial_wealth=None,
    annual_contribution=None,
    inflation=None,
    return_shift=0.0,
    store_paths=True
):
    # Use original assumptions unless the website supplies new values
    current_age = CURRENT_AGE if current_age is None else int(current_age)
    retirement_age = RETIREMENT_AGE if retirement_age is None else int(retirement_age)
    final_age = FINAL_AGE if final_age is None else int(final_age)

    initial_wealth = (
        INITIAL_WEALTH if initial_wealth is None else float(initial_wealth)
    )
    annual_contribution = (
        ANNUAL_CONTRIBUTION
        if annual_contribution is None
        else float(annual_contribution)
    )
    annual_spending = (
        ANNUAL_SPENDING if annual_spending is None else float(annual_spending)
    )
    inflation = INFLATION if inflation is None else float(inflation)

    if not current_age <= retirement_age < final_age:
        raise ValueError(
            "Planning ages must satisfy: current age <= retirement age < final age."
        )

    if min(initial_wealth, annual_contribution, annual_spending) < 0:
        raise ValueError("Wealth, contributions, and spending cannot be negative.")

    if n_simulations < 1:
        raise ValueError("Number of simulations must be positive.")

    w = np.asarray(portfolio_weights, dtype=float)

    if len(w) != len(assets):
        raise ValueError("Portfolio weights do not match assets.")

    if not np.all(np.isfinite(w)):
        raise ValueError("Portfolio weights must be finite.")

    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError("Portfolio weights must sum to 1.")

    months = (final_age - current_age) * 12
    retirement_month = (retirement_age - current_age) * 12

    rng = np.random.default_rng(seed)

    
    wealth = np.full(n_simulations, initial_wealth, dtype=float)

    paths = (
        np.zeros((n_simulations, months + 1), dtype=float)
        if store_paths else None
    )

    if store_paths:
        paths[:, 0] = initial_wealth


    ruined = np.zeros(n_simulations, dtype=bool)
    ruin_age = np.full(n_simulations, np.nan)

    monthly_inflation = (1 + inflation) ** (1 / 12) - 1
    monthly_fee = (1 + ANNUAL_FEES) ** (1 / 12) - 1

    # The portfolio keeps fixed weights, so we simulate its monthly
    # return directly (one draw per month) instead of six ETF returns.
    # This is much faster for the Streamlit app.
    # return_shift lowers the expected annual return (e.g. 0.01 = -1 pp)
    # to test less optimistic scenarios than the historical average.
    portfolio_mu = float(w @ mu) - float(return_shift) / 12
    portfolio_variance = float(w @ cov @ w)
    portfolio_sigma = np.sqrt(max(portfolio_variance, 0.0))

    # A standard Student-t variable with df degrees of freedom has a
    # variance of df / (df - 2). We rescale it so that the simulated
    # returns keep exactly the historical mean and volatility: only the
    # shape of the distribution (fatter tails) changes.
    t_df = estimate_t_df(w)
    t_scale = portfolio_sigma * np.sqrt((t_df - 2) / t_df)

    # Here we run the Monte Carlo simulation to see how the portfolio
    # could evolve from the player's current age until the chosen
    # planning age (95 by default).
    #
    # We keep the portfolio weights calculated during the training period
    # and generate 10,000 possible future investment scenarios by default.
    #
    # Each scenario represents one complete future path. Every month,
    # we generate a random portfolio return from a Student-t distribution
    # with the expected return and volatility estimated from the
    # training data.
    #
    # Before retirement at age 37 (by default), the player adds
    # $1.5 million per year to his portfolio, divided into monthly
    # contributions.
    #
    # After retirement, he stops contributing and starts withdrawing
    # $750,000 per year (by default), adjusted for inflation,
    # to finance his lifestyle.
    #
    # We also deduct investment management fees of 0.5% annually
    # under the default assumptions.
    #
    # The simulation tracks the total portfolio value rather than
    # individual ETF purchases or sales. The original target allocation
    # is assumed to remain the same throughout the simulation.
    #
    # If the portfolio cannot cover the required retirement spending,
    # that scenario is considered ruined.
    #
    # Finally, we calculate the percentage of simulated scenarios
    # in which the player runs out of money before the chosen
    # planning age.

    for month in range(months):
        age = current_age + month / 12

        portfolio_returns = (
            portfolio_mu
            + t_scale * rng.standard_t(t_df, size=n_simulations)
        )

        # During the NBA career, add contributions
        if month < retirement_month:
            wealth += annual_contribution / 12

        # After retirement, deduct inflation-adjusted spending
        else:
            nominal_spending = (
                annual_spending
                / 12
                * (1 + monthly_inflation) ** month
            )

            newly_ruined = (~ruined) & (wealth < nominal_spending)

            ruin_age[newly_ruined] = age
            ruined |= newly_ruined

            wealth = np.maximum(wealth - nominal_spending, 0.0)

        # Here we calculate the portfolio's monthly return after deducting
        # investment management fees.
        #
        # The portfolio_returns variable contains the randomly generated
        # monthly return for each of the Monte Carlo scenarios.
        #
        # We first convert the monthly return into a growth factor by adding 1.
        # We then multiply it by (1 - monthly_fee) to account for the
        # management fees, which are equivalent to 0.5% annually by default.
        #
        # Finally, we subtract 1 to obtain the net monthly return.
        # This net return is then applied to the portfolio's total wealth.
        #
        # These fees are separate from the retirement withdrawals, which
        # are used to finance the player's spending after the chosen
        # retirement age (37 by default).

        net_return = (
            (1 + portfolio_returns) * (1 - monthly_fee) - 1
        )

        wealth = np.maximum(wealth * (1 + net_return), 0.0)

        # Depleted portfolios remain depleted
        wealth[ruined] = 0.0

        # Record wealth in today's purchasing power
        if store_paths:
            paths[:, month + 1] = (
                wealth / (1 + monthly_inflation) ** (month + 1)
            )

    
    final_real_wealth = (
        paths[:, -1]
        if store_paths
        else wealth / (1 + monthly_inflation) ** months
    )


    result = {
        "Ruin Probability (%)": 100 * ruined.mean(),
        "Median Final Real Wealth ($M)":
            np.median(final_real_wealth) / 1e6,
        "Mean Final Real Wealth ($M)":
            np.mean(final_real_wealth) / 1e6,
        "5th Percentile Real Wealth ($M)":
            np.percentile(final_real_wealth, 5) / 1e6,
        "95th Percentile Real Wealth ($M)":
            np.percentile(final_real_wealth, 95) / 1e6,
        "Probability Real Growth (%)":
            100 * np.mean(final_real_wealth > initial_wealth)
    }

    return result, paths, ruin_age


# 6. RUN ORIGINAL SIMULATION

if __name__ == "__main__":

    all_results = {}
    all_paths = {}

    for name, w in portfolios.items():

        result, paths, ruin_age = simulate_portfolio(w)

        all_results[name] = result
        all_paths[name] = paths

    results_df = pd.DataFrame(all_results).T

    print("\n=== NBA RETIREMENT SIMULATION ===")
    print(results_df.round(2).to_string())

    results_df.to_csv(
        DATA_DIR / "retirement_results.csv"
    )

    # 7. MEDIAN REAL WEALTH GRAPH

    ages = np.linspace(
        CURRENT_AGE,
        FINAL_AGE,
        all_paths["Constrained MVO"].shape[1]
    )

    plt.figure(figsize=(12, 6))

    for name, paths in all_paths.items():

        median_wealth = np.median(paths, axis=0) / 1e6

        plt.plot(
            ages,
            median_wealth,
            label=name
        )

    plt.axvline(
        RETIREMENT_AGE,
        color="black",
        linestyle="--",
        label="NBA Retirement"
    )

    plt.title("NBA Player: Median Real Wealth Until Age 95")
    plt.xlabel("Age")
    plt.ylabel("Real Portfolio Wealth ($ Millions)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "retirement_median_wealth.png",
        dpi=300
    )

    plt.show()

    # 8. UNCERTAINTY GRAPH

    mvo_paths = all_paths["Constrained MVO"] / 1e6

    p5 = np.percentile(mvo_paths, 5, axis=0)
    p25 = np.percentile(mvo_paths, 25, axis=0)
    p50 = np.percentile(mvo_paths, 50, axis=0)
    p75 = np.percentile(mvo_paths, 75, axis=0)
    p95 = np.percentile(mvo_paths, 95, axis=0)

    plt.figure(figsize=(12, 6))

    plt.fill_between(
        ages,
        p5,
        p95,
        alpha=0.15,
        label="5th–95th Percentile"
    )

    plt.fill_between(
        ages,
        p25,
        p75,
        alpha=0.25,
        label="25th–75th Percentile"
    )

    plt.plot(
        ages,
        p50,
        linewidth=2,
        label="Median Real Wealth"
    )

    plt.axvline(
        RETIREMENT_AGE,
        color="black",
        linestyle="--"
    )

    plt.title(
        "Constrained MVO: Retirement Wealth Uncertainty"
    )
    plt.xlabel("Age")
    plt.ylabel("Real Portfolio Wealth ($ Millions)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "retirement_uncertainty.png",
        dpi=300
    )

    plt.show()
