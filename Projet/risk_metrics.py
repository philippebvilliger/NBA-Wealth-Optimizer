
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Data

DATA_DIR = Path("data")

returns = pd.read_csv(
    DATA_DIR / "monthly_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

returns.columns.name = None

train = returns.loc[returns.index < "2022-02-01"]
test = returns.loc[returns.index >= "2022-02-01"]

assets = train.columns.tolist()

if train.empty or test.empty:
    raise ValueError("Training or test data is empty.")

# Covariance estimated only from training data
cov = train.cov() * 12
asset_vols = np.sqrt(np.diag(cov.to_numpy()))

# PF weights

mvo_df = pd.read_csv(
    DATA_DIR / "optimal_weights.csv"
)

erc_df = pd.read_csv(
    DATA_DIR / "erc_weights.csv"
)

portfolios = {
    "Constrained MVO": (
        mvo_df.set_index("ETF")["Weight"]
        .reindex(assets)
    ),
    "ERC": (
        erc_df.set_index("ETF")["Weight"]
        .reindex(assets)
    )
}

# Same benchmark as the previous backtest
portfolios["Equal Weight Benchmark"] = pd.Series(
    1 / len(assets),
    index=assets
)

for name, w in portfolios.items():
    if w.isna().any():
        raise ValueError(f"Missing weights for {name}")

    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"Weights do not sum to 100%: {name}"
        )

# Here we calculate Value at Risk (VaR) and Expected Shortfall (ES)
# using the actual monthly portfolio returns from the testing period.
#
# VaR at 95% gives us the loss threshold associated with the worst
# 5% of monthly returns. For example, a VaR of 4% means that around
# 5% of the observed months had losses greater than 4%.
#
# Expected Shortfall calculates the
# average loss during those worst 5% of months.
#
# We use the historical method, meaning we calculate these measures
# directly from observed returns rather than assuming a specific
# probability distribution.
#
# These two measures help us understand the downside risk of each
# portfolio, especially how severe losses can be in bad market periods.
#
# Limitation: the test period only has about 57 monthly returns, so the
# worst 5% of months are only about 3 observations. These VaR and ES
# estimates are therefore indicative and sensitive to single months.

def historical_var_es(monthly_returns, confidence=0.95):
    """
    Returns positive loss magnitudes.
    Monthly historical VaR and ES.
    """

    r = np.asarray(monthly_returns, dtype=float)

    if len(r) == 0 or not np.isfinite(r).all():
        raise ValueError("Invalid return observations")

    alpha = 1 - confidence
    cutoff = np.quantile(r, alpha)

    var = -cutoff

    # Historical tail average
    tail_returns = r[r <= cutoff]
    es = -tail_returns.mean()

    return var, es

# Diveersification and RCs

def portfolio_volatility(w):
    weights = w.to_numpy(dtype=float)
    return np.sqrt(
        weights @ cov.to_numpy() @ weights
    )


def diversification_ratio(w):
    weights = w.to_numpy(dtype=float)

    weighted_asset_vol = weights @ asset_vols
    port_vol = portfolio_volatility(w)

    return weighted_asset_vol / port_vol


def risk_contributions(w):
    weights = w.to_numpy(dtype=float)
    covariance = cov.to_numpy()

    vol = portfolio_volatility(w)

    marginal = covariance @ weights
    absolute_rc = weights * marginal / vol

    # Percentage of total portfolio volatility
    percentage_rc = absolute_rc / vol

    return pd.Series(
        percentage_rc,
        index=assets
    )

# Realized OOS returns

# Reuse the returns produced by our previous
# backtest (annual rebalancing).
oos_returns = pd.read_csv(
    DATA_DIR / "backtest_monthly_returns.csv",
    index_col=0,
    parse_dates=True
).sort_index()

# Ensure the dates match the reserved test period
oos_returns = oos_returns.reindex(test.index)

if oos_returns.isna().any().any():
    raise ValueError(
        "Backtest returns contain missing observations."
    )

# Calculate risk metrics for each portfolio
risk_results = {}
rc_results = {}

for name, weights in portfolios.items():

    r = oos_returns[name]

    # Historical monthly downside risk, test period
    var_95, es_95 = historical_var_es(r)

    # Realized annualized volatility
    realized_vol = r.std(ddof=1) * np.sqrt(12)

    # Maximum drawdown, including initial wealth
    wealth = np.concatenate((
        [1.0],
        (1 + r).cumprod().to_numpy()
    ))

    running_peak = np.maximum.accumulate(wealth)
    max_dd = np.min(wealth / running_peak - 1)

    # Training-sample diversification estimates
    dr = diversification_ratio(weights)
    rc = risk_contributions(weights)

    # Herfindahl concentration index
    hhi = np.sum(weights.to_numpy() ** 2)

    risk_results[name] = {
        "Monthly VaR 95% (%)": var_95 * 100,
        "Monthly ES 95% (%)": es_95 * 100,
        "Realized Volatility (%)": realized_vol * 100,
        "Max Drawdown (%)": max_dd * 100,
        "Diversification Ratio": dr,
        "Herfindahl Index": hhi
    }

    rc_results[name] = rc

metrics = pd.DataFrame(risk_results).T
risk_contribution_df = pd.DataFrame(rc_results)

print("\n=== PORTFOLIO RISK COMPARISON ===")
print(metrics.round(3).to_string())

print("\n=== RISK CONTRIBUTIONS (%) ===")
print((risk_contribution_df * 100).round(2).to_string())

# Plot downside risk 

fig, ax = plt.subplots(figsize=(11, 6))

plot_data = metrics[[
    "Monthly VaR 95% (%)",
    "Monthly ES 95% (%)"
]]

plot_data.plot(
    kind="bar",
    ax=ax,
    width=0.7
)

ax.set_title(
    "Out-of-Sample Monthly Downside Risk"
)
ax.set_xlabel("Portfolio")
ax.set_ylabel("Loss (%)")
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    DATA_DIR / "risk_var_es.png",
    dpi=300
)

# Plot RCs

ax = (risk_contribution_df * 100).plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

ax.set_title(
    "Portfolio Risk Contributions — Training Covariance"
)
ax.set_xlabel("ETF")
ax.set_ylabel("Contribution to Portfolio Volatility (%)")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(
    DATA_DIR / "risk_contributions.png",
    dpi=300
)

# save results

metrics.to_csv(
    DATA_DIR / "risk_metrics.csv"
)

risk_contribution_df.to_csv(
    DATA_DIR / "risk_contributions.csv"
)


# Display charts after saving everything
plt.show()
