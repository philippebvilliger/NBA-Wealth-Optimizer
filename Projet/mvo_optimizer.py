import numpy as np
from scipy.optimize import minimize

# Shared constrained mean-variance optimisation
#
# Same objective as constrained_MVO.py:
#     minimise 0.5 * w' Cov w - gamma * w' mu
# subject to:
#     - weights sum to 100% (no leverage), no short selling;
#     - at most `max_single_etf` in any single ETF;
#     - at most `max_equity` in equity ETFs (SPY + EFA);
#     - at most `max_gold` in gold (GLD).
#
# Used by objective_selection.py and by the Streamlit app, so that
# custom and recommended portfolios are built exactly the same way.

EQUITY_ETFS = ("SPY", "EFA")
MAX_GOLD = 0.10


def optimize_mvo(mu, cov, assets, gamma, max_single_etf, max_equity,
                 max_gold=MAX_GOLD):
    assets = list(assets)
    n = len(assets)
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)

    upper = np.array([
        min(max_gold, max_single_etf) if asset == "GLD"
        else max_single_etf
        for asset in assets
    ])
    equity_idx = [assets.index(a) for a in EQUITY_ETFS if a in assets]
    other_idx = [i for i in range(n) if i not in equity_idx]

    # The limits must leave room to invest 100% of the portfolio
    max_investable = (
        min(max_equity, upper[equity_idx].sum())
        + upper[other_idx].sum()
    )
    if max_investable < 1.0 - 1e-9:
        raise ValueError(
            "These limits are too tight: the portfolio cannot be fully "
            f"invested (at most {max_investable:.0%} can be allocated)."
        )

    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        {"type": "ineq",
         "fun": lambda w: max_equity - np.sum(w[equity_idx])},
    ]

    result = minimize(
        lambda w: 0.5 * w @ cov @ w - gamma * w @ mu,
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, u) for u in upper],
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 3000},
    )

    if not result.success:
        raise RuntimeError(result.message)

    weights = np.clip(result.x, 0.0, None)
    return weights / weights.sum()
