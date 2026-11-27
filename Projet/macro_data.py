import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Macroeconomic data from FRED (downloaded manually as CSV into data/):
#
# - TB3MS: 3-Month Treasury Bill secondary market rate, monthly average,
#   in annual percent. We use it as the historical risk-free rate in
#   the out-of-sample Sharpe ratios instead of a constant 2%.
#
# - CPIAUCSL: Consumer Price Index for All Urban Consumers,
#   seasonally adjusted. We use it to justify the long-term inflation
#   assumption of the retirement simulation (2.5% per year).
#
# To stay consistent with the rest of the project, the inflation
# assumption is justified with the training period only (2006 to
# January 2022). Later data is shown for information.

DATA_DIR = Path(__file__).resolve().parent / "data"

TRAIN_START = "2006-02-01"
TEST_START = "2022-02-01"


def load_fred_series(filename):
    df = pd.read_csv(
        DATA_DIR / filename,
        index_col=0,
        parse_dates=True,
        na_values="."
    )
    series = df.iloc[:, 0].astype(float).dropna()

    # FRED dates monthly observations on the first day of the month.
    # We use monthly periods so they can be matched with our
    # month-end ETF returns.
    series.index = series.index.to_period("M")
    return series.sort_index()


def load_monthly_risk_free(dates):
    # Returns the monthly risk-free rate for each date in `dates`.
    #
    # TB3MS is an annualized rate in percent, so we convert it into
    # an equivalent monthly rate: (1 + r)^(1/12) - 1.
    #
    # If the FRED file stops before the end of our return data, the
    # last available rate is carried forward and a warning is printed.

    tb3ms = load_fred_series("TB3MS.csv")
    periods = pd.DatetimeIndex(dates).to_period("M")

    aligned = tb3ms.reindex(periods)
    missing = aligned.isna()

    if missing.any():
        if periods[missing].min() < tb3ms.index.min():
            raise ValueError(
                "TB3MS.csv starts after the first return date."
            )
        print(
            f"WARNING: TB3MS missing for {missing.sum()} month(s) "
            f"({periods[missing].min()} to {periods[missing].max()}). "
            "Last available rate carried forward. "
            "Re-download TB3MS from FRED to update."
        )
        aligned = aligned.ffill()

    monthly_rf = (1 + aligned / 100) ** (1 / 12) - 1
    return pd.Series(monthly_rf.to_numpy(), index=dates)


def annualized_inflation(cpi, start, end=None):
    # Geometric average annual inflation between two CPI observations
    window = cpi.loc[pd.Period(start, "M"):]
    if end is not None:
        window = window.loc[:pd.Period(end, "M")]

    n_months = len(window) - 1
    total_growth = window.iloc[-1] / window.iloc[0]
    return total_growth ** (12 / n_months) - 1, window


if __name__ == "__main__":

    tb3ms = load_fred_series("TB3MS.csv")
    cpi = load_fred_series("CPIAUCSL.csv")

    print("=== FRED DATA ===")
    print(f"TB3MS:    {tb3ms.index.min()} to {tb3ms.index.max()}")
    print(f"CPIAUCSL: {cpi.index.min()} to {cpi.index.max()}")

    # 1. Risk-free rate over our two periods

    train_end = pd.Period(TEST_START, "M") - 1
    rf_train = tb3ms.loc[pd.Period(TRAIN_START, "M"):train_end]
    rf_test = tb3ms.loc[pd.Period(TEST_START, "M"):]

    print("\n=== 3-MONTH T-BILL RATE (TB3MS) ===")
    print(f"Training average: {rf_train.mean():.2f}%")
    print(f"Testing average:  {rf_test.mean():.2f}%")

    # 2. Historical inflation

    infl_train, _ = annualized_inflation(cpi, TRAIN_START, train_end)
    infl_full, cpi_window = annualized_inflation(cpi, TRAIN_START)
    infl_long, _ = annualized_inflation(cpi, cpi.index.min())

    yoy = cpi.pct_change(12).dropna() * 100

    print("\n=== HISTORICAL US INFLATION (CPIAUCSL) ===")
    print(f"Training period ({TRAIN_START[:7]} to {train_end}): "
          f"{infl_train * 100:.2f}% per year")
    print(f"{TRAIN_START[:7]} to {cpi.index.max()}: "
          f"{infl_full * 100:.2f}% per year")
    print(f"{cpi.index.min()} to {cpi.index.max()}: "
          f"{infl_long * 100:.2f}% per year")
    print(f"Peak year-over-year inflation: {yoy.max():.2f}% "
          f"({yoy.idxmax()})")

    # Inflation averaged about 2.2% per year over the training period,
    # and about 2.6% once the post-2021 inflation surge is included.
    # Our 2.5% assumption therefore matches the 2006-2026 history
    # and adds a margin over the training average.
    # The scenarios in inflation_sensitivity.py cover a return to the
    # Fed target (2%) and the long-run US average since 1947 (about
    # 3.5%), which includes the high-inflation 1970s and early 1980s.

    summary = pd.Series({
        "T-bill average, training (%)": rf_train.mean(),
        "T-bill average, testing (%)": rf_test.mean(),
        "Inflation, training (% p.a.)": infl_train * 100,
        f"Inflation, {TRAIN_START[:7]} to {cpi.index.max()} (% p.a.)":
            infl_full * 100,
        f"Inflation, {cpi.index.min()} to {cpi.index.max()} (% p.a.)":
            infl_long * 100,
        "Simulation assumption (% p.a.)": 2.5,
    }, name="Value")

    summary.to_csv(DATA_DIR / "macro_summary.csv")

    # 3. Plot both series

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    tb3ms_plot = tb3ms.loc[pd.Period(TRAIN_START, "M"):]
    axes[0].plot(tb3ms_plot.index.to_timestamp(), tb3ms_plot,
                 linewidth=2)
    axes[0].axhline(2.0, color="gray", linestyle=":",
                    label="Previous constant assumption (2%)")
    axes[0].set_ylabel("Annual rate (%)")
    axes[0].set_title("3-Month US Treasury Bill Rate (TB3MS)")

    yoy_plot = yoy.loc[pd.Period(TRAIN_START, "M"):]
    axes[1].plot(yoy_plot.index.to_timestamp(), yoy_plot,
                 linewidth=2, label="Year-over-year CPI inflation")
    axes[1].axhline(2.5, color="black", linestyle="--",
                    label="Simulation assumption (2.5%)")
    axes[1].axhline(infl_train * 100, color="gray", linestyle=":",
                    label=f"Training average ({infl_train * 100:.2f}%)")
    axes[1].set_ylabel("Inflation (%)")
    axes[1].set_title("US CPI Inflation (CPIAUCSL)")

    for ax in axes:
        ax.axvline(pd.Timestamp(TEST_START), color="red",
                   linestyle="--", alpha=0.5)
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(DATA_DIR / "macro_data.png", dpi=300)
    plt.show()
