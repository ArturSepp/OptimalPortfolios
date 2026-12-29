"""Inspect the ten synthetic assets used by the one-date solver examples.

Run python -m examples.solvers.one_date, then try
python -m examples.solvers.min_variance --sample. Neither command downloads data.
"""

from enum import Enum
import argparse

import pandas as pd
import qis
from qis.datasets import generate_synthetic_universe

from optimalportfolios import compute_tre_turnover_stats


def sample_data():
    """Return clean QIS business-day prices and the matching asset-class labels."""
    return generate_synthetic_universe(
        start="2010-01-04", end="2025-12-31", seed=20260725, apply_quirks=False,
    )


def sample_portfolio():
    """Align prices, asset-class exposures and an equal-weight starting portfolio."""
    data = sample_data()
    groups = data.group_data
    benchmark = pd.Series(1 / len(groups), index=groups.index)
    return data.prices, qis.set_group_loadings(group_data=groups), benchmark, groups


def solver_options(scenarios, description):
    """Keep the rolling default and make both single-date routes discoverable."""
    parser = argparse.ArgumentParser(description=description)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sample", action="store_true",
                       help="Solve once on synthetic data without downloads, figures or reports.")
    modes.add_argument("--one-step", action="store_true",
                       help="Download prices and solve once instead of running the rolling report.")
    args = parser.parse_args()
    if args.sample or args.one_step:
        return scenarios.ONE_STEP_OPTIMISATION, args.sample
    return scenarios.ROLLING_OPTIMISATION, False


def check_outcome(outcome):
    """Keep a rejected or fallback solution visible to the reader."""
    print(f"Solver {outcome.solver}, status {outcome.status}, accepted {outcome.accepted}, "
          f"compliant {outcome.compliant}, fallback {outcome.fallback_source}")
    if not outcome.accepted or not outcome.compliant:
        raise RuntimeError(f"No accepted allocation: {outcome.reason}")


def show_allocation(weights, benchmark, covariance, groups, scores=None):
    """Compare with the same starting benchmark, in percentages of portfolio value."""
    table = pd.DataFrame({"start %": 100 * benchmark, "final %": 100 * weights,
                          "change (pp)": 100 * (weights - benchmark)})
    if scores is not None:
        table["score"] = scores
    print(table.round(2).to_string())
    print("\nAsset classes including all positions")
    grouped = table[["start %", "final %", "change (pp)"]].groupby(groups).sum()
    print(grouped.round(2).to_string())
    te, turnover, score, vol, benchmark_vol = compute_tre_turnover_stats(
        covar=covariance.loc[weights.index, weights.index].to_numpy(),
        benchmark_weights=benchmark.loc[weights.index], weights=weights,
        weights_0=benchmark.loc[weights.index], alphas=scores,
    )
    print(f"Annual volatility {vol:.2%} vs benchmark {benchmark_vol:.2%}")
    print(f"Annual tracking error {te:.2%}, gross turnover {turnover:.2%}")
    if scores is not None:
        print(f"Portfolio momentum score {score:.3f}")
    return table


class Locals(Enum):
    """Identify the example accepted by run_local."""
    ONE_DATE = 1


def run_local(local: Locals):
    """Show why equal weights across assets give unequal weights across groups."""
    if local is not Locals.ONE_DATE:
        raise ValueError(f'Unknown local case: {local}')
    data = sample_data()
    prices = data.prices
    start = pd.Series(1 / len(prices.columns), index=prices.columns)
    print(f"Synthetic prices from {prices.index[0].date()} to {prices.index[-1].date()}")
    print(pd.DataFrame({"asset class": data.group_data, "start %": 100 * start}).to_string())
    print("\nEqual asset weights, grouped (%)")
    print(start.groupby(data.group_data).sum().mul(100).to_string())
    print("\nNext: python -m examples.solvers.minimum_tracking_error --sample")
    print("The first holding starts at 10%. Its new limit is 3%. Where will 7% go?")


if __name__ == '__main__':
    run_local(local=Locals.ONE_DATE)
