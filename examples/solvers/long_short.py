"""How do short positions change gross and net exposure?

Run python -m examples.solvers.long_short --sample on the minimal backtest's prices.
Without --sample this downloads eight ETFs and writes a QIS factsheet.
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd
import qis

from optimalportfolios import (
    Constraints, EwmaCovarEstimator, PortfolioObjective, compute_rolling_optimal_weights,
)
import optimalportfolios.local_path as lp
from examples.backtests.minimal_backtest import simulate, universe


def main():
    """Allow negative weights and compare the signed and absolute position totals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use offline prices, no reports.")
    args = parser.parse_args()
    prices, benchmark, groups, period = universe(
        args.sample, qis.TimePeriod('31Dec2007', '17Apr2025'),
    )

    # Each holding can be short or long. The sum can vary between -100% and +100%.
    # A zero net exposure would require both exposure limits to be zero.
    constraints = Constraints(
        is_long_only=False, min_exposure=-1., max_exposure=1.,
        min_weights=pd.Series(-.25, index=prices.columns),
        max_weights=pd.Series(.25, index=prices.columns),
    )
    # Risk uses a span of 52 weekly returns. Refresh the target at quarter ends.
    estimator = EwmaCovarEstimator(returns_freq='W-WED', span=52, rebalancing_freq='QE')
    covars = estimator.fit_rolling_covars(prices=prices, time_period=period)
    weights = compute_rolling_optimal_weights(
        prices=prices, portfolio_objective=PortfolioObjective.MAXIMUM_SHARPE_RATIO,
        constraints=constraints, covar_dict=covars, time_period=period,
        rebalancing_freq='QE', span=52,
    )
    print("Net sums signed weights. Gross adds the absolute sizes of longs and shorts.")
    portfolio = simulate(prices, weights, groups, "LongShortPortfolio")
    if not args.sample:
        figs = qis.generate_strategy_factsheet(
            portfolio_data=portfolio, benchmark_prices=benchmark,
            add_weights_turnover_sheet=True, time_period=period,
            **qis.fetch_default_report_kwargs(time_period=period),
        )
        qis.save_figs_to_pdf(
            figs=figs, file_name=f"{portfolio.nav.name}_portfolio_factsheet",
            orientation='landscape', local_path=lp.get_output_path(),
        )
        plt.show()
    return weights, portfolio


if __name__ == "__main__":
    main()
