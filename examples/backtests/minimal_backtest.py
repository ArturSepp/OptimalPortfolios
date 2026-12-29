"""Follow quarterly maximum-diversification targets into a long-only portfolio.

Run python -m examples.backtests.minimal_backtest --sample for the console walkthrough.
Without --sample this downloads ETFs and writes the QIS factsheet and three PNGs.
"""

from enum import Enum
import sys
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import qis
import seaborn as sns

from optimalportfolios import (
    Constraints, EwmaCovarEstimator, PortfolioObjective, compute_rolling_optimal_weights,
)
import optimalportfolios.local_path as lp
from examples.solvers.one_date import sample_data


FIGURES_PATH = str(Path(__file__).resolve().parent.parent / 'figures') + '/'


def universe(sample, live_period):
    """Give both backtests the same daily panel, with history before the first decision."""
    if sample:
        data = sample_data()
        return data.prices, None, data.group_data, qis.TimePeriod('01Jan2022', '30Sep2025')

    from examples.data.universe import fetch_minimal_universe_data

    return (*fetch_minimal_universe_data(), live_period)


def simulate(prices, weights, group_data, ticker):
    """Trade on the next price observation and charge 10 bp on traded value."""
    portfolio = qis.backtest_model_portfolio(
        prices=prices.loc[weights.index[0]:], weights=weights, ticker=ticker,
        funding_rate=None, weight_implementation_lag=1, rebalancing_costs=.001,
    )
    portfolio.set_group_data(group_data=group_data, group_order=list(group_data.unique()))
    last = weights.iloc[-1]
    print(f"{ticker} | {len(weights)} quarterly decisions | last target {last.name.date()}")
    print(pd.DataFrame({"class": group_data, "target %": last * 100}).round(2).to_string())
    print(f"Net exposure {last.sum():.2%}, gross exposure {last.abs().sum():.2%}")
    nav = portfolio.get_portfolio_nav()
    print("NAV after a one-observation lag and 10 bp on traded value")
    print(nav.iloc[[0, -1]].rename_axis("Date").round(4).to_string())
    return portfolio


def save_reports(portfolio_data, prices, benchmark_prices, time_period):
    """Write the full factsheet and selected pages only for the downloaded universe."""
    figs = qis.generate_strategy_factsheet(
        portfolio_data=portfolio_data, benchmark_prices=benchmark_prices,
        add_current_position_var_risk_sheet=True, time_period=time_period,
        **qis.fetch_default_report_kwargs(time_period=time_period),
    )
    qis.save_figs_to_pdf(
        figs=figs, file_name=f"{portfolio_data.nav.name}_portfolio_factsheet",
        orientation='landscape', local_path=lp.get_output_path(),
    )
    Path(FIGURES_PATH).mkdir(parents=True, exist_ok=True)
    qis.save_fig(fig=figs[0], file_name="example_portfolio_factsheet1", local_path=FIGURES_PATH)
    qis.save_fig(fig=figs[1], file_name="example_portfolio_factsheet2", local_path=FIGURES_PATH)
    fig = run_customised_reporting(portfolio_data, prices, benchmark_prices)
    qis.save_fig(fig=fig, file_name="example_customised_report", local_path=FIGURES_PATH)
    plt.show()


def run_customised_reporting(portfolio_data, prices, benchmark_prices) -> plt.Figure:
    """Plot NAV, weights and the return scatter of one portfolio on a custom figure."""
    with sns.axes_style("darkgrid"):
        fig, axs = plt.subplots(3, 1, figsize=(12, 12), tight_layout=True)
    perf_params = qis.PerfParams(freq='W-WED', freq_reg='ME')
    kwargs = dict(x_date_freq='YE', framealpha=0.8, perf_params=perf_params)
    portfolio_data.plot_nav(ax=axs[0], **kwargs)
    portfolio_data.plot_weights(ncol=len(prices.columns)//3,
                                legend_stats=qis.LegendStats.AVG_LAST,
                                title='Portfolio weights',
                                freq='QE',
                                ax=axs[1],
                                **kwargs)
    portfolio_data.plot_returns_scatter(benchmark_price=benchmark_prices.iloc[:, 0],
                                        ax=axs[2],
                                        **kwargs)
    return fig


class Locals(Enum):
    """Identify the example accepted by run_local."""
    MINIMAL_BACKTEST = 1


def _cli_options():
    """Parse the flag for running the backtest on offline prices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use offline prices, no reports.")
    return parser.parse_args()


def run_local(local: Locals, *, sample=False):
    """Estimate weekly risk, set quarterly targets and follow the daily portfolio."""
    if local is not Locals.MINIMAL_BACKTEST:
        raise ValueError(f'Unknown local case: {local}')
    if __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_options()
        sample = args.sample
    prices, benchmark, groups, period = universe(
        sample, qis.TimePeriod('31Dec2004', '15Mar2026'),
    )

    # Weekly returns set the span's units. Quarter ends set the decision dates.
    estimator = EwmaCovarEstimator(returns_freq='W-WED', span=52, rebalancing_freq='QE')
    covars = estimator.fit_rolling_covars(prices=prices, time_period=period)
    constraints = Constraints(
        is_long_only=True, min_weights=pd.Series(0., index=prices.columns),
        max_weights=pd.Series(.50, index=prices.columns),
    )
    weights = compute_rolling_optimal_weights(
        prices=prices, portfolio_objective=PortfolioObjective.MAX_DIVERSIFICATION,
        constraints=constraints, time_period=period, rebalancing_freq='QE', covar_dict=covars,
    )
    portfolio = simulate(prices, weights, groups, "MaxDiversification")
    if not sample:
        save_reports(portfolio, prices, benchmark, period)
    return weights, portfolio


if __name__ == '__main__':
    run_local(local=Locals.MINIMAL_BACKTEST)
