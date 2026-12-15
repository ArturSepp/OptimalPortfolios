"""Compare six objectives on the same ETF universe with quarterly decisions.

Examine allocations and turnover alongside net performance. Objectives that
estimate returns or fit a distribution need more inputs than minimum variance.
"""
# imports
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from typing import List
from enum import Enum
import qis as qis

# package
from optimalportfolios import (
    Constraints,
    backtest_rolling_optimal_portfolio,
    PortfolioObjective,
    EwmaCovarEstimator,
)
from examples.data.universe import fetch_benchmark_universe_data


# Resolve the figures directory relative to this file, not the current working
# directory, so the script can be launched from anywhere.
FIGURES_PATH = str(Path(__file__).resolve().parent.parent / 'figures') + '/'
Path(FIGURES_PATH).mkdir(parents=True, exist_ok=True)


def run_multi_optimisers_backtest(prices: pd.DataFrame,
                                  benchmark_prices: pd.DataFrame,
                                  group_data: pd.Series,
                                  time_period: qis.TimePeriod,  # for weights
                                  perf_time_period: qis.TimePeriod  # for report
                                  ) -> List[plt.Figure]:
    """Build six long-only portfolios with a common 50% limit per asset."""
    portfolio_objectives = {'EqualRisk': PortfolioObjective.EQUAL_RISK_CONTRIBUTION,
                            'MinVariance': PortfolioObjective.MIN_VARIANCE,
                            'QuadraticUtility': PortfolioObjective.QUADRATIC_UTILITY,
                            'MaxDiversification': PortfolioObjective.MAX_DIVERSIFICATION,
                            'MaxSharpe': PortfolioObjective.MAXIMUM_SHARPE_RATIO,
                            'MaxCarraMixture': PortfolioObjective.MAX_CARA_MIXTURE}
    risk_budget = pd.Series(1./len(prices.columns), index=prices.columns)
    # set global constraints for portfolios
    constraints = Constraints(is_long_only=True,
                               min_weights=pd.Series(0.0, index=prices.columns),
                               max_weights=pd.Series(0.5, index=prices.columns))

    ewma_estimator = EwmaCovarEstimator(returns_freq='W-WED', span=52, rebalancing_freq='QE')
    covar_dict = ewma_estimator.fit_rolling_covars(prices=prices, time_period=time_period)
    # Use the same risk estimates for each covariance-based objective.
    portfolio_datas = []
    for ticker, portfolio_objective in portfolio_objectives.items():
        print(ticker)
        portfolio_data = backtest_rolling_optimal_portfolio(
            prices=prices, portfolio_objective=portfolio_objective, constraints=constraints,
            perf_time_period=perf_time_period, covar_dict=covar_dict, risk_budget=risk_budget,
            returns_freq='W-WED', rebalancing_freq='QE', span=52,
            roll_window=5*52,  # weekly observations for the three-component mixture
            carra=0.5, n_mixures=3,
            rebalancing_costs=0.0010,  # 10 bp on traded value
            weight_implementation_lag=1,  # one price observation
            ticker=ticker,
        )
        portfolio_data.set_group_data(group_data=group_data)
        portfolio_datas.append(portfolio_data)

    # run cross portfolio report
    multi_portfolio_data = qis.MultiPortfolioData(
        portfolio_datas=portfolio_datas, benchmark_prices=benchmark_prices
    )
    figs = qis.generate_multi_portfolio_factsheet(
        multi_portfolio_data=multi_portfolio_data,
        time_period=time_period,
        add_strategy_factsheets=False,
        **qis.fetch_default_report_kwargs(time_period=time_period),
    )
    return figs


class Locals(Enum):
    """Local diagnostic scenarios ``run_local`` can run."""
    MULTI_OPTIMISERS_BACKTEST = 1


def run_local(local: Locals):
    """Run local tests for product_development and debugging purposes.

    These are integration tests that download real universe and generate reports.
    Use for quick verification during product_development.
    """

    import optimalportfolios.local_path as local_path

    if local == Locals.MULTI_OPTIMISERS_BACKTEST:
        (
            prices,
            benchmark_prices,
            ac_loadings,
            benchmark_weights,
            group_data,
            ac_benchmark_prices,
        ) = fetch_benchmark_universe_data()
        time_period = qis.TimePeriod(start='31Dec1999', end=prices.index[-1])
        perf_time_period = qis.TimePeriod(start='31Dec2007', end=prices.index[-1])
        figs = run_multi_optimisers_backtest(prices=prices,
                                             benchmark_prices=benchmark_prices,
                                             group_data=group_data,
                                             time_period=time_period,
                                             perf_time_period=perf_time_period)

        # save png and pdf
        qis.save_fig(fig=figs[0], file_name="multi_optimisers_backtest", local_path=FIGURES_PATH)
        qis.save_figs_to_pdf(figs=figs,
                             file_name="multi_optimisers_backtest",
                             orientation='landscape',
                             local_path=local_path.get_output_path())
    plt.show()


if __name__ == '__main__':

    run_local(local=Locals.MULTI_OPTIMISERS_BACKTEST)
