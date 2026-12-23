"""What risk budgets reproduce 55/35/10 average capital weights?

With --sample, use synthetic US equity, Treasury and gold prices. The default
downloads SPY, IEF and GLD and saves the detailed report. Both exercises fit the
budgets over the same dates they describe, so they are in-sample illustrations.
"""

import argparse
import pandas as pd
import qis as qis
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from enum import Enum
import sys
from optimalportfolios import estimate_rolling_ewma_covar, rolling_risk_budgeting, Constraints
from optimalportfolios.optimization.risk_allocation.risk_budgeting import (
    solve_for_risk_budgets_from_given_weights,
)


def plot_static_risk_budgets_vs_weights(prices: pd.DataFrame,
                                        risk_budgets_weights: pd.DataFrame,
                                        given_static_weights: pd.Series,
                                        covar_dict: Dict[pd.Timestamp, pd.DataFrame],
                                        time_period: qis.TimePeriod = None,
                                        figsize: Tuple[float, float] = (16, 10),
                                        add_titles: bool = True,
                                        var_format: str = '{:.1%}',
                                        strategy_ticker: str = 'Risk-budgeted portfolio',
                                        benchmark_ticker: str = 'Static portfolio'
                                        ) -> List[plt.Figure]:
    """Report the risk-budgeted portfolio against the static-weight portfolio."""
    # create static_weights on same
    static_weights = pd.DataFrame.from_dict({date: given_static_weights
                                             for date in risk_budgets_weights.index},
                                            orient='index')

    static_portfolio = qis.backtest_model_portfolio(prices=prices, weights=static_weights,
                                                    ticker=benchmark_ticker)

    risk_budget_portfolio = qis.backtest_model_portfolio(prices=prices,
                                                         weights=risk_budgets_weights,
                                                         ticker=strategy_ticker)

    multi_portfolio_data = qis.MultiPortfolioData(portfolio_datas=[risk_budget_portfolio,
                                                                   static_portfolio],
                                                  benchmark_prices=prices.iloc[:, 0],
                                                  covar_dict=covar_dict)

    report_kwargs = qis.fetch_default_report_kwargs(
        reporting_frequency=qis.ReportingFrequency.MONTHLY,
        add_rates_data=False)

    figs = qis.generate_strategy_benchmark_factsheet_plt(multi_portfolio_data=multi_portfolio_data,
                                                         time_period=time_period,
                                                          strategy_idx=0,
                                                          benchmark_idx=1,
                                                          add_benchmarks_to_navs=False,
                                                          add_exposures_comp=False,
                                                          add_strategy_factsheet=False,
                                                          **report_kwargs)

    # plot strategy and benchmark weights by ac
    kwargs = qis.update_kwargs(report_kwargs, dict(strategy_ticker=f"(B) {strategy_ticker}",
                                            benchmark_ticker=f"(A) {benchmark_ticker}"))
    fig, axs = plt.subplots(1, 2, figsize=figsize, tight_layout=True)
    if add_titles:
        qis.set_suptitle(fig, title="Time series of weights by asset classes")
    figs.append(fig)
    qis.plot_exposures_strategy_vs_benchmark_stack(strategy_exposures=risk_budgets_weights,
                                               benchmark_exposures=static_weights,
                                               axs=axs,
                                               var_format=var_format,
                                               **kwargs)

    # risk contributions
    rc_kwargs = dict(covar_dict=multi_portfolio_data.covar_dict, normalise=True)
    strategy_risk_contributions_ac = (
        risk_budget_portfolio.compute_risk_contributions_implied_by_covar(**rc_kwargs))
    benchmark_risk_contributions_ac = static_portfolio.compute_risk_contributions_implied_by_covar(
        **rc_kwargs)
    fig, axs = plt.subplots(1, 2, figsize=figsize, tight_layout=True)
    if add_titles:
        qis.set_suptitle(fig, title="Time Series of risk contributions by asset classes")
    figs.append(fig)
    qis.plot_exposures_strategy_vs_benchmark_stack(strategy_exposures=strategy_risk_contributions_ac,
                                                   benchmark_exposures=benchmark_risk_contributions_ac,
                                                   var_format=var_format,
                                                   axs=axs,
                                                   **kwargs)

    # portfolio vol
    strategy_ex_anti_vol = risk_budget_portfolio.compute_ex_anti_portfolio_vol_implied_by_covar(
        covar_dict=covar_dict)
    benchmark_ex_anti_vol = static_portfolio.compute_ex_anti_portfolio_vol_implied_by_covar(
        covar_dict=covar_dict)
    ex_anti_vols = pd.concat([strategy_ex_anti_vol, benchmark_ex_anti_vol], axis=1)
    fig, ax = plt.subplots(1, 1, figsize=figsize, tight_layout=True)
    figs.append(fig)
    qis.plot_time_series(df=ex_anti_vols, var_format='{:.2%}',
                         title='Ex-ante volatilities',
                         ax=ax, **report_kwargs)
    return figs


class Locals(Enum):
    """Local diagnostic scenarios ``run_local`` can run."""
    SOLVE_FOR_RISK_BUDGETS = 1
    ILLUSTRATE_WEIGHTS = 2


@qis.timer
def run_local(local: Locals, *, sample=False):
    """Fit one set of budgets and compare the average and last allocations."""
    if __name__ == '__main__' and len(sys.argv) > 1:
        sample = _use_sample()
    is_60_40 = False
    target = [0.60, 0.40] if is_60_40 else [0.55, 0.35, 0.10]
    if sample:
        from examples.solvers.one_date import sample_data

        assets = ["SEQ_US", "SBD_TSY", "SCM_GLD"][:len(target)]
        prices = sample_data().prices[assets]
        time_period = qis.TimePeriod('01Jan2022', '30Sep2025')
    else:
        import yfinance as yf

        assets = ["SPY", "IEF", "GLD"][:len(target)]
        prices = yf.download(tickers=assets, start="2003-12-31", end=None,
                             ignore_tz=True, auto_adjust=True)['Close']
        prices = prices[assets].dropna()
        time_period = qis.TimePeriod('31Dec2004', '27Jun2025')

    given_static_weights = pd.Series(target, index=assets)
    covar_dict = estimate_rolling_ewma_covar(
        prices=prices, time_period=time_period, rebalancing_freq='QE',
        returns_freq='W-WED', span=52,
    )
    risk_budgets = solve_for_risk_budgets_from_given_weights(
        prices=prices, given_weights=given_static_weights, covar_dict=covar_dict,
    )
    print("In-sample fit across quarterly decisions. Compare capital with risk in %.")
    comparison = pd.DataFrame({"target capital": given_static_weights, "risk budget": risk_budgets})
    if local == Locals.SOLVE_FOR_RISK_BUDGETS:
        print(comparison.mul(100).round(2).to_string())
        return risk_budgets

    weights = rolling_risk_budgeting(
        prices=prices, covar_dict=covar_dict, risk_budget=risk_budgets,
        constraints=Constraints(is_long_only=True),
    )
    comparison["average capital"] = weights.mean()
    comparison["last capital"] = weights.iloc[-1]
    print(comparison.mul(100).round(2).to_string())
    print("The fit targets the average. Individual quarters can have different weights.")
    if not sample:
        from optimalportfolios import local_path as lp

        figs = plot_static_risk_budgets_vs_weights(
            prices=prices, risk_budgets_weights=weights, given_static_weights=given_static_weights,
            covar_dict=covar_dict, time_period=time_period,
        )
        qis.save_figs_to_pdf(figs, file_name='risk_budget_portfolio',
                             local_path=lp.get_output_path())
    return comparison


def _use_sample():
    """Print the inverse fit offline or produce the downloaded ETF report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Use offline prices, no reports.")
    return parser.parse_args().sample


if __name__ == '__main__':
    run_local(local=Locals.ILLUSTRATE_WEIGHTS)
