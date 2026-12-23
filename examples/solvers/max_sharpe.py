"""How does rewarding estimated returns change the portfolio?

Run: python -m examples.solvers.max_sharpe --sample
The one-date case uses annualised sample means of weekly log returns.
Compare with minimum variance. No cash rate is deducted from the supplied means.
Omit the flag to run the Yahoo-backed rolling report.
"""
import pandas as pd
import matplotlib.pyplot as plt
import qis as qis
from enum import Enum
import sys

from optimalportfolios import (Constraints, GroupLowerUpperConstraints,
                               rolling_maximize_portfolio_sharpe,
                               wrapper_maximize_portfolio_sharpe,
                               EwmaCovarEstimator,
                               estimate_rolling_ewma_means)

from examples.solvers import one_date


class Locals(Enum):
    """Local diagnostic scenarios ``run_local`` can run."""
    ONE_STEP_OPTIMISATION = 1
    ROLLING_OPTIMISATION = 2


def run_local(local: Locals, *, sample=False):
    """Use fixed synthetic inputs for the sample or download the live example data."""
    if __name__ == '__main__' and len(sys.argv) > 1:
        local, sample = one_date.solver_options(Locals, __doc__)
    import optimalportfolios.local_path as lp

    if sample:
        if local != Locals.ONE_STEP_OPTIMISATION:
            raise ValueError("The sample demonstrates one decision date")
        print("Synthetic one-date example.", (__doc__ or "Allocation").splitlines()[0])
        prices, ac_loadings, benchmark_weights, group_data = one_date.sample_portfolio()
    else:
        from examples.data.universe import fetch_benchmark_universe_data

        prices, benchmark_prices, ac_loadings, benchmark_weights, group_data, _ = (
            fetch_benchmark_universe_data()
        )

    # The class bounds apply to the sum of all holdings in each class.
    group_min_allocation = pd.Series(0.05, index=ac_loadings.columns)
    group_max_allocation = pd.Series(0.25, index=ac_loadings.columns)
    group_lower_upper_constraints = GroupLowerUpperConstraints(
        group_loadings=ac_loadings,
        group_min_allocation=group_min_allocation,
        group_max_allocation=group_max_allocation,
    )
    constraints = Constraints(is_long_only=True,
                               group_lower_upper_constraints=group_lower_upper_constraints,
                               min_weights=pd.Series(0.0, index=prices.columns),
                               max_weights=pd.Series(1.0, index=prices.columns),
                               weights_0=benchmark_weights)

    if local == Locals.ONE_STEP_OPTIMISATION:
        # optimise using last available universe as inputs
        returns = qis.to_returns(prices, freq='W-WED', is_log_returns=True)
        pd_covar = pd.DataFrame(52.0 * qis.compute_masked_covar_corr(data=returns, is_covar=True),
                                index=prices.columns, columns=prices.columns)

        means = 52.0 * returns.mean(axis=0)
        weights, outcome = wrapper_maximize_portfolio_sharpe(
            pd_covar=pd_covar, means=means, constraints=constraints, weights_0=benchmark_weights,
        )
        one_date.check_outcome(outcome)
        one_date.show_allocation(weights, benchmark_weights, pd_covar, group_data)
        print(f"Annualised mean of weekly log returns, zero cash rate: "
              f"{benchmark_weights.dot(means):.2%} at start, {weights.dot(means):.2%} at target.")
        if not sample:
            qis.plot_bars(df=pd.DataFrame({"benchmark": benchmark_weights, "portfolio": weights}))
            plt.show()
        return weights

    elif local == Locals.ROLLING_OPTIMISATION:
        # optimise using last available universe as inputs
        time_period = qis.TimePeriod('31Dec2016', '15Mar2026')
        rebalancing_costs = 0.0003

        covar_estimator = EwmaCovarEstimator(returns_freq='ME', span=60, rebalancing_freq='YE')
        covar_dict = covar_estimator.fit_rolling_covars(prices=prices, time_period=time_period)
        expected_returns = estimate_rolling_ewma_means(prices=prices,
                                                rebalancing_dates=list(covar_dict.keys()),
                                                returns_freq=covar_estimator.returns_freq,
                                                span=covar_estimator.span, annualize=True)
        weights = rolling_maximize_portfolio_sharpe(prices=prices,
                                                    expected_returns=expected_returns,
                                                    constraints=constraints,
                                                    covar_dict=covar_dict)

        print(f"{len(weights)} decisions. Last allocation on {weights.index[-1].date()} (%)")
        print(weights.iloc[-1].mul(100).round(2).to_string())

        portfolio_dict = {
            'Optimal Portfolio': weights,
            'EqualWeight Portfolio': qis.df_to_equal_weight_allocation(prices, index=weights.index),
        }
        portfolio_datas = []
        for ticker, weights in portfolio_dict.items():
            portfolio_data = qis.backtest_model_portfolio(prices=prices,
                                                          weights=weights,
                                                          rebalancing_costs=rebalancing_costs,
                                                          weight_implementation_lag=1,
                                                          ticker=ticker)
            portfolio_data.set_group_data(group_data=group_data)
            portfolio_datas.append(portfolio_data)
        multi_portfolio_data = qis.MultiPortfolioData(
            portfolio_datas, benchmark_prices=benchmark_prices
        )
        kwargs = qis.fetch_default_report_kwargs(time_period=time_period, add_rates_data=True)
        figs = qis.generate_strategy_benchmark_factsheet_plt(
            multi_portfolio_data=multi_portfolio_data,
            time_period=time_period,
            add_strategy_factsheet=True,
            add_grouped_exposures=False,
            add_grouped_cum_pnl=False,
            **kwargs,
        )
        qis.save_figs_to_pdf(figs=figs,
                             file_name="max sharpe portfolio", orientation='landscape',
                             local_path=lp.get_output_path())


if __name__ == '__main__':
    run_local(local=Locals.ROLLING_OPTIMISATION)
