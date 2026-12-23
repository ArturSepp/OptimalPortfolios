"""What happens when we maximise the diversification ratio?

Run: python -m examples.solvers.max_diversification --sample
The ratio divides weighted standalone volatilities by portfolio volatility.
Compare asset and group weights with the minimum-variance example.
Omit the flag to run the Yahoo-backed rolling report.
"""
import pandas as pd
import matplotlib.pyplot as plt
import qis as qis
from enum import Enum
import sys

from optimalportfolios import (Constraints, GroupLowerUpperConstraints, EwmaCovarEstimator,
                               rolling_maximise_diversification,
                               wrapper_maximise_diversification)

from optimalportfolios.utils import calculate_diversification_ratio
from examples.solvers import one_date


class Locals(Enum):
    """Local diagnostic scenarios ``run_local`` can run."""
    ONE_STEP_OPTIMISATION = 1
    ROLLING_OPTIMISATION = 3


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
    group_min_allocation = pd.Series(0.1, index=ac_loadings.columns)
    group_max_allocation = pd.Series(0.3, index=ac_loadings.columns)
    group_lower_upper_constraints = GroupLowerUpperConstraints(
        group_loadings=ac_loadings,
        group_min_allocation=group_min_allocation,
        group_max_allocation=group_max_allocation,
    )
    constraints = Constraints(is_long_only=True,
                               min_weights=0.0 * benchmark_weights,
                               max_weights=3.0 * benchmark_weights,
                               weights_0=benchmark_weights,
                               group_lower_upper_constraints=group_lower_upper_constraints)

    if local == Locals.ONE_STEP_OPTIMISATION:
        # optimise using last available universe as inputs
        returns = qis.to_returns(prices, freq='W-WED', is_log_returns=True)
        pd_covar = pd.DataFrame(52.0 * qis.compute_masked_covar_corr(data=returns, is_covar=True),
                                index=prices.columns, columns=prices.columns)

        weights = wrapper_maximise_diversification(pd_covar=pd_covar,
                                                   constraints=constraints,
                                                   weights_0=benchmark_weights)
        one_date.show_allocation(weights, benchmark_weights, pd_covar, group_data)
        print("Diversification ratio (weighted standalone volatility / portfolio volatility)")
        for label, portfolio in (("Start", benchmark_weights), ("Target", weights)):
            ratio = calculate_diversification_ratio(
                w=portfolio.loc[pd_covar.columns].to_numpy(), covar=pd_covar.to_numpy(),
            )
            print(f"{label} {ratio:.3f}")
        if not sample:
            qis.plot_bars(df=pd.DataFrame({"benchmark": benchmark_weights, "portfolio": weights}),
                          stacked=False)
            plt.show()
        return weights

    elif local == Locals.ROLLING_OPTIMISATION:
        # optimise using last available universe as inputs
        time_period = qis.TimePeriod('31Jan2007', '17Apr2025')
        rebalancing_costs = 0.0003
        covar_estimator = EwmaCovarEstimator()
        covar_dict = covar_estimator.fit_rolling_covars(prices=prices, time_period=time_period)
        weights = rolling_maximise_diversification(prices=prices,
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
                             file_name="max diversification portfolio", orientation='landscape',
                             local_path=lp.get_output_path())


if __name__ == '__main__':
    run_local(local=Locals.ROLLING_OPTIMISATION)
