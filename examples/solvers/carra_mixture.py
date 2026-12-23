"""How does a mixture of return regimes affect the allocation?

Run: python -m examples.solvers.carra_mixture --sample
Use monthly log returns and three fitted Gaussian components for the one-date case.
Compare the weights with the single-covariance examples. The rolling fit uses 120 months.
Omit the flag to run the Yahoo-backed rolling report.
"""
import pandas as pd
import matplotlib.pyplot as plt
import qis as qis
from enum import Enum
import sys

from optimalportfolios import (Constraints, GroupLowerUpperConstraints,
                               rolling_maximize_cara_mixture,
                               wrapper_maximize_cara_mixture,
                               fit_gaussian_mixture)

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
                               max_weights=pd.Series(0.5, index=prices.columns),
                               weights_0=benchmark_weights)

    if local == Locals.ONE_STEP_OPTIMISATION:
        # optimise using last available universe as inputs
        returns = qis.to_returns(prices, freq='ME', is_log_returns=True).dropna()
        params = fit_gaussian_mixture(x=returns.to_numpy(), n_components=3, an_factor=12)

        weights = wrapper_maximize_cara_mixture(means=params.means,
                                                covars=params.covars,
                                                probs=params.probs,
                                                constraints=constraints,
                                                tickers=returns.columns.to_list(),
                                                carra=0.5)
        pd_covar = pd.DataFrame(12.0 * qis.compute_masked_covar_corr(data=returns, is_covar=True),
                                index=prices.columns, columns=prices.columns)
        print("Fitted component probabilities:", [f"{p:.1%}" for p in params.probs])
        print("Reported risk uses the sample covariance of monthly log returns.")
        one_date.show_allocation(weights, benchmark_weights, pd_covar, group_data)
        if not sample:
            qis.plot_bars(df=pd.DataFrame({"benchmark": benchmark_weights, "portfolio": weights}))
            plt.show()
        return weights

    elif local == Locals.ROLLING_OPTIMISATION:
        # optimise using last available universe as inputs
        time_period = qis.TimePeriod('31Jan2007', '17Apr2025')
        rebalancing_costs = 0.0003

        weights = rolling_maximize_cara_mixture(prices=prices,
                                                constraints=constraints,
                                                roll_window=12*10,
                                                returns_freq='ME',
                                                time_period=time_period)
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
                             file_name="carra utility portfolio", orientation='landscape',
                             local_path=lp.get_output_path())


if __name__ == '__main__':
    run_local(local=Locals.ROLLING_OPTIMISATION)
