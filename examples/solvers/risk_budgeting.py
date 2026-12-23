"""How do equal risk budgets differ from equal capital weights?

Run: python -m examples.solvers.risk_budgeting --sample
The solver aims for equal risk contributions subject to group limits.
Inspect the allocation to lower-volatility assets. Requires the riskbudget extra.
Omit the flag to run the Yahoo-backed rolling report.
"""
import pandas as pd
import matplotlib.pyplot as plt
import qis as qis
from enum import Enum
import sys

from optimalportfolios import (Constraints, GroupLowerUpperConstraints, EwmaCovarEstimator,
                               wrapper_risk_budgeting,
                               rolling_risk_budgeting)

from optimalportfolios.utils import compute_portfolio_risk_contribution_outputs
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
                               min_weights=pd.Series(0.0, index=prices.columns),
                               max_weights=pd.Series(1.0, index=prices.columns),
                               weights_0=benchmark_weights,
                               group_lower_upper_constraints=group_lower_upper_constraints)

    if local == Locals.ONE_STEP_OPTIMISATION:
        # optimise using last available universe as inputs
        returns = qis.to_returns(prices, freq='W-WED', is_log_returns=True)
        pd_covar = pd.DataFrame(52.0 * qis.compute_masked_covar_corr(data=returns, is_covar=True),
                                index=prices.columns, columns=prices.columns)

        weights = wrapper_risk_budgeting(pd_covar=pd_covar,
                                         constraints=constraints,
                                         weights_0=benchmark_weights)
        one_date.show_allocation(weights, benchmark_weights, pd_covar, group_data)
        contributions = compute_portfolio_risk_contribution_outputs(
            weights=weights, clean_covar=pd_covar,
            risk_budget=pd.Series(1 / len(weights), index=weights.index),
        )
        print("Risk shares in %. Group limits can prevent an equal split.")
        shares = contributions[["Risk Budget", "asset_rc_ratio"]].rename(
            columns={"Risk Budget": "target", "asset_rc_ratio": "achieved"},
        )
        print(shares.mul(100).round(2).to_string())
        if not sample:
            qis.plot_bars(df=pd.DataFrame({"benchmark": benchmark_weights, "portfolio": weights}))
            plt.show()
        return weights

    elif local == Locals.ROLLING_OPTIMISATION:
        # optimise using last available universe as inputs
        time_period = qis.TimePeriod('31Dec2016', '15Mar2026')
        rebalancing_costs = 0.0003
        covar_estimator = EwmaCovarEstimator()
        covar_dict = covar_estimator.fit_rolling_covars(prices=prices, time_period=time_period)
        risk_budget = pd.Series(1.0/len(prices.columns), index=prices.columns)
        weights = rolling_risk_budgeting(prices=prices,
                                         constraints=constraints,
                                         covar_dict=covar_dict,
                                         risk_budget=risk_budget)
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
                             file_name="risk parity portfolio", orientation='landscape',
                             local_path=lp.get_output_path())


if __name__ == '__main__':
    run_local(local=Locals.ROLLING_OPTIMISATION)
