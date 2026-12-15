"""How much capital goes to each asset class under three objectives?

Run python -m examples.backtests.multiasset_saa with the riskbudget extra.
The default holds the 25% individual limit and year-end covariances fixed.
Only GROUP_CONSTRAINED_ERC imposes asset-class bands. ERC means equal risk
contribution, which need not allocate equal amounts of capital.
"""
# packages
import pandas as pd
import matplotlib.pyplot as plt
import qis as qis
from enum import Enum

# optimalportfolios
from optimalportfolios import (Constraints, GroupLowerUpperConstraints, EwmaCovarEstimator,
                               PortfolioObjective,
                               compute_rolling_optimal_weights,
                               backtest_rolling_optimal_portfolio)
from optimalportfolios.tests.data.multiasset import load_multiasset_data

# annual SAA cadence: EWMA span of 36 monthly returns, rebalanced year-end
RETURNS_FREQ = 'ME'
EWMA_SPAN = 36
REBALANCING_FREQ = 'YE'
BACKTEST_START = '31Dec2005'


def _saa_covar_dict(prices: pd.DataFrame):
    """Rolling EWMA covariances for the SAA examples, on the module's settings."""
    estimator = EwmaCovarEstimator(returns_freq=RETURNS_FREQ, span=EWMA_SPAN,
                                   rebalancing_freq=REBALANCING_FREQ)
    time_period = qis.TimePeriod(start=BACKTEST_START, end=prices.index[-1])
    return estimator.fit_rolling_covars(prices=prices, time_period=time_period)


def _group_constraints(group_data: pd.Series) -> GroupLowerUpperConstraints:
    """asset-class band: equities <= 60%, fixed income >= 20%, alternatives <= 40%."""
    group_loadings = qis.set_group_loadings(group_data=group_data)
    group_min = pd.Series(0.0, index=group_loadings.columns)
    group_max = pd.Series(1.0, index=group_loadings.columns)
    group_min['Fixed Income'] = 0.20
    group_max['Equity'] = 0.60
    group_max['Alternatives'] = 0.40
    return GroupLowerUpperConstraints(group_loadings=group_loadings,
                                      group_min_allocation=group_min,
                                      group_max_allocation=group_max)


class Locals(Enum):
    """Local diagnostic scenarios ``run_local`` can run."""
    ERC_VS_MIN_VARIANCE = 1
    GROUP_CONSTRAINED_ERC = 2
    OBJECTIVE_SWEEP = 3


def run_local(local: Locals):
    """Compare annual targets or simulate two strategies on the offline fixture."""
    data = load_multiasset_data()
    prices = data.prices
    tickers = prices.columns.to_list()
    covar_dict = _saa_covar_dict(prices)

    if local == Locals.ERC_VS_MIN_VARIANCE:
        constraints = Constraints(is_long_only=True,
                                  max_weights=pd.Series(0.25, index=tickers))
        navs = {}
        for label, objective in [('ERC', PortfolioObjective.EQUAL_RISK_CONTRIBUTION),
                                 ('MinVar', PortfolioObjective.MIN_VARIANCE)]:
            portfolio = backtest_rolling_optimal_portfolio(
                prices=prices, constraints=constraints, covar_dict=covar_dict,
                portfolio_objective=objective, ticker=label)
            navs[label] = portfolio.get_portfolio_nav()
        navs = pd.DataFrame(navs)
        print(navs.tail())
        qis.plot_prices(prices=navs)
        plt.show()

    elif local == Locals.GROUP_CONSTRAINED_ERC:
        constraints = Constraints(is_long_only=True,
                                  group_lower_upper_constraints=_group_constraints(data.group_data))
        weights = compute_rolling_optimal_weights(
            prices=prices, constraints=constraints, covar_dict=covar_dict,
            portfolio_objective=PortfolioObjective.EQUAL_RISK_CONTRIBUTION,
            risk_budget=pd.Series(1.0 / len(tickers), index=tickers))
        group_weights = weights.T.groupby(data.group_data).sum().T
        print("asset-class weights by rebalance:")
        print(group_weights.round(3))

    elif local == Locals.OBJECTIVE_SWEEP:
        constraints = Constraints(is_long_only=True,
                                  max_weights=pd.Series(0.25, index=tickers))
        last_date = list(covar_dict.keys())[-1]
        final = {}
        for objective in [PortfolioObjective.MIN_VARIANCE,
                          PortfolioObjective.MAX_DIVERSIFICATION,
                          PortfolioObjective.EQUAL_RISK_CONTRIBUTION]:
            weights = compute_rolling_optimal_weights(
                prices=prices, constraints=constraints, covar_dict=covar_dict,
                portfolio_objective=objective,
                risk_budget=(pd.Series(1.0 / len(tickers), index=tickers)
                             if objective == PortfolioObjective.EQUAL_RISK_CONTRIBUTION else None))
            final[objective.name] = weights.loc[last_date]
        positions = pd.DataFrame(final)
        print(f"Final capital weights (%) on {last_date.date()}, 25% maximum per asset")
        print(positions.mul(100).round(2).to_string())
        print("\nAsset classes (%) under the same individual limits")
        print(positions.groupby(data.group_data).sum().mul(100).round(2).to_string())
        print("Which objective gives fixed income the largest share of capital?")


if __name__ == '__main__':
    run_local(local=Locals.OBJECTIVE_SWEEP)
