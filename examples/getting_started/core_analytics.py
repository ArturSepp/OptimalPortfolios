"""Explore one allocation and a rolling backtest using six offline price series.

Run from the repository root with python -m examples.getting_started.core_analytics.
Start with the three fixed-income assets. Can a 35% limit per asset keep their
combined weight below 60%? Then see how a different objective changes the answer.
"""

from enum import Enum
from dataclasses import replace

import numpy as np
import pandas as pd
import qis

import optimalportfolios as op
from optimalportfolios.tests.data.multiasset import load_multiasset_data
from examples.getting_started.production_quickstart import (
    ASSETS, FIRST_REBALANCE, LAST_REBALANCE, PRICE_END, PRICE_START,
)


def estimate_inputs(prices):
    """Estimate quarterly risk, then score momentum at the last decision only."""
    history = prices.loc[:LAST_REBALANCE]
    estimator = op.EwmaCovarEstimator(returns_freq="ME", span=24)
    covars = estimator.fit_rolling_covars(
        prices=history, rebalancing_freq="QE",
        time_period=qis.TimePeriod(FIRST_REBALANCE, history.index[-1]),
    )
    # The latest month enters risk. Momentum deliberately skips that month.
    scores, momentum = op.compute_classic_momentum_alpha(
        prices=history.loc[:max(covars)], returns_freq="ME", lookback_periods=12, skip_periods=1,
    )
    return covars, scores.iloc[-1], momentum.iloc[-1]


def allocation_limits(groups):
    """Hold the individual limits fixed and add just one asset-class limit."""
    limits = op.Constraints(is_long_only=True, max_weights=pd.Series(.35, index=groups.index))
    bonds = qis.set_group_loadings(group_data=groups)[["Fixed Income"]]
    band = op.GroupLowerUpperConstraints(
        group_loadings=bonds,
        group_min_allocation=pd.Series({"Fixed Income": 0.}),
        group_max_allocation=pd.Series({"Fixed Income": .60}),
    )
    return limits, replace(limits, group_lower_upper_constraints=band)


def compare_allocations(covariance, scores, date, limits, capped):
    """Compare absolute risk and benchmark-relative risk on one decision date."""
    benchmark = pd.Series(1 / len(scores), index=scores.index)
    config = op.OptimiserConfig(solver="CLARABEL")
    weights = {"Equal": benchmark}

    # First isolate the effect of the group limit on minimum variance.
    for name, rules in (("Min risk", limits), ("Capped", capped)):
        allocation, outcome = op.wrapper_quadratic_optimisation(
            pd_covar=covariance, constraints=rules, optimiser_config=config,
            portfolio_objective=op.PortfolioObjective.MIN_VARIANCE,
        )
        if not outcome.accepted or not outcome.compliant:
            raise RuntimeError(f"{name} failed: {outcome.reason}")
        weights[name] = allocation

    # Now favour stronger momentum within 2% annual tracking error to equal weights.
    # The scores rank assets. They are not forecasts of annual percentage returns.
    allocation, outcome = op.wrapper_maximise_alpha_over_tre(
        pd_covar=covariance, alphas=scores, benchmark_weights=benchmark,
        constraints=replace(capped, tracking_err_vol_constraint=.02), optimiser_config=config,
    )
    if not outcome.accepted or not outcome.compliant:
        raise RuntimeError(f"Momentum failed: {outcome.reason}")
    weights["Momentum"] = allocation

    portfolios = pd.DataFrame(weights)
    result = op.PortfolioOptimisationResult(
        weights=portfolios, benchmark_weights=benchmark, covariance=covariance,
        optimisation_date=date, risk_model_date=date,
    )
    risk = pd.DataFrame({
        "volatility": [result.compute_portfolio_vol(w) for w in weights.values()],
        "tracking error": [result.compute_tracking_error(name) for name in weights],
    }, index=portfolios.columns)
    return portfolios, risk


def cost_comparison(prices, covars, capped):
    """Run identical quarterly minimum-variance targets with and without trading costs."""
    targets = op.compute_rolling_optimal_weights(
        prices=prices, constraints=capped, covar_dict=covars,
        portfolio_objective=op.PortfolioObjective.MIN_VARIANCE,
        optimiser_config=op.OptimiserConfig(solver="CLARABEL"),
    )
    # QIS holds units between trades. One observation here means one month.
    nav = {}
    for label, cost in (("No cost", 0.), ("10 bp", .001)):
        portfolio = qis.backtest_model_portfolio(
            prices=prices.loc[targets.index[0]:], weights=targets,
            weight_implementation_lag=1, rebalancing_costs=cost, ticker=label,
        )
        nav[label] = portfolio.get_portfolio_nav()
    return targets, pd.DataFrame(nav)


class Locals(Enum):
    """Identify the example accepted by run_local."""
    CORE_ANALYTICS = 1


def run_local(local: Locals):
    """Show inputs, the weight and risk comparisons, and the cost of implementation."""
    if local is not Locals.CORE_ANALYTICS:
        raise ValueError(f'Unknown local case: {local}')
    data = load_multiasset_data()
    prices = data.prices.loc[PRICE_START:PRICE_END, ASSETS]
    groups = data.group_data.loc[prices.columns]
    covars, scores, momentum = estimate_inputs(prices)
    date = max(covars)
    covariance = covars[date]
    print(f"1. What do we know on {date.date()}? Monthly prices from {prices.index[0].date()}.")
    print(pd.DataFrame({
        "class": groups, "annual vol %": 100 * np.sqrt(np.diag(covariance)),
        "12m log return %": 100 * momentum, "score": scores,
    }).round(2).to_string())

    limits, capped = allocation_limits(groups)
    weights, risk = compare_allocations(covariance, scores, date, limits, capped)
    by_group = weights.groupby(groups).sum()
    print("\n2. Can a 35% limit per asset keep bonds below 60%? Weights in %.")
    print(weights.mul(100).round(2).to_string())
    print("\nAdd the three bond positions to see the effect of the group limit.")
    print(by_group.mul(100).round(2).to_string())
    print("\n3. Annual risk in %. Tracking error measures distance from equal weights.")
    print(risk.mul(100).round(2).to_string())
    print("Momentum maximises the score within a 2% tracking-error budget.")

    targets, nav = cost_comparison(prices, covars, capped)
    print(f"\n4. Same {len(targets)} quarterly Capped targets, two trading costs.")
    print("NAV from first decision to last observation. Trades occur one month later.")
    print(nav.iloc[[0, -1]].rename_axis("Date").round(4).to_string())
    print(f"Final cost impact in NAV units: {nav.iloc[-1, 0] - nav.iloc[-1, 1]:.4f}")
    np.testing.assert_allclose(targets.iloc[-1], weights["Capped"], atol=1e-6, rtol=0)
    assert nav.iloc[-1, 1] < nav.iloc[-1, 0]


if __name__ == '__main__':
    run_local(local=Locals.CORE_ANALYTICS)
