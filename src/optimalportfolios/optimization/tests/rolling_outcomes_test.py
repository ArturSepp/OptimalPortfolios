"""Audit rolling outcomes against returned weights, forced failures and observed prices."""
import importlib
import inspect
from types import SimpleNamespace

import cvxpy as cvx
import numpy as np
import pandas as pd
import pytest
import qis

import optimalportfolios as op
from optimalportfolios.optimization.tests import rolling_dispatcher_test as fixture
from optimalportfolios.tests.data.multiasset import load_multiasset_data


@pytest.fixture
def panel():
    """Use three quarterly decisions on a short slice of the shipped monthly panel."""
    prices = load_multiasset_data().prices.iloc[-36:, [0, 3, 5, 8]]
    returns = np.log(prices).diff()
    dates = prices.index[[-10, -7, -4]]
    covars = {date: 12 * returns.loc[:date].cov() for date in dates}
    return prices, covars


def _arguments(name, prices, covars):
    """Supply feasible forecasts and mandates for each direct route."""
    dates = list(covars)
    means = pd.DataFrame([[.03, .04, .06, .08]] * len(dates),
                         columns=prices.columns, index=dates)
    benchmark = pd.Series(.25, index=prices.columns)
    args = dict(prices=prices, constraints=op.Constraints(), covar_dict=covars)
    if name == 'rolling_maximize_cara_mixture':
        args.pop('covar_dict')
        args.update(time_period=None, returns_freq='ME', roll_window=24, n_components=2)
    elif name == 'rolling_maximize_portfolio_sharpe':
        args.update(expected_returns=means)
    elif name == 'rolling_risk_budgeting':
        args.update(risk_budget=benchmark)
    elif name == 'rolling_minimise_tracking_error':
        args.update(benchmark_weights=benchmark)
    elif name == 'rolling_max_return_target_vol':
        args.update(expected_returns=means, target_vols=pd.Series(.25, index=dates),
                    benchmark_weights=None)
    elif name == 'rolling_min_variance_target_return':
        args.update(expected_returns=means, target_returns=pd.Series(.05, index=dates),
                    benchmark_weights=None)
    elif name == 'rolling_maximise_alpha_over_tre':
        args.update(alphas=means, benchmark_weights=benchmark,
                    constraints=op.Constraints(tracking_err_vol_constraint=.025))
    elif name == 'rolling_maximise_alpha_with_target_return':
        args.update(alphas=-means, yields=means, target_returns=pd.Series(.05, index=dates))
    return args


def _check_rows(outcomes, weights):
    """Each full-universe snapshot must equal its returned target, including zeros."""
    assert list(outcomes) == list(weights.index) and outcomes
    for date, result in outcomes.items():
        assert isinstance(result, op.OptimizationOutcome)
        np.testing.assert_array_equal(result.weights, weights.loc[date].to_numpy())
        assert result.solver and result.accepted == (result.fallback_source is None)


@pytest.mark.parametrize('name', [name for name in dir(op) if name.startswith('rolling_')])
def test_direct_collector_does_not_change_targets(panel, name):
    """Run each public loop twice, including the legacy attribute on the yield route."""
    route = getattr(op, name)
    assert list(inspect.signature(route).parameters)[-1] == 'outcomes'
    outcomes = {}
    actual = route(**_arguments(name, *panel), outcomes=outcomes)
    expected = route(**_arguments(name, *panel))
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert actual.attrs == expected.attrs
    _check_rows(outcomes, actual)
    if name == 'rolling_maximise_alpha_with_target_return':
        assert [x['accepted'] for x in actual.attrs['optimization_outcomes']] == [
            result.accepted for result in outcomes.values()]


@pytest.mark.parametrize('objective', list(op.PortfolioObjective))
def test_dispatch_and_backtest_forward_collector(panel, objective):
    """Both entry points report every solve without changing the returned object."""
    prices, covars = panel
    args = dict(prices=prices, constraints=op.Constraints(), covar_dict=covars,
                portfolio_objective=objective, returns_freq='ME', roll_window=24, n_mixures=2)
    direct, via_backtest = {}, {}
    weights = op.compute_rolling_optimal_weights(**args, outcomes=direct)
    _check_rows(direct, weights)
    backtest = op.backtest_rolling_optimal_portfolio(**args, outcomes=via_backtest)
    assert isinstance(backtest, qis.PortfolioData)
    _check_rows(via_backtest, weights)


@pytest.mark.parametrize('family', ['quadratic', 'risk_budgeting', 'max_diversification',
                                    'carra_mixture'])
def test_failure_at_second_solve_returns_drifted_fallback(panel, monkeypatch, family):
    """Force exactly one failure and calculate the prior holdings at that date by hand."""
    prices, covars = panel
    routes = {
        'quadratic': op.rolling_quadratic_optimisation,
        'risk_budgeting': op.rolling_risk_budgeting,
        'max_diversification': op.rolling_maximise_diversification,
        'carra_mixture': op.rolling_maximize_cara_mixture,
    }
    route = routes[family]
    module = importlib.import_module(route.__module__)
    owner, attr = module, 'minimize'
    if family == 'quadratic':
        owner, attr = cvx.Problem, 'solve'
    elif family == 'risk_budgeting':
        attr = 'solve_constrained_risk_budgeting'
    solve = getattr(owner, attr)
    calls = 0

    def fail_second(*args, **kwargs):
        """Use the backend's usual failure channel on date two."""
        nonlocal calls
        calls += 1
        if calls != 2:
            return solve(*args, **kwargs)
        if family == 'quadratic':
            raise cvx.error.SolverError('forced rejection')
        if family == 'risk_budgeting':
            raise ValueError('forced rejection')
        return SimpleNamespace(success=False, status=9, message='iteration limit', x=args[1])

    monkeypatch.setattr(owner, attr, fail_second)
    outcomes = {}
    weights = route(**_arguments(route.__name__, prices, covars), outcomes=outcomes)
    _check_rows(outcomes, weights)
    first, second = weights.index[:2]
    result = outcomes[second]
    assert outcomes[first].accepted and not result.accepted and result.reason
    assert result.fallback_source == 'weights_0'
    drift = weights.loc[first] * prices.loc[second] / prices.loc[first]
    np.testing.assert_allclose(result.weights, drift / drift.sum(), atol=1e-12, rtol=0)


def test_filtered_universe_and_frozen_holdings(panel):
    """Collected targets include the removed column and the separately frozen allocation."""
    prices, covars = panel
    include = pd.DataFrame(1., index=list(covars), columns=prices.columns)
    include.iloc[1:, 0] = 0.
    outcomes = {}
    targets = op.rolling_quadratic_optimisation(
        prices, op.Constraints(), covars, inclusion_indicators=include, outcomes=outcomes)
    _check_rows(outcomes, targets)
    assert targets.iloc[1, 0] == 0.
    frozen = {}
    targets = op.rolling_risk_budgeting(
        prices, op.Constraints(), None, covars, rebalancing_indicators=include, outcomes=frozen)
    _check_rows(frozen, targets)
    assert targets.iloc[1, 0] > 0.


def test_collect_only_solved_dates(panel):
    """No entry for a shortcut, but keep solves before the CARA reporting window."""
    prices, covars = panel
    outcomes = {}
    op.rolling_risk_budgeting(prices, op.Constraints(), pd.Series({prices.columns[0]: 1.}),
                              covars, outcomes=outcomes)
    assert not outcomes
    args = _arguments('rolling_maximize_cara_mixture', prices, covars)
    full = op.rolling_maximize_cara_mixture(**args)
    args['time_period'] = qis.TimePeriod(full.index[1], full.index[-1])
    targets = op.rolling_maximize_cara_mixture(**args, outcomes=outcomes)
    _check_rows(outcomes, full)
    pd.testing.assert_frame_equal(targets, full.iloc[1:], check_exact=True)
    audit = op.summarise_rolling_outcomes(outcomes, targets, prices)
    assert pd.isna(audit['weight_on_unpriced'].iloc[0])


def test_summary_uses_hard_rows_and_last_price_row():
    """Ignore soft rows and future prices, include shorts and preserve missing evidence."""
    dates = pd.date_range('2026-01-02', periods=3, freq='2D')
    weights = pd.DataFrame([[.6, -.4]] * 3, index=dates, columns=['A', 'B'])
    prices = pd.DataFrame([[1., 2.], [np.nan, 3.], [1., np.inf]],
                          index=pd.to_datetime(['2026-01-07', '2026-01-03', '2026-01-06']),
                          columns=['B', 'A'])
    soft = op.ConstraintResidual('box', 'A', .6, 0., .1, .5, 1e-6, False, False)
    hard = op.ConstraintResidual('box', 'B', -.4, -.2, 1., .2, 1e-6, True, False)
    results = {date: op.OptimizationOutcome(
        weights=weights.loc[date].to_numpy(), accepted=True, solver='test', status='optimal',
        context='', constraint_residuals=residuals)
        for date, residuals in zip(dates, [(), (soft, hard), (soft,)])}
    summary = op.summarise_rolling_outcomes(results)
    assert list(summary) == ['accepted', 'solver', 'status', 'fallback_source', 'reason',
                             'max_hard_violation', 'compliant']
    assert summary.index.equals(dates)
    assert summary.iloc[[0, 2]][['compliant', 'max_hard_violation']].isna().all().all()
    assert not summary.iloc[1].compliant and summary.iloc[1].max_hard_violation == .2
    assert list(op.summarise_rolling_outcomes({})) == list(summary)
    priced = op.summarise_rolling_outcomes(results, weights, prices)
    np.testing.assert_allclose(priced.weight_on_unpriced, [1., .4, .6])


@pytest.mark.parametrize('objective, maximum', [
    (op.PortfolioObjective.MAX_DIVERSIFICATION, .0563),
    (op.PortfolioObjective.MIN_VARIANCE, .0042),
    (op.PortfolioObjective.EQUAL_RISK_CONTRIBUTION, .0340),
])
def test_weight_on_unpriced_matches_delisted_columns(objective, maximum):
    """Compare to the two delisted holdings without using the summary's price lookup."""
    prices = fixture._masked_panel()
    covars = fixture._covars(prices)
    outcomes = {}
    targets = op.compute_rolling_optimal_weights(
        prices=prices, constraints=op.Constraints(), covar_dict=covars,
        portfolio_objective=objective, outcomes=outcomes)
    _check_rows(outcomes, targets)
    summary = op.summarise_rolling_outcomes(outcomes, targets, prices)
    last = pd.Timestamp('2023-01-31')
    dead = [asset for asset in prices if prices[asset].last_valid_index() == last]
    assert len(dead) == 2
    expected = targets.loc[:, dead].sum(axis=1).where(targets.index > last, 0.)
    observed = summary.weight_on_unpriced
    np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)
    assert (observed.loc[:last] == 0.).all()
    assert (observed > 0).sum() == (observed.index > last).sum() == 13
    assert round(observed.max(), 4) == maximum
