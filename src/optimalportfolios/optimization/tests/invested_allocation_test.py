"""Compare variable-investment solves against closed-form allocations."""
import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from optimalportfolios.optimization.constraints import Constraints
from optimalportfolios.optimization.constraints.linear import LinearConstraints


@pytest.mark.parametrize(('score', 'optimum'), [(-.04, 1.), (.04, 1.5), (.12, 2.)])
def test_variable_budget(score, optimum):
    """The analytic optimum can lie at either endpoint or inside the budget."""
    policy = LinearConstraints(pd.DataFrame({'holding': [1.]}, index=['fund']),
                               upper=pd.Series({'holding': 1.}), relative_to_invested=True)
    constraints = Constraints(min_exposure=1., max_exposure=2., linear_constraints=policy)
    w = cp.Variable(1)
    active = w[0] - 1.
    problem = cp.Problem(cp.Maximize(score * active - .04 * cp.square(active)),
                         constraints.set_cvx_all_constraints(w=w))
    problem.solve(solver='CLARABEL')
    assert w.value[0] == pytest.approx(optimum, abs=1e-6)


def test_locked_position_and_group_share_use_distinct_bases():
    """A holding fixed in NAV units can constrain the total invested notional."""
    names = ['locked', 'eligible', 'blocked']
    loadings = pd.DataFrame({'concentration': [1., 0., 0.],
                             'funds': [1., 1., 0.]}, index=names)
    policy = LinearConstraints(loadings, lower=pd.Series({'funds': .9}),
                               upper=pd.Series({'concentration': .1}), relative_to_invested=True)
    constraint = Constraints(min_exposure=1., max_exposure=2.,
                             min_weights=pd.Series([.15, 0., 0.], index=names),
                             max_weights=pd.Series([.15, 2., 0.], index=names),
                             linear_constraints=policy)
    w = cp.Variable(3)
    cp.Problem(cp.Minimize(cp.sum(w)), constraint.set_cvx_all_constraints(w=w)).solve(
        solver='CLARABEL')
    np.testing.assert_allclose(w.value, [.15, 1.35, 0.], atol=1e-7)
    assert float(w.value @ loadings['concentration']) / w.value.sum() == pytest.approx(.1)


def test_filtered_positive_group_floor_remains_infeasible():
    """Removing the only group member preserves its positive minimum."""
    block = LinearConstraints(pd.DataFrame({'group': [1., 0.]}, index=['a', 'b']),
                              lower=pd.Series({'group': .2}), relative_to_invested=True)
    constraints = Constraints(min_exposure=1., max_exposure=2.,
                              linear_constraints=block.update(['b']))
    w = cp.Variable(1)
    problem = cp.Problem(cp.Minimize(cp.sum(w)), constraints.set_cvx_all_constraints(w=w))
    problem.solve(solver='CLARABEL')
    assert problem.status == cp.INFEASIBLE


def test_elastic_diagnosis_names_filtered_invested_floor():
    """The infeasibility report identifies the policy row and missing allocation."""
    from optimalportfolios.optimization.solver_diagnostics import diagnose_infeasibility
    block = LinearConstraints(pd.DataFrame({'required': [0.]}, index=['available']),
                              lower=pd.Series({'required': .075}), relative_to_invested=True)
    limits = Constraints(min_exposure=1., max_exposure=2., max_weights=pd.Series({'available': 2.}),
                         linear_constraints=block)
    diagnosis = diagnose_infeasibility(limits, solver='CLARABEL')
    assert diagnosis['linear_min:required:min'] == pytest.approx(.075, abs=1e-6)


def test_taa_reports_the_dated_unavailable_instrument_floor():
    """The dated solver error identifies the required fund absent from the covariance."""
    from optimalportfolios.optimization.taa.maximise_alpha_over_tre import (
        wrapper_maximise_alpha_over_tre,
    )
    names = ['available', 'unestimated']
    block = LinearConstraints(pd.DataFrame({'required_fund': [0., 1.]}, index=names),
                              lower=pd.Series({'required_fund': .075}), relative_to_invested=True)
    limits = Constraints(min_exposure=1., max_exposure=2., min_weights=pd.Series(0., index=names),
                         max_weights=pd.Series(2., index=names), linear_constraints=block)
    covariance = pd.DataFrame([[.04, np.nan], [np.nan, np.nan]], index=names, columns=names)
    with pytest.raises(ValueError, match='2008-06-30.*required_fund'):
        wrapper_maximise_alpha_over_tre(
            covariance, pd.Series(1., index=names), pd.Series([1., 0.], index=names),
            limits, context='2008-06-30')


@pytest.mark.parametrize('explicit', [False, True])
@pytest.mark.parametrize('filtered', [False, True])
def test_frozen_holding_survives_alignment_or_fails_closed(explicit, filtered):
    """Both prior-weight routes protect the full book, with explicit weights taking priority."""
    from optimalportfolios.optimization.taa.maximise_alpha_over_tre import (
        wrapper_maximise_alpha_over_tre,
    )

    names = ['available', 'frozen']
    prior = pd.Series([.8, .2], index=names)
    policy = LinearConstraints(pd.DataFrame({'all': [1., 1.]}, index=names),
                               upper=pd.Series({'all': 1.}), relative_to_invested=True)
    limits = Constraints(min_exposure=1., max_exposure=1.5, min_weights=prior * 0.,
                         max_weights=pd.Series(1.5, index=names), linear_constraints=policy,
                         weights_0=prior * 0. if explicit else prior)
    covariance = pd.DataFrame(np.diag([.04, np.nan if filtered else .04]),
                              index=names, columns=names)
    args = dict(pd_covar=covariance, alphas=pd.Series([1., 0.], index=names),
                benchmark_weights=prior, constraints=limits, weights_0=prior if explicit else None,
                rebalancing_indicators=pd.Series([1., 0.], index=names))
    if filtered:
        with pytest.raises(ValueError, match='frozen holdings changed.*frozen'):
            wrapper_maximise_alpha_over_tre(**args)
    else:
        weights, outcome = wrapper_maximise_alpha_over_tre(**args)
        assert outcome.accepted
        np.testing.assert_allclose(weights, [1.3, .2], atol=1e-6)


def test_invested_residuals_ignore_unbounded_rows_and_sides():
    """Only finite sides contribute to the report, including at non-unit investment."""
    from optimalportfolios.optimization.constraints.analytics import evaluate_constraint_residuals

    policy = LinearConstraints(
        pd.DataFrame({'cap': [1., 0.], 'absent': [0., 1.], 'open': [1., 1.]}),
        lower=pd.Series({'open': -np.inf, 'cap': -np.inf}),
        upper=pd.Series({'open': np.inf, 'cap': .55}), relative_to_invested=True)
    limits = Constraints(min_exposure=1., max_exposure=2., linear_constraints=policy)
    rows = [r for r in evaluate_constraint_residuals(np.array([.9, .6]), limits)
            if r.constraint_type == 'invested_allocation']
    assert [r.name for r in rows] == ['cap']
    assert rows[0].lower is None
    assert rows[0].actual == pytest.approx(.6)
    assert rows[0].violation == pytest.approx(.05)
    w = cp.Variable(2)
    problem = cp.Problem(cp.Maximize(w[0]), limits.set_cvx_all_constraints(w=w))
    problem.solve(solver='CLARABEL')
    assert w.value[0] == pytest.approx(1.1, abs=1e-6)


@pytest.mark.parametrize(('weights', 'accepted', 'message'), [
    ([.5, .2], True, 'invested exposure'),
    ([.9, .1], True, 'allocation limits breached'),
    ([.1, .9], True, 'allocation limits breached'),
    ([.1, .9], False, 'infeasible.*fallback'),
])
def test_taa_rechecks_delivered_investment(monkeypatch, weights, accepted, message):
    """A nominal success or rejected fallback cannot bypass the original mandate."""
    from optimalportfolios.optimization.constraints.analytics import evaluate_constraint_residuals
    from optimalportfolios.optimization.solver_diagnostics import OptimizationOutcome
    from optimalportfolios.optimization.taa import maximise_alpha_over_tre as taa

    names = ['a', 'b']
    policy = LinearConstraints(pd.DataFrame({'share': [1., 0.]}, index=names),
                               lower=pd.Series({'share': .2}), upper=pd.Series({'share': .8}),
                               relative_to_invested=True)
    limits = Constraints(min_exposure=1., max_exposure=2., linear_constraints=policy)
    candidate = np.array(weights)
    residuals = () if accepted else evaluate_constraint_residuals(candidate, limits)
    outcome = OptimizationOutcome(candidate, accepted, 'stub', 'test', '',
                                  constraint_residuals=residuals, fallback_source='prior')
    monkeypatch.setattr(taa, 'cvx_maximise_alpha_over_tre', lambda **kwargs: outcome)
    with pytest.raises(ValueError, match=message):
        taa.wrapper_maximise_alpha_over_tre(
            pd.DataFrame(np.eye(2), index=names, columns=names),
            pd.Series(1., index=names), pd.Series(.5, index=names), limits)


@pytest.mark.parametrize('blocked', [False, True])
def test_taa_rejects_unreachable_invested_cap(blocked):
    """Neither zero capacity nor a cap below every loading permits positive investment."""
    from optimalportfolios.optimization.taa import wrapper_maximise_alpha_over_tre

    names = ['a', 'b']
    policy = LinearConstraints(pd.DataFrame({'share': [1., 1.]}, index=names),
                               upper=pd.Series({'share': .9}), relative_to_invested=True)
    limits = Constraints(min_exposure=1., max_exposure=2., linear_constraints=policy,
                         max_weights=pd.Series(0., index=names) if blocked else None)
    with pytest.raises(ValueError, match='no eligible' if blocked else 'allocation caps.*share'):
        wrapper_maximise_alpha_over_tre(pd.DataFrame(np.eye(2), index=names, columns=names),
                                        pd.Series(1., index=names), pd.Series(.5, index=names),
                                        limits)
