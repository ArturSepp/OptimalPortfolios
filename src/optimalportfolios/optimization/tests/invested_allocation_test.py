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
