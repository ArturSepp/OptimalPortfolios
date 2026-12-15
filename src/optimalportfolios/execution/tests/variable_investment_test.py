"""Variable investment with fixed or independently movable settlement cash."""
import cvxpy as cp
import numpy as np
import pytest
from optimalportfolios.execution import (
    ExecutionProblem, ExecutionRules, audit_execution,
    wrapper_exact_execution, wrapper_ranked_execution,
)


@pytest.mark.parametrize("engine", ["exact", "ranked"])
def test_locked_invested_share_and_independent_borrowing(engine):
    """Both engines may borrow to meet a target while respecting a frozen holding."""
    if engine == "exact" and "MOSEK" not in cp.installed_solvers():
        pytest.skip("Optional native backend unavailable")
    current = np.array([.15, 1.3, .05])
    upper = np.array([.15, 1.8, .05])
    lower = np.array([.15, .8, .05])
    problem = ExecutionProblem(
        names=('locked', 'fund', 'settlement'), cash=2, current=current, base=current,
        target=np.array([.15, 1.5, .05]), lower=lower, upper=upper,
        full_lower=lower, full_upper=upper, minimum_investment=1., investment=2.,
        groups=np.array([[.9, -.1, -.1]]), group_lower=np.array([-.2]), group_upper=np.zeros(1),
        mandatory=np.zeros(3, bool), eligible=np.array([False, True, True]),
        frozen=np.array([True, False, False]), categories=('', '', ''),
        rules=ExecutionRules(ticket_cap=1, minimum_ticket=.01, holding_floor=.005),
        covariance=np.eye(3))
    result = (wrapper_exact_execution(problem, 'CORRIDOR', time_limit_s=15.)
              if engine == 'exact' else wrapper_ranked_execution(problem))
    if engine == "exact" and "license" in result.diagnostics.get("error", "").lower():
        pytest.skip("Optional native licence unavailable")
    assert audit_execution(problem, result.weights)['passed']
    np.testing.assert_allclose(result.weights, problem.target, atol=1e-5)
    assert result.weights.sum() == pytest.approx(1.7, abs=1e-5)
    assert not audit_execution(problem, np.array([.15, .8, .05]))['passed']


@pytest.mark.parametrize("engine", ["ranked", "exact", "perspective"])
def test_free_cash_uses_no_ticket_in_scarce_search(engine):
    """With identity risk, spend the one ticket on the larger gap and match cash freely."""
    from optimalportfolios.execution import RankedConfig

    if engine != "ranked" and "MOSEK" not in cp.installed_solvers():
        pytest.skip("Optional native backend unavailable")
    current = np.array([.6, .4, .05])
    lower, upper = np.array([.4, .3, .01]), np.array([.9, .7, .12])
    problem = ExecutionProblem(
        names=('a', 'b', 'cash'), cash=2, current=current, base=current,
        target=np.array([.8, .5, .07]), lower=lower, upper=upper,
        full_lower=lower, full_upper=upper, minimum_investment=1., investment=2.,
        groups=np.empty((0, 3)), group_lower=np.empty(0), group_upper=np.empty(0),
        mandatory=np.zeros(3, bool), eligible=np.ones(3, bool),
        frozen=np.zeros(3, bool), categories=('', '', ''),
        rules=ExecutionRules(ticket_cap=1, minimum_ticket=.01), covariance=np.eye(3))
    if engine == "ranked":
        result = wrapper_ranked_execution(problem, RankedConfig(compute_bound=True))
        bound = result.diagnostics['bounds']['perspective']
        assert 'certificate_error' not in bound
        assert bound['primal'] is not None
        assert bound['lower_bound'] <= .01 + 1e-8
    else:
        result = wrapper_exact_execution(
            problem, 'CORRIDOR', perspective=engine == 'perspective', time_limit_s=15.)
        if 'license' in result.diagnostics.get('error', '').lower():
            pytest.skip("Optional native licence unavailable")
        assert not result.diagnostics.get('error')
    assert audit_execution(problem, result.weights)['passed']
    np.testing.assert_allclose(result.weights, [.8, .4, .07], atol=1e-5)


def test_budget_repair_does_not_force_full_investment():
    """A deficient base can meet the floor without borrowing up to the cap."""
    from dataclasses import replace
    from optimalportfolios.execution.preparation import prepare_common_execution
    from optimalportfolios.execution.tests.formulation_test import example

    problem = replace(example(), minimum_investment=.21, investment=.4)
    prepared, record = prepare_common_execution(problem, solver='SCIPY')
    assert prepared is not None, record
    assert audit_execution(prepared, prepared.base)['passed']
    assert .21 - 1e-7 <= prepared.base.sum() < .4
    assert prepared.mandatory_count == 0
    for invalid in [0., .4, np.nan]:
        with pytest.raises(ValueError, match='finite positive floor'):
            replace(problem, minimum_investment=invalid)


def test_production_compiles_invested_rows_with_independent_settlement():
    """The lifecycle and production adapter retain both sides of a relative policy."""
    from dataclasses import replace
    import pandas as pd
    from optimalportfolios.execution.lifecycle import build_execution_target
    from optimalportfolios.execution.production import resolve_production_problem
    from optimalportfolios.execution.tests.production_test import inputs
    from optimalportfolios.optimization.constraints import LinearConstraints

    table, limits, covariance, config = inputs()
    names = table.index
    policy = LinearConstraints(pd.DataFrame({'A share': [1., 0., 0.]}, index=names),
                               lower=pd.Series({'A share': .3}), upper=pd.Series({'A share': .5}),
                               relative_to_invested=True)
    limits = replace(limits, max_exposure=2., group_lower_upper_constraints=None,
                     linear_constraints=policy)
    current = pd.Series([.4, .2, .4], index=names)
    target = pd.Series([.6, .2, .4], index=names)
    table = build_execution_target(current, target, config, variable_investment=True)
    problem, _ = resolve_production_problem(table, limits, covariance, config)
    assert (problem.minimum_investment, problem.investment) == (1., 2.)
    assert audit_execution(problem, target.to_numpy())['passed']
    assert 'groups' in audit_execution(problem, np.array([.6, .2, .3]))['violations']
    assert 'groups' in audit_execution(problem, np.array([.4, .2, .9]))['violations']
