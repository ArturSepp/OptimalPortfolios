"""Exact and Ranked may fund a trade through borrowing while settlement stays fixed."""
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
