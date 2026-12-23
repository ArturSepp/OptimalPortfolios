"""Shadow prices extracted from the original continuous TAA solve."""
import cvxpy as cvx
import numpy as np
import pandas as pd
import pytest

from optimalportfolios.optimization.constraints import (
    BenchmarkBetaConstraint, Constraints, ConstraintEnforcementType, GroupLowerUpperConstraints,
    LinearConstraints,
)
from optimalportfolios.optimization.taa.maximise_alpha_over_tre import cvx_maximise_tre_utility


def _solve(**kwargs):
    """Use a two-name book whose first asset would otherwise be overweight."""
    spec = Constraints(
        benchmark_weights=pd.Series([.5, .5], index=['A', 'B']),
        constraint_enforcement_type=ConstraintEnforcementType.UTILITY_CONSTRAINTS,
        **kwargs)
    return cvx_maximise_tre_utility(
        np.diag([.04, .04]), spec, np.array([.06, 0.]), solver='CLARABEL')


def test_upper_price_and_slack_are_from_one_solve(monkeypatch):
    """A 60% cap has marginal utility .06 - .16 * .10 = .044."""
    calls = []
    original = cvx.Problem.solve

    def track(problem, *args, **kwargs):
        """Count solves including any triggered by reporting."""
        calls.append(problem)
        return original(problem, *args, **kwargs)

    monkeypatch.setattr(cvx.Problem, 'solve', track)
    result = _solve(max_weights=pd.Series([.60, 1.], index=['A', 'B']))
    audit = result.constraint_diagnostics_frame().set_index('name')
    assert len(calls) == 1
    assert result.accepted
    assert audit.loc['A', 'dual_upper'] == pytest.approx(.044, abs=1e-5)
    assert audit.loc['B', 'slack_upper'] == pytest.approx(.60)
    assert pd.isna(audit.loc['A', 'dual_lower'])
    assert np.isfinite(audit.loc['total', 'dual_equality'])
    assert not result.residuals_frame().columns.str.startswith('dual').any()


def test_skipped_group_and_lower_price():
    """Empty groups and absent sides never shift the surviving dual."""
    groups = GroupLowerUpperConstraints(
        pd.DataFrame({'empty': [0., 0.], 'defensive': [0., 1.]}, index=['A', 'B']),
        pd.Series({'empty': 0., 'defensive': .40}), pd.Series({'defensive': np.nan}))
    audit = _solve(group_lower_upper_constraints=groups).constraint_diagnostics_frame()
    row = audit.loc[audit.constraint_type == 'group_weight'].squeeze()
    assert row['name'] == 'defensive'
    assert row.dual_lower == pytest.approx(.044, abs=1e-5)
    assert pd.isna(row.dual_upper)


def test_no_fallback_prices():
    """An infeasible fully invested book must not advertise shadow prices."""
    outcome = _solve(max_weights=pd.Series([.2, .2], index=['A', 'B']))
    assert not outcome.accepted
    assert outcome.constraint_diagnostics_frame().filter(like='dual_').isna().all().all()


def test_missing_dual_is_not_zero(monkeypatch, caplog):
    """Unavailable prices do not change a valid solution or another row's price."""
    original = cvx.Problem.solve

    def no_box_price(problem, *args, **kwargs):
        """Simulate a backend omitting just the box multiplier."""
        value = original(problem, *args, **kwargs)
        problem.constraints[-1].save_dual_value(None)
        return value

    monkeypatch.setattr(cvx.Problem, 'solve', no_box_price)
    answer = _solve(max_weights=pd.Series([.60, 1.], index=['A', 'B']))
    assert answer.accepted and answer.weights[0] == pytest.approx(.60)
    audit = answer.constraint_diagnostics_frame()
    assert audit.dual_upper.isna().all() and audit.dual_equality.notna().sum() == 1
    assert 'unavailable instrument_weight upper dual' in caplog.text


def test_invested_fraction_price_has_mandate_units():
    """Only 80% invested: a unit of the fraction bound moves the RHS by .8."""
    block = LinearConstraints(
        pd.DataFrame({'unused': [0., 1.], 'cap': [1., 0.]}, index=['A', 'B']),
        upper=pd.Series({'cap': .625}), relative_to_invested=True)
    result = _solve(linear_constraints=block, min_exposure=.8, max_exposure=.8)
    row = result.constraint_diagnostics_frame().set_index('name').loc['cap']
    assert result.accepted and row.actual == pytest.approx(.625)
    assert row.dual_upper == pytest.approx(.8 * .044, abs=1e-5)


def test_two_sided_beta_prices():
    """The group name portfolio must not be confused with the beta range."""
    beta = BenchmarkBetaConstraint(beta_min=.2, beta_max=.6,
                                   beta_loadings=pd.Series({'A': 1., 'B': 0.}))
    result = _solve(benchmark_beta_constraint=beta)
    row = result.constraint_diagnostics_frame().set_index('constraint_type').loc['benchmark_beta']
    assert row.dual_lower == pytest.approx(0., abs=1e-6)
    assert row.dual_upper == pytest.approx(.044, abs=1e-5)
