"""Keep the optional quadprog backend outside OP's ordinary import boundary."""
import builtins
import importlib
import importlib.metadata
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import optimalportfolios as op
from optimalportfolios.optimization.risk_allocation.risk_budgeting_solver import (
    _project_polyhedron,
    solve_constrained_risk_budgeting,
)
from optimalportfolios.tests.data.multiasset import load_multiasset_data


def test_quadprog_is_only_a_riskbudget_extra():
    """Installed metadata must not make the GPL backend a base requirement."""
    metadata = importlib.metadata.metadata("optimalportfolios")
    requirements = [r for r in metadata.get_all("Requires-Dist", [])
                    if r.lower().startswith("quadprog")]
    assert len(requirements) == 1
    assert requirements[0].replace(" ", "") == 'quadprog>=0.1.11;extra=="riskbudget"'
    assert "riskbudget" in metadata.get_all("Provides-Extra", [])


def test_ordinary_import_does_not_attempt_quadprog(tmp_path):
    """Reject an eager backend import even in an environment that has the extra."""
    script = '''
import importlib.abc
import sys
class NoQuadprog(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'quadprog':
            raise AssertionError('OP ordinary import attempted quadprog')
        return None
sys.meta_path.insert(0, NoQuadprog())
import optimalportfolios
assert 'quadprog' not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path,
                            capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture
def no_quadprog(monkeypatch):
    """Block the optional backend and record any attempts to import it."""
    attempts = []
    original = builtins.__import__

    def absent_backend(name, *args, **kwargs):
        """Model precisely the unavailable optional module, regardless of installed extras."""
        if name == "quadprog":
            attempts.append(name)
            raise ModuleNotFoundError("No module named 'quadprog'", name="quadprog")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", absent_backend)
    return attempts


def test_plain_risk_budgeting_without_quadprog(no_quadprog):
    """Plain solves reproduce the requested risk shares at all three entry points."""
    prices = load_multiasset_data().prices.iloc[-120:, :4]
    returns = prices.pct_change().dropna()
    dates = prices.index[[-4, -1]]
    covars = {date: returns.loc[:date].cov() for date in dates}
    budget = pd.Series([0.1, 0.2, 0.3, 0.4], index=prices.columns)
    constraints = op.Constraints(is_long_only=True)
    target = budget.to_numpy()
    direct = []
    for covar in covars.values():
        matrix = covar.to_numpy()
        weights, _ = solve_constrained_risk_budgeting(matrix, budgets=target)
        direct.append(weights)
        assert (weights > 0).all()
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-12, rtol=0)
        shares = weights * (matrix @ weights) / (weights @ matrix @ weights)
        np.testing.assert_allclose(shares, target, atol=1e-8, rtol=0)
        public = op.opt_risk_budgeting(matrix, constraints, risk_budget=target)
        np.testing.assert_allclose(public, weights, atol=1e-12, rtol=0)

    rolling = op.rolling_risk_budgeting(prices, constraints, budget, covars)
    assert rolling.index.equals(dates)
    assert rolling.columns.equals(prices.columns)
    np.testing.assert_allclose(rolling.to_numpy(), direct, atol=1e-12, rtol=0)
    assert not no_quadprog


@pytest.mark.parametrize("entry", ["projection", "solver", "public_wrapper"])
def test_missing_quadprog_has_actionable_error(no_quadprog, entry):
    """Bounded solves propagate the missing extra through the public API."""
    with pytest.raises(ImportError, match=r'pip install "optimalportfolios\[riskbudget\]"'):
        if entry == "projection":
            _project_polyhedron(np.array([.5, .5]), -np.eye(2), np.zeros(2))
        elif entry == "solver":
            solve_constrained_risk_budgeting(np.eye(2), bounds=np.array([[0., .75], [0., 1.]]))
        else:
            limits = op.Constraints(is_long_only=True, max_weights=pd.Series([.75, 1.]))
            op.opt_risk_budgeting(np.eye(2), limits)


def test_broken_backend_dependency_is_not_reported_as_missing_extra(monkeypatch):
    """An installed but broken backend retains its original dependency diagnostic."""
    original = builtins.__import__

    def broken_backend(name, *args, **kwargs):
        """Simulate a different missing module during backend import."""
        if name == "quadprog":
            raise ModuleNotFoundError("missing backend dependency", name="backend_dependency")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_backend)
    with pytest.raises(ModuleNotFoundError) as caught:
        _project_polyhedron(np.array([.5, .5]), -np.eye(2), np.zeros(2))
    assert caught.value.name == "backend_dependency"


def test_required_riskbudget_lane_rejects_missing_extra(monkeypatch):
    """A required backend lane must fail rather than report an all-skipped success."""
    hooks = importlib.import_module("optimalportfolios.conftest")
    monkeypatch.setattr(hooks.importlib.util, "find_spec", lambda name: None)
    monkeypatch.delenv("OP_REQUIRE_FACTOR_INTEGRATION", raising=False)
    monkeypatch.setenv("OP_REQUIRE_RISKBUDGET", "1")
    with pytest.raises(pytest.UsageError, match="requires optimalportfolios"):
        hooks.pytest_collection_modifyitems(None, [])


@pytest.mark.parametrize("installed", [False, True])
def test_only_marked_backend_cases_are_skipped(monkeypatch, installed):
    """Base assertions remain meaningful without a backend installation."""
    hooks = importlib.import_module("optimalportfolios.conftest")
    monkeypatch.setattr(hooks.importlib.util, "find_spec",
                        lambda name: object() if installed else None)
    monkeypatch.delenv("OP_REQUIRE_FACTOR_INTEGRATION", raising=False)
    monkeypatch.delenv("OP_REQUIRE_RISKBUDGET", raising=False)
    base_marks, backend_marks = [], []
    base = SimpleNamespace(get_closest_marker=lambda name: None, add_marker=base_marks.append)
    backend = SimpleNamespace(
        get_closest_marker=lambda name: True if name == "riskbudget" else None,
        add_marker=backend_marks.append,
    )
    hooks.pytest_collection_modifyitems(None, [base, backend])
    assert not base_marks
    assert len(backend_marks) == (0 if installed else 1)
