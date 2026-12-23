"""Run the introductory solvers without Yahoo downloads, plots or commercial solvers."""

import importlib
import socket
import sys

import cvxpy as cp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from examples.solvers.one_date import sample_data


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    """Keep all samples independent of network access, displays and commercial solvers."""
    def forbidden(*args, **kwargs):
        """Fail on network or interactive display in the sample path."""
        raise AssertionError("Sample must be offline and non-interactive")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(plt, "show", forbidden)
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL", "SCS", "OSQP"])
    monkeypatch.setitem(sys.modules, "yfinance", None)


@pytest.mark.parametrize("name", [
    "min_variance", "max_diversification", "max_sharpe", "minimum_tracking_error",
    "tracking_error", "risk_budgeting", "carra_mixture", "target_return",
])
def test_sample_solver(name, monkeypatch, capsys):
    """Run the CLI route on synthetic prices and check the actual returned allocation."""
    monkeypatch.setattr(sys, "argv", [name, "--sample"])
    existing = plt.get_fignums()
    module = importlib.import_module(f"examples.solvers.{name}")
    local, sample = module.one_date.solver_options(module.Locals, module.__doc__)
    weights = module.run_local(local=local, sample=sample)
    assert weights.index.equals(sample_data().prices.columns)
    assert np.isfinite(weights).all() and weights.min() >= -1e-6
    if name == "target_return":
        assert .50 - 1e-6 <= weights.sum() <= 1 + 1e-6
        assert weights.max() <= .15 + 1e-6
    else:
        assert weights.sum() == pytest.approx(1., abs=1e-6)
        groups = weights.groupby(sample_data().group_data).sum()
        if name in {"max_sharpe", "carra_mixture"}:
            np.testing.assert_allclose(groups, .25, atol=1e-6, rtol=0)
        else:
            assert groups.between(.10 - 1e-6, .30 + 1e-6).all()
    if name == "minimum_tracking_error":
        assert weights.iloc[0] <= .03 + 1e-6
    output = capsys.readouterr().out
    assert "Synthetic" in output and "volatility" in output
    if name == "risk_budgeting":
        assert "achieved" in output
    if name == "max_diversification":
        assert "Diversification ratio" in output
    assert plt.get_fignums() == existing



@pytest.mark.parametrize("module_name,lower,upper", [
    ("backtests.minimal_backtest", 0., .50),
    ("solvers.long_short", -.25, .25),
])
def test_sample_backtest(module_name, lower, upper, monkeypatch, capsys):
    """Run the full quarterly path and inspect every target, not just the last one."""
    monkeypatch.setattr(sys, "argv", [module_name, "--sample"])
    existing = plt.get_fignums()
    module = importlib.import_module(f"examples.{module_name}")
    local = module.Locals[module_name.split(".")[-1].upper()]
    weights, portfolio = module.run_local(local=local, sample=module._cli_options().sample)
    assert weights.columns.equals(sample_data().prices.columns)
    assert weights.index.to_period("Q").is_unique and len(weights) > 4
    assert np.isfinite(weights).all().all()
    assert weights.min().min() >= lower - 1e-6 and weights.max().max() <= upper + 1e-6
    net = weights.sum(axis=1)
    if lower == 0:
        np.testing.assert_allclose(net, 1., atol=1e-6, rtol=0)
    else:
        assert net.between(-1.000001, 1.000001).all()
        assert weights.min().min() < 0
    nav = portfolio.get_portfolio_nav()
    assert nav.index[0] == weights.index[0] and nav.index[-1] > weights.index[-1]
    assert np.isfinite(nav).all()
    assert "NAV" in capsys.readouterr().out
    assert plt.get_fignums() == existing


def test_sample_implied_budgets(monkeypatch):
    """Check that fitted budgets reproduce the capital mix on average."""
    monkeypatch.setattr(sys, "argv", ["balanced_risk_budgets", "--sample"])
    example = importlib.import_module("examples.backtests.balanced_risk_budgets")
    comparison = example.run_local(local=example.Locals.ILLUSTRATE_WEIGHTS,
                                   sample=example._use_sample())
    target = [.55, .35, .10]
    np.testing.assert_allclose(comparison["target capital"], target)
    # OP's inverse fit has separate mean and worst-name error requirements.
    errors = (comparison["average capital"] - target).abs()
    assert errors.mean() <= 1e-4
    assert errors.max() <= 1e-3
    assert comparison["risk budget"].sum() == pytest.approx(1.)
    assert not np.allclose(comparison["risk budget"], target)
