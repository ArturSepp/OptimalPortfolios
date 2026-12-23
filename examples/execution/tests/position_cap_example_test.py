"""Protect the position-cap example: outcomes by cap, capacity rule and native reporting."""

from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

from optimalportfolios.execution import (
    KernelConfig, apply_position_cap, audit_execution, wrapper_exact_execution,
    wrapper_kernel_execution, wrapper_ranked_execution,
)
from optimalportfolios.execution.position_cap import _cap_production_problem
from examples.execution import position_cap
from examples.execution.position_cap import capacity, capped_book, delivery_row, native_check

OUTCOMES = [  # cap, holdings, entries, exits, annual TE in bp
    (None, 8, "Infrastructure", "", 30.29),
    (8, 8, "Infrastructure", "", 30.29),
    (7, 7, "Infrastructure", "Small_Cap", 33.58),
    (6, 6, "", "Small_Cap", 85.66),
]


def capped(cap):
    """Return the example's prepared book, capped when a cap is given."""
    book = capped_book()
    return book if cap is None else apply_position_cap(book, cap)


def test_book_is_a_prepared_corridor_problem():
    """Seven funded holdings, real current-to-target corridors and one model entry."""
    book = capped_book()
    noncash = np.arange(len(book.names)) != book.cash
    np.testing.assert_array_equal(
        book.lower[noncash], np.minimum(book.current, book.target)[noncash])
    np.testing.assert_array_equal(
        book.upper[noncash], np.maximum(book.current, book.target)[noncash])
    assert audit_execution(book, book.base)["holdings"] == 7
    assert np.sum(noncash & (book.target > 0)) == 8
    assert book.names[np.argmax(book.target - book.current)] == "Infrastructure"
    np.testing.assert_allclose([book.current.sum(), book.target.sum()], [1., 1.])


@pytest.mark.parametrize("cap,holdings,entries,exits,te_bp", OUTCOMES)
def test_ranked_outcomes_by_cap(cap, holdings, entries, exits, te_bp):
    """Without a cap the entry is bought; tighter caps swap it in, then force an exit."""
    problem = capped(cap)
    row = delivery_row("Ranked", cap, problem, wrapper_ranked_execution(problem), 0.)
    assert row["delivered"] and row["holdings"] == holdings
    assert (row["entries"], row["exits"]) == (entries, exits)
    assert row["annual_te_bp"] == pytest.approx(te_bp, abs=.01)


def test_cap_five_admits_no_funded_portfolio():
    """Two exits free at least 13% of NAV; one ticket and the cash band absorb at most 5%."""
    book = capped_book()
    held = (np.arange(len(book.names)) != book.cash) & (book.current > 0)
    freed = np.sort(book.current[held])[:2].sum()
    # The third ticket can only add to a held name: an entry would need a third exit.
    purchase = np.max(book.upper[held] - book.current[held])
    cash = book.full_upper[book.cash] - book.current[book.cash]
    np.testing.assert_allclose([freed, purchase, cash], [.13, .01, .04])
    assert freed > purchase + cash
    row = delivery_row("Ranked", 5, capped(5), wrapper_ranked_execution(capped(5)), 0.)
    assert not row["delivered"] and row["holdings"] is None


@pytest.mark.parametrize("cap,reachable", [(8, True), (5, True), (4, True), (3, False)])
def test_capacity_restates_the_production_check(cap, reachable):
    """The printed rule agrees with the check the production functions run before solving."""
    book = capped_book()
    excess, exits = capacity(apply_position_cap(book, cap).provenance["position_cap"])
    assert (excess <= exits) is reachable
    config = SimpleNamespace(position_cap=cap)
    if reachable:
        assert _cap_production_problem(book, config, {}).rules.position_cap == cap
    else:
        with pytest.raises(RuntimeError, match="unreachable before any solve"):
            _cap_production_problem(book, config, {})


def test_native_check_separates_empty_runs_from_failures():
    """A native solve that ran may deliver nothing; a failed or witnessless one is incomplete."""
    def result(weights, **info):
        """Return a minimal result double for the evidence check."""
        return SimpleNamespace(weights=weights, diagnostics=info)

    assert native_check("Exact", result(None, native_status="solsta.unknown"))[0]
    assert not native_check("Exact", result(None, native_status="solver_error", error="x"))[0]
    assert not native_check("Kernel", result(None, subproblems=[]))[0]
    prepared = [{"source": "common_prepared_incumbent", "audit": {"passed": True}}]
    assert not native_check("Exact", result(np.ones(1), native_status="solsta.integer_optimal",
                                            incumbent_events=prepared))[0]
    native = [{"source": "native_return", "audit": {"passed": True}}]
    assert native_check("Exact", result(np.ones(1), native_status="solsta.integer_optimal",
                                        incumbent_events=native))[0]


def test_default_command_without_native(monkeypatch, capsys):
    """The unattended command runs Ranked only and reports every cap honestly."""
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL", "SCS", "OSQP"])
    monkeypatch.setattr("sys.argv", ["position_cap"])
    position_cap.run_local(local=position_cap.Locals.POSITION_CAP,
                           **vars(position_cap._cli_options()))
    out = capsys.readouterr().out
    assert "Exact: NOT RUN. Kernel: NOT RUN." in out
    assert "Cap 3: unreachable, n - P = 4 > X_m + min(B, X_o) = 3." in out
    assert "Cap 7: the base holds 7, so 0 exit(s) needed and at most 3 possible" in out
    assert "Holdings: current 7, target 8, none 8, 8 8, 7 7, 6 6" in out
    assert "bounded_abstention" in out


@pytest.mark.skipif(
    "MOSEK" not in cp.installed_solvers(), reason="Optional native backend unavailable"
)
def test_native_engines_match_ranked_on_every_cap(monkeypatch, capsys):
    """Exact and Kernel deliver the same holdings and risk, and nothing under cap five."""
    probe = wrapper_exact_execution(capped(None), "CORRIDOR", time_limit_s=10, threads=1)
    if probe.diagnostics.get("native_status") == "solver_error":
        pytest.skip("Optional native licence unavailable")
    config = KernelConfig(time_limit_s=10, minimum_kernel=2, kernel_per_ticket=1)
    for cap, holdings, entries, exits, te_bp in OUTCOMES:
        problem = capped(cap)
        for method, solved in (
            ("Exact", wrapper_exact_execution(problem, "CORRIDOR", time_limit_s=10, threads=1,
                                              gap_rel=1e-4)),
            ("Kernel", wrapper_kernel_execution(problem, config)),
        ):
            row = delivery_row(method, cap, problem, solved, 0.)
            assert native_check(method, solved)[0]
            assert (row["holdings"], row["entries"], row["exits"]) == (holdings, entries, exits)
            assert row["annual_te_bp"] == pytest.approx(te_bp, abs=.01)
    assert wrapper_exact_execution(capped(5), "CORRIDOR", time_limit_s=10).weights is None
    monkeypatch.setattr("sys.argv", ["position_cap", "--native"])
    position_cap.run_local(local=position_cap.Locals.POSITION_CAP,
                           **vars(position_cap._cli_options()))
    assert "Exact: NOT RUN" not in capsys.readouterr().out
