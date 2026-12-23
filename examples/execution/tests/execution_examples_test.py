"""Protect the supplied domain and honest native reporting in the teaching examples."""

from dataclasses import fields, replace
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pytest

from optimalportfolios.execution import (
    ExecutionProblem, ExecutionRules, KernelConfig, MandatoryTrades, MatchedExecutionPolicyConfig,
    RankedConfig, audit_execution, build_execution_target,
    resolve_production_problem, solve_execution_portfolio, wrapper_exact_execution,
)
from examples.execution import compare_methods, coordinated_trades, policy, trade_list
from examples.execution.compare_methods import native_evidence
from examples.execution.coordinated_trades import pair_problem
from examples.execution.portfolio_problem import portfolio_problem


@pytest.mark.parametrize("problem", [portfolio_problem(), pair_problem(2)])
def test_prepared_corridors(problem):
    """Require real current-to-target corridors rather than relabelled hard bounds."""
    noncash = np.arange(len(problem.names)) != problem.cash
    np.testing.assert_array_equal(
        problem.lower[noncash], np.minimum(problem.current, problem.target)[noncash])
    np.testing.assert_array_equal(
        problem.upper[noncash], np.maximum(problem.current, problem.target)[noncash])
    assert np.all(problem.full_lower <= problem.lower)
    assert np.all(problem.full_upper >= problem.upper)


def test_core_examples_without_native(monkeypatch, capsys):
    """Exercise default commands with MOSEK and SCIP explicitly absent."""
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL", "SCS", "OSQP"])
    policy.run_local(local=policy.Locals.POLICY)
    assert "Engine: ranked_audited_fallback" in capsys.readouterr().out
    trade_list.run_local(local=trade_list.Locals.TRADE_LIST)
    walkthrough = capsys.readouterr().out
    assert walkthrough.count("Engine: ranked_audited_fallback") == 2
    assert "Mandatory 1, discretionary 0" in walkthrough
    assert "Mandatory 1, discretionary 1" in walkthrough
    coordinated_trades.run_local(local=coordinated_trades.Locals.COORDINATED_TRADES)
    assert "Ranked K=2" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["compare_methods"])
    compare_methods.run_local(local=compare_methods.Locals.COMPARE_METHODS)
    assert "Exact: NOT RUN. Kernel: NOT RUN." in capsys.readouterr().out


@pytest.mark.parametrize("method", ["Exact", "Kernel"])
def test_prepared_incumbent_is_not_native_success(method):
    """Passing the portfolio audit alone must never qualify a native comparison."""
    info = {"native_status": "solver_unavailable", "subproblems": [],
            "incumbent_events": [{"source": "common_prepared_incumbent",
                                  "audit": {"passed": True}}]}
    assert not native_evidence(method, SimpleNamespace(diagnostics=info))["native_usable"]


@pytest.mark.parametrize("method", ["Exact", "Kernel"])
def test_native_error_rejects_audited_candidate(method):
    """An audited native witness does not erase a backend error."""
    info = {"native_status": "solver_error", "error": "unavailable backend",
            "subproblems": [{"error": "unavailable backend"}],
            "incumbent_events": [{"source": "native_return", "audit": {"passed": True}}]}
    assert not native_evidence(method, SimpleNamespace(diagnostics=info))["native_usable"]


@pytest.mark.parametrize("cap,additional,expected", [
    (1, False, [0, 30, 20, 20, 21, 9]),
    (1, True, [0, 34, 20, 20, 21, 5]),
    (2, False, [0, 34, 20, 20, 21, 5]),
])
def test_funded_orders(monkeypatch, cap, additional, expected):
    """Reconcile every order to holdings and cash, including the compulsory sale."""
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL"])
    inputs = trade_list.rebalance_inputs(cap, additional)
    problem, _ = resolve_production_problem(*inputs)
    np.testing.assert_allclose(problem.base, [0, .30, .20, .20, .21, .09], atol=1e-14)
    result = solve_execution_portfolio(*inputs)
    assert result.accepted and result.compliant
    table = result.trade_table
    assert table.attrs["execution"]["engine"] == "ranked_audited_fallback"
    assert table.index[table.mandatory_trade].tolist() == ["Exit"]
    assert table.loc["Exit", "mandatory_category"] == "model_exit"
    assert table.loc["Fixed", "pinned_instruction"]
    assert table.index[table.trade_candidate].tolist() == ["Buy"]
    optional = ["Buy"] if expected[1] == 34 else []
    assert table.index[table.selected_trade].tolist() == optional
    orders = trade_list.order_list(problem, result)
    assert orders.index.tolist() == ["Exit", *optional]
    assert orders.side.tolist() == ["Sell"] + ["Buy"] * len(optional)
    assert orders.mandatory_trade.tolist() == [True] + [False] * len(optional)
    assert problem.rules.ticket_cap == len(orders)
    assert problem.rules.discretionary_allowance == (cap if additional else None)
    np.testing.assert_allclose(result.weights, np.array(expected) / 100, atol=1e-6, rtol=0)
    delta = orders.executed_trade.reindex(table.index, fill_value=0.)
    delta.loc["Cash"] = -delta.sum()
    np.testing.assert_allclose(table.current_weight + delta, result.weights,
                               atol=problem.rules.audit_tolerance, rtol=0)
    audit = table.attrs["execution"]["audit"]
    assert audit["passed"] and audit["mandatory_tickets"] == 1
    assert audit["discretionary_tickets"] == len(optional)
    assert audit["gross_noncash_turnover"] == pytest.approx(.04 * len(orders), abs=1e-6)
    view = trade_list.opportunities(problem, table)
    assert view.index[view.optional_move].tolist() == ["Buy"]
    assert view.loc["Small", "reason"] == "no trade fits"
    assert view.loc["Fixed", "reason"] == "fixed instruction"
    assert view.loc["Off-cycle", "reason"] == "off cycle"
    assert view.loc["Buy", "reason"] == ("selected" if optional else "eligible, not selected")


def test_ticket_exemption_and_real_breaches():
    """An explicit mandatory exemption changes only the minimum size check."""
    problem, _ = resolve_production_problem(*trade_list.rebalance_inputs())
    rules = replace(problem.rules, minimum_ticket=.05)
    exempt = replace(problem, rules=rules)
    audit = audit_execution(exempt, exempt.base)
    assert audit["passed"] and audit["subminimum_exempt_tickets"] == audit["tickets"] == 1
    strict = replace(exempt, rules=replace(rules, exemption_mask=False))
    assert "minimum_ticket" in audit_execution(strict, strict.base)["violations"]
    limited = replace(problem, rules=replace(problem.rules, ticket_cap=0))
    assert "total_ticket_cap" in audit_execution(limited, limited.base)["violations"]
    bad_group = replace(problem, group_upper=np.array([.905]))
    assert "groups" in audit_execution(bad_group, bad_group.base)["violations"]
    with pytest.raises(ValueError, match="must be pinned"):
        replace(problem, eligible=np.zeros(len(problem.names), dtype=bool))


def test_reject_bad_delivery_and_misalignment(monkeypatch):
    """A rejected portfolio or an incorrect instrument order cannot produce orders."""
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL"])
    inputs = trade_list.rebalance_inputs()
    problem, _ = resolve_production_problem(*inputs)
    result = solve_execution_portfolio(*inputs)
    with pytest.raises(ValueError, match="align"):
        trade_list.order_list(problem, replace(result, trade_table=result.trade_table.iloc[::-1]))
    with pytest.raises(ValueError, match="audit"):
        trade_list.order_list(problem, replace(result, weights=result.trade_table.current_weight))
    changed = result.trade_table.copy()
    changed.loc["Exit", "executed_trade"] = 0.
    with pytest.raises(ValueError, match="disagrees"):
        trade_list.order_list(problem, replace(result, trade_table=changed))
    with pytest.raises(ValueError, match="accepted"):
        trade_list.order_list(problem, SimpleNamespace(accepted=False))


def test_both_engines_fail_closed(monkeypatch):
    """A bad fallback after an unavailable primary cannot produce a portfolio."""
    from optimalportfolios.execution import policy as matched

    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL"])
    monkeypatch.setattr(matched, "wrapper_ranked_execution", lambda p, cfg: SimpleNamespace(
        weights=p.current, status="invalid", diagnostics={}))
    with pytest.raises(RuntimeError, match="fallback rejected"):
        solve_execution_portfolio(*trade_list.rebalance_inputs())


def test_overlapping_groups_and_trading_cost():
    """Check the published example's group arithmetic and one-at-a-time comparisons."""
    from optimalportfolios.execution import wrapper_ranked_execution

    base = portfolio_problem()
    assert base.groups.shape == (3, len(base.names))
    assert base.names[base.cash] == "Cash"
    # Equity A/B/C total 50%, the two bonds 32%, and equities plus diversifier 63%.
    np.testing.assert_allclose(base.groups @ base.current, [.50, .32, .63])
    assert base.rules.zero_tolerance == 1e-8 and base.rules.audit_tolerance == 1e-7
    summary = []
    for problem in (base, portfolio_problem(ticket_cap=2), portfolio_problem(cost=.0005)):
        solved = wrapper_ranked_execution(problem)
        audit = audit_execution(problem, solved.weights)
        assert audit["passed"] and audit["tickets"] == 2
        moved = abs(solved.weights - problem.current) > problem.rules.zero_tolerance
        traded = [name for i, name in enumerate(problem.names) if i != problem.cash and moved[i]]
        assert traded == ["Equity_A", "Equity_B"]
        summary.append([100 * audit["gross_noncash_turnover"], solved.diagnostics["annual_te_bp"]])
    # Check the displayed teaching values. Feasibility was checked independently above.
    np.testing.assert_allclose(summary, [[12., 56.57], [12., 56.57], [9.23, 67.70]],
                               atol=.01, rtol=0)


def test_tutorial_contract(monkeypatch, capsys):
    """Execute the quick start and keep both public input paths documented."""
    source = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    configs = (ExecutionRules, ExecutionProblem, MatchedExecutionPolicyConfig,
               MandatoryTrades, RankedConfig, KernelConfig)
    names = {f.name for cls in configs for f in fields(cls)}
    for func in (build_execution_target, solve_execution_portfolio, wrapper_exact_execution):
        names.update(signature(func).parameters)
    assert not {name for name in names if f"`{name}`" not in source}
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL"])
    quickstart, policy_example = source.split("```python\n")[1:]
    exec(quickstart.split("```", 1)[0], {})
    assert capsys.readouterr().out.splitlines() == ["1 0 0.0", "2 2 10.0"]
    exec(policy_example.split("```", 1)[0], {})
    assert capsys.readouterr().out.strip() == "ranked_audited_fallback 2"
