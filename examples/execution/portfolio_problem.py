"""Inspect a seven-name portfolio before comparing execution methods.

Run: python -m examples.execution.portfolio_problem
The arrays share the instrument order listed in names, including settlement cash.
"""

from enum import Enum
import numpy as np
import pandas as pd

from optimalportfolios.execution import (
    ExecutionProblem, ExecutionRules, audit_execution, compile_states,
)


def portfolio_problem(ticket_cap=3, cost=0.0):
    """Build a feasible seven-name CORRIDOR example with overlapping group rows.

    Covariance is a supplied diagonal annual covariance, not an estimated risk
    model. The cost coefficient is annual variance per unit traded NAV, not bps.
    Current holdings already satisfy the hard domain, so base equals current.
    """
    current = np.array([.22, .16, .12, .18, .14, .13, .05])
    target = np.array([.16, .22, .10, .14, .18, .15, .05])
    full_lower = np.array([0., 0., 0., 0., 0., 0., .049])
    full_upper = np.array([.30, .30, .30, .30, .30, .20, .051])
    # Prepared CORRIDOR bounds are explicit inputs; the wrapper does not infer them.
    lower, upper = np.minimum(current, target), np.maximum(current, target)
    lower[-1], upper[-1] = full_lower[-1], full_upper[-1]
    problem = ExecutionProblem(
        names=("Equity_A", "Equity_B", "Equity_C", "Bond_A", "Bond_B", "Diversifier", "Cash"),
        cash=6, current=current, base=current, target=target,
        lower=lower, upper=upper, full_lower=full_lower, full_upper=full_upper,
        groups=np.array([[1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0, 0],
                         [1, 1, 1, 0, 0, 1, 0]], dtype=float),
        group_lower=np.array([.42, .28, .55]),
        group_upper=np.array([.55, .40, .70]),
        mandatory=np.zeros(7, dtype=bool), categories=("",) * 7,
        eligible=np.ones(7, dtype=bool), frozen=np.zeros(7, dtype=bool),
        rules=ExecutionRules(minimum_ticket=.02, holding_floor=.01, ticket_cap=ticket_cap),
        covariance=np.diag(np.square([.20, .18, .16, .06, .08, .12, 0.])),
        trade_cost=np.array([cost] * 6 + [0.]),
        provenance={"source": "deterministic synthetic teaching inputs"},
    )
    assert audit_execution(problem, problem.base)["passed"]
    return problem


class Locals(Enum):
    """Identify the example accepted by run_local."""
    PORTFOLIO_PROBLEM = 1


def run_local(local: Locals):
    """Display the model, permissible final weights, group exposures and funded base."""
    if local is not Locals.PORTFOLIO_PROBLEM:
        raise ValueError(f'Unknown local case: {local}')
    problem = portfolio_problem()
    print("Holdings, annual volatility and limits (%)")
    print(pd.DataFrame({
        "current": problem.current, "base": problem.base, "target": problem.target,
        "volatility": np.sqrt(np.diag(problem.covariance)),
        "hard_min": problem.full_lower, "hard_max": problem.full_upper,
        "corridor_min": problem.lower, "corridor_max": problem.upper,
    }, index=problem.names).mul(100).round(3).to_string())

    labels = ["Equities", "Bonds", "Equities and diversifier"]
    exposures = pd.DataFrame(problem.groups, index=labels, columns=problem.names)
    exposures["min_pct"] = 100 * problem.group_lower
    exposures["base_pct"] = 100 * (problem.groups @ problem.base)
    exposures["max_pct"] = 100 * problem.group_upper
    print("\nGroup loadings (fractions) and allocations (%)")
    print(exposures.round(3).to_string())

    rules = problem.rules
    print(f"\nAt most {rules.ticket_cap} noncash trades, minimum {rules.minimum_ticket:.1%}, "
          f"nonzero holding floor {float(rules.holding_floor):.1%}")
    print("Permitted final weights by instrument, before joint funding and group checks")
    for i, states in enumerate(compile_states(problem)):
        intervals = []
        for state in states:
            action = "cash" if i == problem.cash else ("trade" if state.ticket else "hold")
            intervals.append(f"{action} [{state.lower:.2%}, {state.upper:.2%}]")
        print(f"{problem.names[i]:12} {', '.join(intervals)}")
    print("Base audit:", audit_execution(problem, problem.base))


if __name__ == '__main__':
    run_local(local=Locals.PORTFOLIO_PROBLEM)
