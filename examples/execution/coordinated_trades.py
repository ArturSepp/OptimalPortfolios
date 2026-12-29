"""Show why a sale and purchase can need two tickets together.

Run: python -m examples.execution.coordinated_trades
This self-contained first example uses core OP with CLARABEL.
"""

from enum import Enum
import numpy as np
import pandas as pd

from optimalportfolios.execution import (
    ExecutionProblem, ExecutionRules, audit_execution, wrapper_ranked_execution,
)


def pair_problem(ticket_cap):
    """Supply a two-name switch for which tight cash rules out one-sided trades."""
    current = np.array([.50, .45, .05])
    lower, upper = np.array([.45, .45, .049]), np.array([.50, .50, .051])
    return ExecutionProblem(
        names=("Seller", "Buyer", "Cash"), cash=2, current=current, base=current,
        target=np.array([.45, .50, .05]), lower=lower, upper=upper,
        full_lower=np.array([0., 0., .049]), full_upper=np.array([.80, .80, .051]),
        groups=np.array([[1., 1., 0.]]),
        group_lower=np.array([.949]), group_upper=np.array([.951]),
        mandatory=np.zeros(3, dtype=bool), categories=("",) * 3,
        eligible=np.ones(3, dtype=bool), frozen=np.zeros(3, dtype=bool),
        rules=ExecutionRules(minimum_ticket=.02, holding_floor=.01, ticket_cap=ticket_cap),
        covariance=np.diag([.04, .04, 0.]),
    )


class Locals(Enum):
    """Identify the example accepted by run_local."""
    COORDINATED_TRADES = 1


def run_local(local: Locals):
    """Compare the audited solution with the switch implied by the cash band."""
    if local is not Locals.COORDINATED_TRADES:
        raise ValueError(f'Unknown local case: {local}')
    for cap in (1, 2):
        problem = pair_problem(cap)
        # Cash can move only 0.1% in either direction. A single ticket requires 2%.
        cash = problem.cash
        room = max(problem.upper[cash] - problem.current[cash],
                   problem.current[cash] - problem.lower[cash])
        assert room < problem.rules.minimum_ticket
        solved = wrapper_ranked_execution(problem)
        audit = audit_execution(problem, solved.weights)
        if not audit["passed"]:
            raise RuntimeError(f"Portfolio failed the execution audit: {audit}")
        assert audit["tickets"] == (0 if cap == 1 else 2)
        expected = problem.current if cap == 1 else problem.target
        # Check accuracy against the analytic solution separately from the audit.
        np.testing.assert_allclose(solved.weights, expected, atol=1e-6, rtol=0)
        print(f"\nRanked K={cap} (weights in % of NAV)")
        print(pd.DataFrame({
            "current": problem.current, "model": problem.target,
            "final": solved.weights, "trade": solved.weights - problem.current,
        }, index=problem.names).mul(100).round(4).to_string())
        print(f"Audit passed. Tickets used {audit['tickets']}, "
              f"gross noncash turnover {audit['gross_noncash_turnover']:.2%}")
    print("With two tickets the sale can fund the purchase. Cash finishes at 5%.")


if __name__ == '__main__':
    run_local(local=Locals.COORDINATED_TRADES)
