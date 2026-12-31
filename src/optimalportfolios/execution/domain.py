"""Compile trade states and audit delivered weights against the original execution rules.

compile_states builds closed intervals in fractions of NAV for CORRIDOR or FULL.
audit_execution checks actual movements from current holdings, ticket counts and
group exposures in original units. The engines select and size the trades.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .types import ExecutionProblem, ExecutionResult


@dataclass(frozen=True, order=True)
class TradeState:
    """One closed endpoint interval and its instrument ticket classification."""

    lower: float
    upper: float
    ticket: bool


def held_state(state: TradeState, zero_tolerance: float) -> bool:
    """Label a state held when its upper endpoint exceeds the zero convention.

    The label is exact for the point zero. An interval containing zero and
    positive weights is labelled held, so a count of labels never falls below
    the audited count of holdings. Under a position cap the compiler gives each
    such interval a separate zero state, so a sale to zero leaves the count.
    """
    return state.upper > zero_tolerance


def domain_bounds(
    problem: ExecutionProblem, formulation: str = "CORRIDOR",
) -> tuple[np.ndarray, np.ndarray]:
    """Select an explicitly supplied domain, without deriving or widening corridors."""
    if formulation == "CORRIDOR":
        return problem.lower, problem.upper
    if formulation == "FULL":
        return problem.full_lower, problem.full_upper
    raise ValueError("Formulation must be FULL or CORRIDOR")


def floor_intervals(lower: float, upper: float, floor: float) -> list[tuple[float, float]]:
    """Intersect a closed long-only interval with zero or a valid held position."""
    if lower > upper:
        return []
    if floor == 0:
        return [(lower, upper)]
    result = [(0.0, 0.0)] if lower <= 0 <= upper else []
    if max(lower, floor) <= upper:
        result.append((max(lower, floor), upper))
    return result


def compile_states(
    problem: ExecutionProblem, formulation: str = "CORRIDOR"
) -> tuple[tuple[TradeState, ...], ...]:
    """Return mutually exclusive endpoint intervals, counting instruments once.

    Under a position cap each noncash interval that contains zero and positive
    weights is accompanied by the point zero as a state of its own, with the
    interval's ticket label. The interval stays; the two share the endpoint zero.
    """
    lower, upper = domain_bounds(problem, formulation)
    floor = np.broadcast_to(problem.rules.holding_floor, problem.current.shape)
    exempt = np.broadcast_to(problem.rules.exemption_mask, problem.current.shape)
    states = []
    for i, current in enumerate(problem.current):
        lo, hi = lower[i], upper[i]
        if i == problem.cash:
            states.append((TradeState(lo, hi, False),))
            continue
        branches = []
        base = problem.base[i]
        if (not problem.mandatory[i] and lo <= base <= hi
                and (base <= problem.rules.zero_tolerance or base >= floor[i])):
            branches.append(TradeState(base, base, False))
        if exempt[i]:
            intervals = [(lo, hi)]
        else:
            delta = problem.rules.minimum_ticket
            intervals = [(lo, min(hi, current - delta)), (max(lo, current + delta), hi)]
        for left, right in intervals:
            branches.extend(
                TradeState(a, b, True) for a, b in floor_intervals(left, right, floor[i])
            )
        if problem.trade_cost is not None and problem.trade_cost[i] > 0:
            branches = _cost_states(branches, current)
        if problem.rules.position_cap is not None:
            branches = _zero_states(branches, problem.rules.zero_tolerance)
        states.append(tuple(sorted(set(branches))))
    return tuple(states)


def _zero_states(branches: list[TradeState], zero_tolerance: float) -> list[TradeState]:
    """Add the point zero of each interval that contains zero and positive weights."""
    return branches + [TradeState(max(state.lower, 0.), max(state.lower, 0.), state.ticket)
                       for state in branches if state.lower <= zero_tolerance < state.upper]


def _cost_states(branches: list[TradeState], current: float) -> list[TradeState]:
    """Split crossing intervals without changing endpoints or instrument ticket labels."""
    split = []
    for state in branches:
        if state.lower < current < state.upper:
            split.extend((TradeState(state.lower, current, state.ticket),
                          TradeState(current, state.upper, state.ticket)))
        else:
            split.append(state)
    return split


def audit_execution(
    problem: ExecutionProblem, weights: np.ndarray, formulation: str = "CORRIDOR"
) -> dict:
    """Check original bounds, fractional groups, funding, floors and c-relative tickets.

    This audit intentionally does not consult compiled states or native statuses.

    References:
        Sepp, A. (18 November 2026). Replication bundle for Execution-Constrained Portfolio
        Rebalancing: Trading Costs and Coordinated Trades. Zenodo. DOI 10.5281/zenodo.24354159.
        Exact, Ranked and Kernel execution.
    """
    w = np.asarray(weights, dtype=float)
    if w.shape != problem.current.shape or not np.isfinite(w).all():
        return dict(passed=False, violations=["invalid_weights"])
    lo, hi = domain_bounds(problem, formulation)
    rules = problem.rules
    noncash = np.arange(len(w)) != problem.cash
    exempt = np.broadcast_to(rules.exemption_mask, w.shape)
    floor = np.broadcast_to(rules.holding_floor, w.shape)
    delta = np.abs(w - problem.current)
    traded = noncash & (delta > rules.zero_tolerance)
    optional = traded & ~problem.mandatory
    held = noncash & (w > rules.zero_tolerance)
    residuals = dict(
        bounds=max(0.0, float(np.max(lo - w)), float(np.max(w - hi))),
        groups=max(
            0.0,
            float(np.max(problem.group_lower - problem.groups @ w, initial=0)),
            float(np.max(problem.groups @ w - problem.group_upper, initial=0)),
        ),
        funding=max(0., (problem.investment if problem.minimum_investment is None
                         else problem.minimum_investment) - float(w.sum()),
                    float(w.sum()) - problem.investment),
    )
    violations = [key for key, val in residuals.items() if val > rules.audit_tolerance]
    if np.any(noncash & (w > rules.zero_tolerance) & (w < floor - rules.audit_tolerance)):
        violations.append("holding_floor")
    if np.any(traded & ~exempt & (delta < rules.minimum_ticket - rules.audit_tolerance)):
        violations.append("minimum_ticket")
    if rules.ticket_cap is not None and np.sum(traded) > rules.ticket_cap:
        violations.append("total_ticket_cap")
    if (
        rules.discretionary_allowance is not None
        and np.sum(optional) > rules.discretionary_allowance
    ):
        violations.append("discretionary_allowance")
    if rules.position_cap is not None and np.sum(held) > rules.position_cap:
        violations.append("position_cap")
    return dict(
        passed=not violations,
        violations=violations,
        residuals=residuals,
        holdings=int(held.sum()),
        tickets=int(traded.sum()),
        mandatory_tickets=int((traded & problem.mandatory).sum()),
        discretionary_tickets=int(optional.sum()),
        subminimum_exempt_tickets=int((traded & exempt & (delta < rules.minimum_ticket)).sum()),
        gross_noncash_turnover=float(delta[noncash].sum()),
        category_tickets={
            category: int(sum(traded[i] for i, c in enumerate(problem.categories) if c == category))
            for category in sorted(set(problem.categories))
            if category
        },
    )


# QIS RiskModel supplies reporting analytics, but cannot define the solver's
# conditional quadratic objective or the independent original-space return gate.
def variance(problem: ExecutionProblem, weights: np.ndarray) -> float:
    """Evaluate pure tracking variance in unchanged annual covariance units."""
    active = np.asarray(weights) - problem.target
    return float(active @ problem.matvec(active))


def score_terms(problem: ExecutionProblem, weights: np.ndarray) -> tuple[float, float]:
    """Return the signed weight contribution and proportional cost at original holdings."""
    movement = np.asarray(weights) - problem.current
    score = 0.0 if problem.weight_score is None else float(problem.weight_score @ movement)
    cost = 0.0 if problem.trade_cost is None else float(problem.trade_cost @ np.abs(movement))
    return score, cost


def objective(problem: ExecutionProblem, weights: np.ndarray) -> float:
    """Evaluate F = tracking variance - 2 score + 2 proportional cost."""
    value = variance(problem, weights)
    if problem.weight_score is None and problem.trade_cost is None:
        return value
    score, cost = score_terms(problem, weights)
    return value - 2 * score + 2 * cost


def state_side(state: TradeState, current: float) -> float:
    """Return the side of a sign-consistent interval relative to original holdings."""
    if state.lower == state.upper == current:
        return 0.0
    if state.lower >= current:
        return 1.0
    if state.upper <= current:
        return -1.0
    raise ValueError("A cost-bearing state crosses original holdings")


def result(
    problem: ExecutionProblem, weights: np.ndarray | None, status: str,
    diagnostics: dict[str, object], formulation: str = "CORRIDOR",
) -> ExecutionResult:
    """Construct delivery only through the common independent audit."""
    audit = audit_execution(problem, weights, formulation) if weights is not None else None
    if audit is not None and not audit["passed"]:
        raise ValueError("Refusing an unaudited execution result")
    value = None if weights is None else variance(problem, weights)
    score, cost = (None, None) if weights is None else score_terms(problem, weights)
    states = compile_states(problem, formulation)
    candidates = sum(
        any(s.ticket for s in row)
        for i, row in enumerate(states)
        if i != problem.cash and not problem.mandatory[i]
    )
    details = dict(
        diagnostics,
        audit=audit,
        variance=value,
        weight_score_value=score,
        trade_cost_value=cost,
        scored_objective=None if value is None else value - 2 * score + 2 * cost,
        annual_te_bp=None if value is None else 1e4 * np.sqrt(max(0.0, value)),
        M=problem.mandatory_count,
        K=problem.rules.ticket_cap,
        b=problem.rules.discretionary_allowance,
        P=problem.rules.position_cap,
        candidate_instruments=candidates,
        group_feasibility=dict(
            native_policy="original_limits_plus_audit_tolerance",
            tolerance=problem.rules.audit_tolerance,
            audit_limits="original",
        ),
        cap_convention=(
            "mandatory_adjusted"
            if problem.rules.discretionary_allowance is not None
            else "total_or_unlimited"
        ),
        exemption_hash=problem.exemption_hash,
        preparation_seconds=problem.preparation_seconds,
        turnover_convention="gross noncash absolute weights minus original current",
        cap_utilisation=(
            None
            if audit is None or not problem.rules.ticket_cap
            else audit["tickets"] / problem.rules.ticket_cap
        ),
    )
    return ExecutionResult(weights, status, details)
