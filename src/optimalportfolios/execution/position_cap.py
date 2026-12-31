"""Limit the number of noncash holdings after common preparation.

apply_position_cap uses zero states in the NAV weight intervals to identify
possible exits. Mandatory exits use reserved tickets and optional exits use
the remaining allowance. The cap does not turn excess holdings into compulsory
repairs or change the prepared base.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .domain import compile_states, held_state
from .lifecycle import ExecutionPolicyConfig
from .types import ExecutionProblem, checked_position_cap

ENCODING = 'zero_lower_bound_with_corridor_floor'


def apply_position_cap(problem: ExecutionProblem, cap: int) -> ExecutionProblem:
    """Return a prepared CORRIDOR problem whose noncash holdings are capped.

    Each optional noncash name that the prepared base holds, with a hard lower
    bound of zero, may also be sold to zero: its admissible set becomes its
    corridor and the point zero. Sales strictly between zero and the lower end
    of the corridor stay excluded. The encoding sets the corridor lower bound to
    zero and raises the name's holding floor to the lower end of its corridor,
    so the compiler emits the point zero for it. Mandatory, frozen and
    ineligible names keep their intervals. A base above the cap is admissible.

    Under the cap the compiler also gives every noncash interval that contains
    zero and positive weights a separate zero state, so the count of holdings in
    the model is exact at zero: a name sold to zero leaves the count, and the
    count never falls below the audited count.

    The cap changes the domain even when it does not bind: the opened exits
    become admissible. Model entries are optional only if the lifecycle table
    was built with a cap (see ``build_execution_target``).

    Args:
        problem: Prepared problem without a position cap.
        cap: Positive integer bound on the noncash names held after the trade.

    Returns:
        The capped problem. ``provenance['position_cap']`` records the encoding,
        the opened names and the numbers of the production capacity check:
        ``holdings`` (n, noncash names held by the base), ``cap`` (P),
        ``optional_tickets`` (B, ``None`` when unlimited), ``zero_states`` (X,
        held names with a state at zero), split by the mandatory flag into
        ``mandatory_zero_states`` (X_m) and ``optional_zero_states`` (X_o), and
        ``zero_containing_intervals`` (noncash names with an interval containing
        zero and positive weights, each of which also has a separate zero state).
    """
    cap = checked_position_cap(cap)
    if cap is None:
        raise ValueError('Position cap must be a positive integer')
    rules = problem.rules
    if rules.position_cap is not None:
        raise ValueError('Problem already carries a position cap')
    zero = rules.zero_tolerance
    count = len(problem.names)
    floor = np.array(np.broadcast_to(rules.holding_floor, (count,)), dtype=float)
    lower = problem.lower.copy()
    opened = []
    for i in range(count):
        if (i == problem.cash or problem.mandatory[i] or problem.frozen[i]
                or not problem.eligible[i] or problem.base[i] <= zero
                or problem.full_lower[i] != 0. or lower[i] <= 0.):
            continue
        floor[i] = max(floor[i], lower[i])
        lower[i] = 0.
        opened.append(problem.names[i])
    capped = replace(problem, lower=lower,
                     rules=replace(rules, holding_floor=floor, position_cap=cap))
    states = compile_states(capped)
    noncash = [i for i in range(count) if i != problem.cash]
    held = [i for i in noncash if problem.base[i] > zero]
    if rules.discretionary_allowance is not None:
        tickets = rules.discretionary_allowance
    elif rules.ticket_cap is not None:
        tickets = max(0, rules.ticket_cap - problem.mandatory_count)
    else:
        tickets = None
    exits = [i for i in held if any(not held_state(s, zero) for s in states[i])]
    mandatory = sum(bool(problem.mandatory[i]) for i in exits)
    record = dict(
        cap=cap, encoding=ENCODING, opened=opened, holdings=len(held),
        optional_tickets=tickets, zero_states=len(exits),
        mandatory_zero_states=mandatory, optional_zero_states=len(exits) - mandatory,
        zero_containing_intervals=sum(
            any(s.lower <= zero < s.upper for s in states[i]) for i in noncash),
    )
    return replace(capped, provenance=dict(problem.provenance, position_cap=record))


def _cap_production_problem(
    problem: ExecutionProblem, config: ExecutionPolicyConfig, diagnostics: dict[str, object],
) -> ExecutionProblem:
    """Apply a configured cap and fail closed, before any solve, if it is unreachable.

    With n holdings, cap P, B optional tickets and held names with a zero state,
    X_m mandatory and X_o optional, the base cannot reach the cap when
    n - P > X_m + min(B, X_o). A mandatory exit uses its reserved ticket; with
    unlimited tickets the bound is X_m + X_o.
    """
    cap = getattr(config, 'position_cap', None)
    if cap is None:
        return problem
    capped = apply_position_cap(problem, cap)
    record = {key: list(value) if isinstance(value, tuple) else value
              for key, value in capped.provenance['position_cap'].items()}
    diagnostics['position_cap'] = record
    n, tickets = record['holdings'], record['optional_tickets']
    mandatory, optional = record['mandatory_zero_states'], record['optional_zero_states']
    exits = mandatory + (optional if tickets is None else min(tickets, optional))
    if n - cap > exits:
        raise RuntimeError(
            f'Position cap unreachable before any solve: n={n} holdings, P={cap} cap, '
            f'B={tickets} optional tickets, X_m={mandatory} mandatory and X_o={optional} '
            'optional held names with a zero state')
    return capped
