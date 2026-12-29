"""Compare executions of one book without a position cap and under tighter caps.

Run: python -m examples.execution.position_cap
All engines: python -m examples.execution.position_cap --native
Other caps: python -m examples.execution.position_cap --caps 7 6
Default runs Ranked only and explicitly marks Exact/Kernel as not requested.

The book holds seven names and the model adds an eighth, Infrastructure. Without a
cap the entry is bought. A cap of eight does not bind. Seven forces a swap, because
the entry needs an exit. Six forces an exit without the entry. Five passes the
capacity check, but no funded portfolio exists, so no engine delivers. Three fails
the capacity check, so the production functions would raise before any solve.
"""

from enum import Enum
import sys
import argparse
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import numpy as np
import pandas as pd

from optimalportfolios.execution import (
    ExecutionProblem, ExecutionRules, KernelConfig, RankedConfig, apply_position_cap,
    audit_execution, wrapper_exact_execution, wrapper_kernel_execution, wrapper_ranked_execution,
)
from examples.execution.compare_methods import native_evidence

NAMES = ("Equity_US", "Equity_EU", "Equity_EM", "Bond_Gov", "Bond_Credit", "Gold",
         "Small_Cap", "Infrastructure", "Cash")
CAPS = (8, 7, 6, 5, 3)


def correlated_covariance():
    """Return an annual covariance in which equities, Infrastructure included, co-move."""
    volatility = np.array([.16, .17, .22, .05, .07, .15, .21, .14, 0.])
    correlation = np.eye(len(NAMES))
    equities, bonds = [0, 1, 2, 6, 7], [3, 4]
    for i in equities:
        for j in equities:
            correlation[i, j] = 1. if i == j else .7
        for j in bonds:
            correlation[i, j] = correlation[j, i] = .1
    correlation[3, 4] = correlation[4, 3] = .6
    for i in range(8):
        if i != 5:
            correlation[i, 5] = correlation[5, i] = .05
    return np.outer(volatility, volatility) * correlation


def capped_book(ticket_cap=3):
    """Build a prepared CORRIDOR problem holding seven names whose model adds an eighth.

    Current holdings satisfy the hard domain, so base equals current. Corridors run
    between current and target. Only Equity_US, Bond_Gov and Infrastructure may be
    bought, and settlement cash may move between 3% and 9% of NAV.
    """
    current = np.array([.25, .15, .10, .20, .12, .08, .05, 0., .05])
    target = np.array([.26, .13, .09, .21, .12, .06, .02, .06, .05])
    full_lower = np.array([0.] * 8 + [.03])
    full_upper = np.array([.40] * 8 + [.09])
    lower, upper = np.minimum(current, target), np.maximum(current, target)
    lower[-1], upper[-1] = full_lower[-1], full_upper[-1]
    count = len(NAMES)
    problem = ExecutionProblem(
        names=NAMES, cash=8, current=current, base=current, target=target,
        lower=lower, upper=upper, full_lower=full_lower, full_upper=full_upper,
        groups=np.zeros((0, count)), group_lower=np.zeros(0), group_upper=np.zeros(0),
        mandatory=np.zeros(count, dtype=bool), categories=("",) * count,
        eligible=np.ones(count, dtype=bool), frozen=np.zeros(count, dtype=bool),
        rules=ExecutionRules(minimum_ticket=.01, holding_floor=.01, ticket_cap=ticket_cap),
        covariance=correlated_covariance(),
        provenance={"source": "deterministic synthetic teaching inputs"},
    )
    assert audit_execution(problem, problem.base)["passed"]
    return problem


def capacity(record):
    """Restate the production check: unreachable when n - P > X_m + min(B, X_o)."""
    tickets, optional = record["optional_tickets"], record["optional_zero_states"]
    exits = record["mandatory_zero_states"] + (
        optional if tickets is None else min(tickets, optional))
    return record["holdings"] - record["cap"], exits


def delivery_row(method, cap, problem, solved, seconds):
    """Audit a delivery independently and describe holdings, entries and exits."""
    row = dict(cap="none" if cap is None else cap, method=method, status=solved.status,
               delivered=solved.weights is not None, holdings=None, entries="", exits="",
               tickets=None, annual_te_bp=None, objective=None, elapsed_s=seconds)
    if solved.weights is None:
        return row
    weights = np.asarray(solved.weights)
    audit = audit_execution(problem, weights)
    if not audit["passed"]:
        raise RuntimeError(f"{method} delivered no valid portfolio: {audit}")
    zero = problem.rules.zero_tolerance
    noncash = np.arange(len(weights)) != problem.cash
    before, after = noncash & (problem.current > zero), noncash & (weights > zero)
    row.update(
        holdings=audit["holdings"], tickets=audit["tickets"],
        entries=",".join(problem.names[i] for i in np.flatnonzero(after & ~before)),
        exits=",".join(problem.names[i] for i in np.flatnonzero(before & ~after)),
        annual_te_bp=solved.diagnostics["annual_te_bp"],
        objective=solved.diagnostics["scored_objective"],
    )
    return row


def native_check(method, solved):
    """Require a native solve that ran; a delivery must also carry a native witness."""
    evidence = native_evidence(method, solved)
    if solved.weights is not None:
        return evidence["native_usable"], evidence
    statuses = [s for s in evidence["native_status"].split(";") if s]
    bad = {"solver_error", "solver_unavailable", "not_run", "preparation_deadline", "error"}
    return bool(statuses) and not bad.intersection(statuses) and not evidence["errors"], evidence


class Locals(Enum):
    """Identify the example accepted by run_local."""
    POSITION_CAP = 1


def _cli_options():
    """Parse solver limits and the native solver flag for the position cap example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="require licensed Exact and Kernel")
    parser.add_argument("--seconds", type=float, default=10., help="search allowance per method")
    parser.add_argument("--tickets", type=int, default=3, help="total noncash ticket cap")
    parser.add_argument("--caps", type=int, nargs="+", default=list(CAPS),
                        help="caps to compare with the uncapped run")
    return parser.parse_args()


def run_local(local: Locals, *, native=False, seconds=10., tickets=3, caps=CAPS):
    """Print each cap's deliveries and final weights; fail incomplete native runs."""
    if local is not Locals.POSITION_CAP:
        raise ValueError(f'Unknown local case: {local}')
    if __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_options()
        native = args.native
        seconds = args.seconds
        tickets = args.tickets
        caps = args.caps
    book = capped_book(ticket_cap=tickets)
    print(f"Seven holdings; the model adds Infrastructure. Total ticket cap {tickets}, "
          f"minimum ticket 1%, holding floor 1%, cash between 3% and 9%.")
    for package in ("optimalportfolios", "cvxpy", "mosek"):
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package}: not installed")
    print("Each cap is applied to the same prepared problem with apply_position_cap.")

    rows, weights, incomplete = [], {}, []
    for cap in [None, *caps]:
        problem = book if cap is None else apply_position_cap(book, cap)
        if cap is not None:
            record = problem.provenance["position_cap"]
            excess, exits = capacity(record)
            held = record["holdings"]
            if excess > exits:
                print(f"Cap {cap}: unreachable, n - P = {excess} > X_m + min(B, X_o) = {exits}. "
                      "The production functions raise before any solve, so none runs here.")
                continue
            print(f"Cap {cap}: the base holds {held}, so {max(excess, 0)} exit(s) needed and "
                  f"at most {exits} possible; exits opened for {len(record['opened'])} names.")
        methods = [("Ranked", lambda: wrapper_ranked_execution(
            problem, RankedConfig(time_limit_s=seconds)))]
        if native:
            methods += [
                ("Exact", lambda: wrapper_exact_execution(
                    problem, "CORRIDOR", time_limit_s=seconds, threads=1, gap_rel=1e-4)),
                # Deliberately small teaching kernel, as in compare_methods.
                ("Kernel", lambda: wrapper_kernel_execution(
                    problem, KernelConfig(time_limit_s=seconds,
                                          minimum_kernel=2, kernel_per_ticket=1))),
            ]
        for method, solve in methods:
            started = perf_counter()
            solved = solve()
            rows.append(delivery_row(method, cap, problem, solved, perf_counter() - started))
            if method != "Ranked":
                usable, evidence = native_check(method, solved)
                if not usable:
                    print(f"{method}: {evidence}")
                    incomplete.append(f"{method} cap {cap}")
            label = "none" if cap is None else str(cap)
            if solved.weights is not None and (method == "Exact" or label not in weights):
                weights[label] = np.asarray(solved.weights)

    summary = pd.DataFrame(rows)
    print("\n" + summary.to_string(index=False, float_format="%.6g", na_rep="-"))
    source = "Exact where it delivered, otherwise Ranked" if native else "Ranked"
    columns = {"current": book.current, "target": book.target, **weights}
    table = pd.DataFrame(columns, index=book.names).mul(100)
    noncash = np.arange(len(book.names)) != book.cash
    held = {label: int(np.sum(noncash & (column > book.rules.zero_tolerance)))
            for label, column in columns.items()}
    print(f"\nFinal weights (% of NAV) by cap, from {source}")
    print(table.round(2).to_string())
    print("Holdings: " + ", ".join(f"{label} {count}" for label, count in held.items()))
    if not native:
        print("Exact: NOT RUN. Kernel: NOT RUN. Use --native with MOSEK and a valid licence.")
    print("A cap counts noncash names above zero_tolerance. Annual TE is against the target.")
    print("Production sets ExecutionPolicyConfig.position_cap; build_execution_target then also "
          "leaves model entries optional.")
    if incomplete:
        raise RuntimeError(f"Native comparison incomplete: {incomplete}; inspect evidence above")


if __name__ == '__main__':
    run_local(local=Locals.POSITION_CAP)
