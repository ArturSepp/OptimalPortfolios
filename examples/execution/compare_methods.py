"""Compare execution searches on one immutable prepared CORRIDOR domain.

Run: python -m examples.execution.compare_methods
All engines: python -m examples.execution.compare_methods --native
Costs: python -m examples.execution.compare_methods --native --cost 0.0005
Default runs Ranked only and explicitly marks Exact/Kernel as not requested.
"""

from enum import Enum
import sys
import argparse
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter

import pandas as pd

from optimalportfolios.execution import (
    KernelConfig, RankedConfig, wrapper_exact_execution, wrapper_kernel_execution,
    wrapper_ranked_execution,
)
from examples.execution.portfolio_problem import portfolio_problem
from examples.execution.trade_list import delivery_row, trade_table


def native_evidence(method, solved):
    """Expose native failure and candidate evidence without certifying optimality.

    An audited prepared incumbent is a valid portfolio but does not prove that
    a native solve ran. Kernel's bounds apply only to its restricted subproblems.
    """
    info = solved.diagnostics
    if method == "Exact":
        records = [info]
        stages = "full corridor domain"
    else:
        subproblems = info.get("subproblems", [])
        records = [stage.get("native", stage) for stage in subproblems]
        stages = f"{info.get('completed_buckets', 0)}/{info.get('total_buckets', 0)} buckets"
    statuses = [str(record.get("native_status", "error")) for record in records]
    errors = [str(record["error"]) for record in records if record.get("error")]
    witness = any(
        event.get("audit", {}).get("passed", False)
        and event.get("source", "").startswith("native")
        for event in info.get("incumbent_events", [])
    )
    bad = {"solver_error", "solver_unavailable", "not_run", "preparation_deadline", "error"}
    usable = (bool(records) and witness and not errors and not bad.intersection(statuses)
              and not any(record.get("callback_errors") for record in records)
              and (info.get("native_bound_check") or {}).get("consistent_with_delivery")
              is not False)
    return dict(native_candidate=witness, native_status=";".join(statuses),
                native_usable=usable, stages=stages, errors=";".join(errors))


class Locals(Enum):
    """Identify the example accepted by run_local."""
    COMPARE_METHODS = 1


def _cli_options():
    """Parse time and ticket limits, trading costs and the native solver flag."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="require licensed Exact and Kernel")
    parser.add_argument("--seconds", type=float, default=10., help="search allowance per method")
    parser.add_argument("--tickets", type=int, default=3, help="total noncash ticket cap")
    parser.add_argument("--cost", type=float, default=0.,
                        help="annual variance per unit traded NAV")
    return parser.parse_args()


def run_local(local: Locals, *, native=False, seconds=10., tickets=3, cost=0.):
    """Print matched objectives, trades and native evidence; fail incomplete native runs."""
    if local is not Locals.COMPARE_METHODS:
        raise ValueError(f'Unknown local case: {local}')
    if __name__ == '__main__' and len(sys.argv) > 1:
        args = _cli_options()
        native = args.native
        seconds = args.seconds
        tickets = args.tickets
        cost = args.cost
    problem = portfolio_problem(ticket_cap=tickets, cost=cost)
    print(f"Total ticket cap {tickets}, cost per unit traded NAV {cost:g}")
    methods = [("Ranked", lambda: wrapper_ranked_execution(
        problem, RankedConfig(time_limit_s=seconds)))]
    if native:
        methods += [
            ("Exact", lambda: wrapper_exact_execution(
                problem, "CORRIDOR", time_limit_s=seconds, threads=1, gap_rel=1e-4)),
            # Deliberately small teaching kernel exposes buckets on this small universe.
            # Library defaults are minimum_kernel=24 and kernel_per_ticket=2.
            ("Kernel", lambda: wrapper_kernel_execution(
                problem, KernelConfig(time_limit_s=seconds,
                                      minimum_kernel=2, kernel_per_ticket=1))),
        ]
    for package in ("optimalportfolios", "cvxpy", "mosek"):
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package}: not installed")
    print("Same current/base/target, covariance, costs, bounds, groups, ticket rules and audit.")
    print("No cross-method warm starts. One native thread; elapsed times are descriptive only.")
    rows, incomplete = [], []
    for method, solve in methods:
        started = perf_counter()
        solved = solve()
        rows.append(delivery_row(method, problem, solved, perf_counter() - started))
        print(f"\n{method}\n{trade_table(problem, solved).round(4).to_string()}")
        if method != "Ranked":
            evidence = native_evidence(method, solved)
            print(evidence)
            if not evidence["native_usable"]:
                incomplete.append(method)
    print("\n" + pd.DataFrame(rows).to_string(index=False, float_format="%.6g"))
    if not native:
        print("Exact: NOT RUN. Kernel: NOT RUN. Use --native with MOSEK and a valid licence.")
    print("Objective includes twice the cost term; annual TE excludes cost. Lower is better.")
    print("No optimality claim: Exact's time limit and Kernel's restricted bounds matter.")
    if incomplete:
        raise RuntimeError(f"Native comparison incomplete: {incomplete}; inspect evidence above")


if __name__ == '__main__':
    run_local(local=Locals.COMPARE_METHODS)
