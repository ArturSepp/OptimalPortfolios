"""Production solver validation, covariance telemetry, and run diagnostics.

Motivation
----------
Every CVXPY solver in ``optimalportfolios`` (max_sharpe, quadratic, the two
SAA solvers, the two TAA tracking-error solvers, maximise_alpha_with_target_yield)
shares the same two gaps:

1. The covariance is passed through ``cvx.psd_wrap`` — which *asserts* PSD to
   CVXPY rather than enforcing it, and in doing so also suppresses CVXPY's DCP
   convexity check (``problem.is_dcp()`` returns True even for an indefinite Σ).
2. The only post-solve check is ``if optimal_weights is None``. ``problem.status``
   is never inspected, and the returned ``w.value`` is never tested for
   feasibility. A solver that terminates ``optimal_inaccurate`` /
   ``*_inaccurate`` on an ill-conditioned KKT system returns a *populated but
   grossly infeasible* iterate (e.g. ``sum(w) ~ 1.5e6``), which the
   ``is None`` check happily accepts. ``weights[np.isinf]=0`` does not help —
   the bad iterate is finite.

This is exactly the GROWM (tre=100, turnover=0.2) blow-up: a near-collinear
private-asset block (two proxies at corr 1.00) made Σ rank-deficient
(cond ~5e12); CLARABEL returned a non-optimal iterate summing to 1.5e6; the
``is None`` check accepted it; one 2021 quarter then poisoned every
second-moment backtest statistic.

The failure cannot be reliably pre-empted by provoking the solver (modern
CLARABEL stays feasible even at cond ~6e14 on small problems) nor by checking
convexity (psd_wrap defeats the DCP check). The robust defence is to validate
the *output* unconditionally, on every solve. ``validate_solution`` checks the
weight vector plus every applicable hard policy constraint and returns an
``OptimizationOutcome`` carrying the aligned constraints, residuals, fallback
state, and covariance factorization used by the solver.

``check_covar_conditioning`` is a *diagnostic-only* early warning: it logs when
Σ is near-singular or indefinite (which is what would have flagged 2021-04
before the solve) and never modifies the matrix — its thresholds are logging
knobs, not optimisation parameters, so they introduce no estimation/objective
parameter and cannot change any result. ``validate_solver_inputs`` reuses the
wrapper's factorization telemetry, while ``RunDiagnostics`` aggregates solver
outcomes, relaxations, dropped zero-loading groups, input-contract findings,
and captured warnings for persistent logs and workbook reporting.

Weights and constraint exposures are dimensionless; covariance matrices remain in the caller's
variance units, and this module neither resamples nor annualises inputs. Main entry points are
``validate_solution``, ``validate_solver_inputs``, ``check_covar_conditioning``, and
``RunDiagnostics``. Boundary: objective construction and covariance estimation belong to their
solver and estimator modules, not here.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from optimalportfolios.optimization.constraints import (
    Constraints,
    DroppedGroupRecord,
    RelaxationRecord,
)
from optimalportfolios.optimization.constraints.analytics import (
    ConstraintResidual,
    _budget_box_residuals,
    _exposure_facts,
    _group_allocation_residuals,
    _iter_finite_group_bounds,
    _optional_series_to_array,
    _resolve_asset_index,
    _static_reachability_findings,
    evaluate_constraint_residuals,
)
from optimalportfolios.optimization.covar_factorization import CovarianceFactorization

logger = logging.getLogger(__name__)


# CVXPY status strings. Anything not in OK / INACCURATE is treated as a hard
# failure (this includes None and any unknown/solver-specific string).
_STATUS_OPTIMAL = "optimal"
_STATUS_INACCURATE = {"optimal_inaccurate"}


def _compute_fallback(constraints: Constraints, tickers: Sequence[str],
                      n: int) -> Tuple[np.ndarray, str]:
    """Pick a guaranteed-finite fallback weight vector.

    Order: drifted ``weights_0`` → ``benchmark_weights`` → zeros. Each candidate
    is accepted only if finite. Zeros are the terminal fallback and do not skip
    the rebalance: the rolling loops (e.g. ``rolling_quadratic_optimisation``
    and ``rolling_risk_budgeting``) store the all-zero vector as that date's
    weight row.

    Args:
        constraints: Aligned constraints carrying optional starting and
            benchmark weights.
        tickers: Asset order used to align candidate fallback Series.
        n: Required weight-vector length.

    Returns:
        Finite fallback weights and the selected source label.
    """
    w0 = _optional_series_to_array(getattr(constraints, "weights_0", None), tickers)
    if w0 is not None and w0.shape == (n,) and np.all(np.isfinite(w0)):
        return np.array(w0, dtype=float), "weights_0"
    bench = _optional_series_to_array(
        getattr(constraints, "benchmark_weights", None), tickers)
    if bench is not None and bench.shape == (n,) and np.all(np.isfinite(bench)):
        return np.array(bench, dtype=float), "benchmark_weights"
    return np.zeros(n), "zeros"

def _validate_weight_vector(w: np.ndarray, constraints: Constraints, n: int,
                            tickers: Sequence[str], budget_atol: float,
                            bound_atol: float) -> Tuple[bool, str]:
    """Solver-agnostic feasibility check on a weight vector → (ok, reason).

    Checks, in order: finiteness/shape, budget (full-investment or exposure
    band), long-only, per-asset max_weights, per-asset min_weights. Shared by
    the CVXPY, scipy and risk-budgeting validators so the accept/reject logic
    is identical across backends.

    Args:
        w: Candidate solver weights.
        constraints: Aligned portfolio constraints.
        n: Expected number of weights.
        tickers: Asset order for aligning Series-valued bounds.
        budget_atol: Absolute tolerance for total exposure.
        bound_atol: Absolute tolerance for long-only and box bounds.

    Returns:
        ``(is_valid, reason)``; reason is empty for a valid vector.
    """
    if w.shape != (n,) or not np.all(np.isfinite(w)):
        return False, (f"non-finite or wrong-shape weights (shape={w.shape}, "
                       f"n_nonfinite={int(np.sum(~np.isfinite(w)))})")
    residuals = _budget_box_residuals(w, constraints, tickers)
    exposure = residuals.exposure
    if abs(residuals.budget_residual) > budget_atol:
        if exposure.is_exact_equality:
            return False, (f"budget violated: sum(w)={residuals.sum_weights:.6g} "
                           f"vs target {exposure.maximum:.6g} "
                           f"(atol={budget_atol:g})")
        return False, (
            f"exposure band violated: sum(w)={residuals.sum_weights:.6g} not in "
            f"[{exposure.minimum:.6g}, {exposure.maximum:.6g}]")
    if getattr(constraints, "is_long_only", False):
        if residuals.long_only_violation > bound_atol:
            return False, (
                f"long-only violated: min(w)={residuals.minimum_weight:.6g}")
    if (residuals.maximum_overage is not None
            and residuals.maximum_overage > bound_atol):
        j = residuals.maximum_position
        return False, (
            f"max_weight violated by {residuals.maximum_overage:.6g} at index {j} "
            f"(w={w[j]:.6g}, cap={residuals.maximum_weights[j]:.6g})")
    if (residuals.minimum_difference is not None
            and residuals.minimum_difference < -bound_atol):
        j = residuals.minimum_position
        return False, (
            f"min_weight violated by {residuals.minimum_difference:.6g} at index {j} "
            f"(w={w[j]:.6g}, floor={residuals.minimum_weights[j]:.6g})")
    return True, ""


@dataclass(frozen=True)
class SolverDiagnostic:
    """Structured per-solve outcome, attached to the log record under
    ``extra={"solver_diag": ...}`` so handlers can aggregate the *data* of a
    solve rather than parse its message string.

    Attributes:
        context: caller label (e.g. ``"GROWM 2021-04-30"``).
        solver: solver name.
        status: solver status string (CVXPY) or ``None``.
        outcome: ``"accepted"``, ``"accepted_inaccurate"`` or ``"rejected"``.
        accepted: True iff the solver output itself was used (not a fallback).
        reason: rejection reason (empty when accepted).
        fallback_source: which fallback was returned on rejection
            (``"weights_0"`` / ``"benchmark_weights"`` / ``"zeros"``), else None.
        severity: the logging level the event was emitted at.
        n_assets: problem size.
        sum_w: sum of the solver weights, or NaN if missing / non-finite.
        budget_residual: signed distance of sum_w outside the budget band
            (0.0 inside it; NaN if missing / non-finite).
        max_box_violation: worst box / long-only breach magnitude (0.0 if none;
            NaN if missing / non-finite).
    """
    context: str
    solver: str
    status: Optional[str]
    outcome: str
    accepted: bool
    reason: str
    fallback_source: Optional[str]
    severity: int
    n_assets: int
    sum_w: float
    budget_residual: float
    max_box_violation: float


@dataclass(frozen=True)
class OptimizationOutcome:
    """Structured solver result suitable for production audit and reporting.

    ``weights`` is always the vector returned to the caller: the accepted
    solution or the documented fallback. ``accepted`` distinguishes the two.
    ``constraints`` and ``covar_factorization`` are the exact aligned objects
    used in the solve, allowing downstream compliance audits to reproduce its
    geometry without rebuilding state.
    """

    weights: np.ndarray
    accepted: bool
    solver: str
    status: Optional[str]
    context: str
    reason: str = ''
    fallback_source: Optional[str] = None
    constraint_residuals: Tuple[ConstraintResidual, ...] = ()
    covar_factorization: Optional[CovarianceFactorization] = None
    constraints: Optional[Constraints] = None
    _duals: Dict[Tuple[str, str, str], float] = field(
        default_factory=dict, init=False, compare=False, repr=False)

    @property
    def compliant(self) -> bool:
        """Whether every hard constraint residual passed at its tolerance."""
        return all(r.passed for r in self.constraint_residuals if r.hard)

    def residuals_frame(self) -> pd.DataFrame:
        """Return the constraint audit as a report-ready DataFrame."""
        columns = [
            'constraint_type', 'name', 'actual', 'lower', 'upper',
            'violation', 'tolerance', 'hard', 'passed',
        ]
        if not self.constraint_residuals:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([
            {column: getattr(residual, column) for column in columns}
            for residual in self.constraint_residuals
        ])

    def _capture_duals(self, rows) -> None:
        """Snapshot labelled scalar/vector multipliers without retaining CVXPY objects."""
        if not self.accepted:
            return
        for row in rows:
            label = getattr(row, '_op_bound', None)
            if label is None:
                continue
            kind, names, side, scale = label
            if names is None:
                names = _resolve_asset_index(self.constraints, len(self.weights))
            elif not isinstance(names, pd.Index):
                names = (names,)
            if kind == 'invested_allocation':
                scale *= self.weights.sum()
            values = np.asarray(row.dual_value, dtype=float).ravel()
            if values.size != len(names) or not np.isfinite(values).all():
                logger.warning('%s: unavailable %s %s dual', self.context, kind, side)
                continue
            self._duals.update({(kind, str(name), side): float(value * scale)
                                for name, value in zip(names, values)})

    def constraint_diagnostics_frame(self) -> pd.DataFrame:
        """Augment the original residuals with signed headroom and utility multipliers.

        Inequality prices refer to a unit relaxation in the displayed bound's
        units. Equalities have a separate signed RHS multiplier. Missing values
        mean no price was captured, not zero. The aggregate long-only check
        has no single price. Multipliers need not be unique for redundant rows.
        """
        frame = self.residuals_frame()
        frame['slack_lower'] = frame.actual - frame.lower.astype(float)
        frame['slack_upper'] = frame.upper.astype(float) - frame.actual
        for side in ('lower', 'upper', 'equality'):
            frame['dual_' + side] = [
                self._duals.get((r.constraint_type, r.name, side), np.nan)
                if side == 'equality' or getattr(r, side) is not None else np.nan
                for r in self.constraint_residuals
            ]
        return frame


_NAN_METRICS = {"sum_w": float("nan"), "budget_residual": float("nan"),
                "max_box_violation": float("nan")}


def _store_rolling_outcome(
        outcomes: Optional[Dict[pd.Timestamp, OptimizationOutcome]],
        date: pd.Timestamp,
        outcome: Optional[OptimizationOutcome],
        weights: pd.Series,
        columns: pd.Index,
) -> None:
    """Snapshot the delivered row, keeping the residuals and duals of the actual solve."""
    if outcomes is None or outcome is None:
        return
    target = weights.reindex(columns).fillna(0.0).to_numpy(copy=True)
    snapshot = replace(outcome, weights=target)
    # dataclasses.replace does not copy fields with init=False.
    snapshot._duals.update(outcome._duals)
    outcomes[pd.Timestamp(date)] = snapshot


def summarise_rolling_outcomes(
        outcomes: Dict[pd.Timestamp, OptimizationOutcome],
        weights: Optional[pd.DataFrame] = None,
        prices: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Summarise solver decisions and optional exposure to unavailable prices.

    Args:
        outcomes: Collector populated by a rolling optimiser, in solve order.
        weights: Optional date-by-asset targets in the original universe.
        prices: Optional observed prices. For each target use the last price row
            at or before its date, preserving missing quotes within that row.

    Returns:
        One row per solve, indexed by date. Acceptance describes the solver
        decision. Violation and compliance are missing without hard residuals.
        With both panels, weight_on_unpriced sums absolute target weights on
        assets without a finite quote. Dates outside the target table have no
        exposure measurement.
    """
    columns = ['accepted', 'solver', 'status', 'fallback_source', 'reason',
               'max_hard_violation', 'compliant']
    rows = []
    for result in outcomes.values():
        hard = [row for row in result.constraint_residuals if row.hard]
        rows.append((result.accepted, result.solver, result.status, result.fallback_source,
                     result.reason, max((row.violation for row in hard), default=np.nan),
                     result.compliant if hard else pd.NA))
    dates = pd.DatetimeIndex(list(outcomes), name='date')
    summary = pd.DataFrame(rows, index=dates, columns=columns)
    summary['compliant'] = summary['compliant'].astype('boolean')
    if weights is not None and prices is not None:
        observed = prices.loc[~prices.index.duplicated(keep='last')].sort_index()
        quotes = observed.reindex(columns=weights.columns).reindex(weights.index, method='ffill')
        unavailable = ~np.isfinite(quotes.to_numpy(dtype=float, na_value=np.nan))
        summary['weight_on_unpriced'] = weights.abs().where(unavailable, 0.).sum(axis=1)
    return summary


def _weight_metrics(w: Optional[np.ndarray], constraints: Constraints,
                    tickers: Sequence[str]) -> Dict[str, float]:
    """Raw (unthresholded) telemetry for the diagnostic: sum, budget residual,
    worst box / long-only breach. Independent of the accept/reject decision in
    ``_validate_weight_vector``. NaN when the weights are missing or non-finite.

    Args:
        w: Candidate weights, or None.
        constraints: Aligned budget and box constraints.
        tickers: Asset order for aligning Series-valued bounds.

    Returns:
        Sum, budget residual, and maximum box violation telemetry.
    """
    if w is None or w.shape != (len(tickers),) or not np.all(np.isfinite(w)):
        return dict(_NAN_METRICS)
    residuals = _budget_box_residuals(w, constraints, tickers)
    return {
        "sum_w": residuals.sum_weights,
        "budget_residual": residuals.budget_residual,
        "max_box_violation": residuals.max_box_violation,
    }


def _emit_diag(level: int, message: str, context: str, solver: str,
               status: Optional[str], outcome: str, accepted: bool, reason: str,
               fallback_source: Optional[str], w: Optional[np.ndarray],
               constraints: Constraints, tickers: Sequence[str], n: int) -> None:
    """Log a message with a structured ``SolverDiagnostic`` record.

    Args:
        level: Python logging severity.
        message: Human-readable diagnostic message.
        context: Rebalance or mandate label.
        solver: Solver/backend name.
        status: Raw solver status, if available.
        outcome: Normalized accepted/rejected category.
        accepted: Whether the solver weights were used.
        reason: Rejection or degradation explanation.
        fallback_source: Returned fallback label when rejected.
        w: Candidate solver weights.
        constraints: Aligned constraints used for telemetry.
        tickers: Asset order for Series alignment.
        n: Expected number of assets.

    The record is attached under ``extra={"solver_diag": ...}`` for
    ``SolverRejectionSummary``.
    """
    metrics = _weight_metrics(w, constraints, tickers)
    diag = SolverDiagnostic(
        context=context, solver=solver, status=status, outcome=outcome,
        accepted=accepted, reason=reason, fallback_source=fallback_source,
        severity=level, n_assets=n, sum_w=metrics["sum_w"],
        budget_residual=metrics["budget_residual"],
        max_box_violation=metrics["max_box_violation"])
    logger.log(level, message, extra={"solver_diag": diag})


def validate_solution(
    optimal_weights: Optional[np.ndarray],
    problem_status: Optional[str],
    constraints: Constraints,
    n: int,
    solver: str = "",
    context: str = "",
    budget_atol: float = 1e-4,
    bound_atol: float = 1e-6,
    accept_inaccurate: bool = True,
    covar: Optional[np.ndarray] = None,
    covar_factorization: Optional[CovarianceFactorization] = None,
    constraint_atol: float = 1e-4,
) -> OptimizationOutcome:
    """Validate a CVXPY solver result and return its structured outcome.

    Runs on every solve. Rejects a result that (a) is missing, (b) has a hard
    failure status, (c) is non-finite, (d) violates the budget, or (e) violates
    the box / long-only bounds — and on rejection returns the
    ``_compute_fallback`` vector (drifted weights_0 → benchmark → zeros) instead
    of the bad iterate. An ``optimal_inaccurate`` result is accepted *iff* it
    still passes the feasibility checks (and ``accept_inaccurate`` is True),
    with a warning; otherwise it is rejected like a hard failure.

    All rejections and degraded acceptances are logged via ``logger`` (a single
    channel — no ``warnings.warn``) with the solver, status, ``context`` (pass the
    rebalance date / mandate), and the offending magnitudes. Severity is
    graded: a solver that honestly reports no solution (None / infeasible /
    unbounded) logs at WARNING (a benign fallback to prior weights), whereas a
    result the solver calls optimal/inaccurate but which violates the budget or
    box bounds — the numerical blow-up case — logs at ERROR. Configure handlers
    in the application (see ``configure_run_logging``) to route these to a file
    and keep the console to ERROR.

    Args:
        optimal_weights: ``w.value`` from the solved problem (may be None).
        problem_status: ``problem.status``.
        constraints: the (ticker-aligned) Constraints used for the solve.
            Read for is_long_only, min/max exposure, min/max weights,
            benchmark_weights, weights_0.
        n: number of assets in the solve.
        solver: solver name, for logging.
        context: free-form label (e.g. ``f"{mandate} {date:%Y-%m-%d}"``).
        budget_atol: absolute tolerance on the full-investment / exposure-band
            constraint. The 1.5e6 incident fails this by ~6 orders of magnitude.
        bound_atol: absolute tolerance on the box / long-only bounds.
        covar: Covariance used by the solver for risk residuals when no
            factorization is supplied.
        covar_factorization: Optional exact solver factorization. Its
            stabilized covariance takes precedence over ``covar``.
        constraint_atol: Absolute tolerance for aggregate hard constraints
            such as group weights, turnover, tracking error, and beta.
        accept_inaccurate: if True, an ``optimal_inaccurate`` status that is
            otherwise feasible is accepted (with a warning) rather than
            discarded — useful so a marginally-imprecise but sane solve is not
            needlessly replaced by the previous weights.

    Returns:
        An ``OptimizationOutcome`` whose ``weights`` are finite and of length
        ``n``. When ``accepted`` is True they are the solver output, and
        ``reason`` is empty and ``fallback_source`` None; otherwise they are
        the ``_compute_fallback`` vector, ``fallback_source`` names it and
        ``reason`` gives the rejection. The outcome also carries ``solver``,
        ``status`` (``problem_status``), ``context``, the
        ``constraint_residuals`` of the returned weights at
        ``constraint_atol``, and the ``constraints`` and
        ``covar_factorization`` of the solve.
    """
    tickers = list(_resolve_asset_index(constraints, n_assets=n))
    tag = f"[{context}] " if context else ""

    def _result(weights: np.ndarray, accepted: bool, reason: str = '',
                fallback_source: Optional[str] = None) -> OptimizationOutcome:
        """Wrap ``weights`` in an outcome, auditing them against the solve geometry."""
        residuals = evaluate_constraint_residuals(
            weights=weights,
            constraints=constraints,
            covar=covar,
            covar_factorization=covar_factorization,
            tolerance=constraint_atol,
        )
        return OptimizationOutcome(
            weights=np.array(weights, dtype=float),
            accepted=accepted,
            solver=solver,
            status=problem_status,
            context=context,
            reason=reason,
            fallback_source=fallback_source,
            constraint_residuals=residuals,
            covar_factorization=covar_factorization,
            constraints=constraints,
        )

    def _reject(reason: str, level: int = logging.ERROR,
                w: Optional[np.ndarray] = None):
        """Log the rejection and return the fallback outcome for ``reason``."""
        fallback, source = _compute_fallback(constraints, tickers, n)
        msg = (f"{tag}solver={solver} status={problem_status}: REJECTED solution "
               f"({reason}); falling back to {source}. Impact: this solver "
               "attempt produced no usable weights; the fallback is returned "
               "to the caller, but the final portfolio/trade outcome is not "
               "decided at this layer. Execution retries, rescue, or a skipped "
               "rebalance are reported separately as execution_rebalance.")
        _emit_diag(level, msg, context, solver, problem_status, "rejected", False,
                   reason, source, w, constraints, tickers, n)
        return _result(fallback, False, reason=reason, fallback_source=source)

    # (1) missing solution
    if optimal_weights is None:
        return _reject("w.value is None", logging.WARNING)

    # copy -> writable (pandas 3.0 / downstream in-place edits)
    w = np.array(optimal_weights, dtype=float).ravel()

    # (2) hard failure status (or unknown/None status string)
    if problem_status is None or (
        problem_status != _STATUS_OPTIMAL and problem_status not in _STATUS_INACCURATE
    ):
        # any non-optimal, non-inaccurate status (infeasible/unbounded/error/unknown)
        return _reject(f"hard solver status '{problem_status}'", logging.WARNING, w)

    # (3-5) finiteness, budget, and box / long-only feasibility
    ok, reason = _validate_weight_vector(
        w, constraints, n, tickers, budget_atol=budget_atol, bound_atol=bound_atol)
    if not ok:
        return _reject(reason, w=w)
    full_residuals = evaluate_constraint_residuals(
        weights=w,
        constraints=constraints,
        covar=covar,
        covar_factorization=covar_factorization,
        tolerance=constraint_atol,
    )
    breached = [r for r in full_residuals if r.hard and not r.passed]
    if breached:
        worst = max(breached, key=lambda residual: residual.violation)
        return _reject(
            f"hard constraint {worst.constraint_type}:{worst.name} violated "
            f"by {worst.violation:.6g}",
            w=w,
        )
    s = float(np.sum(w))

    # (6) inaccurate-but-feasible: accept with a warning, or reject if disallowed
    if problem_status in _STATUS_INACCURATE:
        if accept_inaccurate:
            _emit_diag(
                logging.WARNING,
                f"{tag}solver={solver} status={problem_status}: accepting "
                f"feasible-but-imprecise solution (sum(w)={s:.6g}, "
                f"max(w)={w.max():.6g}).",
                context, solver, problem_status, "accepted_inaccurate", True,
                "", None, w, constraints, tickers, n)
            return _result(w, True)
        return _reject(f"status '{problem_status}' and accept_inaccurate=False",
                       logging.WARNING, w)

    # (7) clean optimal + feasible
    _emit_diag(logging.DEBUG,
               f"{tag}solver={solver} status={problem_status}: accepted "
               f"(sum(w)={s:.6g}, max(w)={w.max():.6g}).",
               context, solver, problem_status, "accepted", True,
               "", None, w, constraints, tickers, n)
    return _result(w, True)


def validate_scipy_solution(
    optimal_weights: Optional[np.ndarray],
    res: Any,
    constraints: Constraints,
    n: int,
    solver: str = "SLSQP",
    context: str = "",
    budget_atol: float = 1e-4,
    bound_atol: float = 1e-6,
) -> Tuple[np.ndarray, bool]:
    """Validate a ``scipy.optimize`` result — the scipy analogue of
    ``validate_solution``.

    For the scipy backends (risk-budgeting SLSQP, CARA / CARA-mixture). Unlike
    CVXPY there is no ``problem.status``; the convergence signal is
    ``res.success`` plus ``res.status`` / ``res.message``. Rejects when scipy
    reports non-convergence, the weights are missing/non-finite, or the
    budget, box, or compiled group-allocation constraints are violated, and on
    rejection falls back drifted weights_0 → benchmark → zeros. scipy's
    status/message are logged.

    Args:
        optimal_weights: ``res.x`` (passed explicitly so the caller controls
            any pre-shaping).
        res: the ``OptimizeResult`` (read for ``success``/``status``/``message``).
        constraints: the ticker-aligned Constraints used for the solve.
        n: number of assets.
        solver: solver label for logging (e.g. ``"SLSQP"``).
        context: free-form label (rebalance date / mandate).
        budget_atol, bound_atol: feasibility tolerances.

    Returns:
        (weights, is_valid) — ``weights`` is always finite and length ``n``.
    """
    result = _validate_scipy_outcome(
        optimal_weights, res, constraints, n, solver, context, budget_atol, bound_atol)
    return result.weights, result.accepted


def _validate_scipy_outcome(
    optimal_weights: Optional[np.ndarray],
    res: Any,
    constraints: Constraints,
    n: int,
    solver: str = "SLSQP",
    context: str = "",
    budget_atol: float = 1e-4,
    bound_atol: float = 1e-6,
) -> OptimizationOutcome:
    """Keep the validation decision and the exact fallback selected for this solve."""
    tickers = list(_resolve_asset_index(constraints, n_assets=n))
    tag = f"[{context}] " if context else ""
    success = getattr(res, "success", None)
    status = getattr(res, "status", None)
    message = str(getattr(res, "message", "") or "")

    def _reject(reason: str, level: int = logging.ERROR,
                w: Optional[np.ndarray] = None) -> OptimizationOutcome:
        """Return the fallback and record the reason for rejecting the candidate."""
        fallback, source = _compute_fallback(constraints, tickers, n)
        msg = (f"{tag}solver={solver} success={success} status={status}: "
               f"REJECTED solution ({reason}; scipy: {message}); "
               f"falling back to {source}.")
        _emit_diag(level, msg, context, solver, str(status), "rejected", False,
                   reason, source, w, constraints, tickers, n)
        return OptimizationOutcome(
            fallback, False, solver, str(status), context, reason=reason,
            fallback_source=source, constraints=constraints)

    if optimal_weights is None:
        return _reject("scipy returned no weights", logging.WARNING)
    # copy -> writable (pandas 3.0 / downstream in-place edits)
    w = np.array(optimal_weights, dtype=float).ravel()
    if success is False:
        return _reject("scipy reported non-convergence", logging.WARNING, w)
    ok, reason = _validate_weight_vector(
        w, constraints, n, tickers, budget_atol=budget_atol, bound_atol=bound_atol)
    if not ok:
        return _reject(reason, w=w)
    for residual in _group_allocation_residuals(
            weights=w,
            constraints=constraints,
            index=tickers,
            tolerance=1e-4):
        if not residual.passed:
            return _reject(
                f"group allocation '{residual.name}' violated by "
                f"{residual.violation:.6g}",
                w=w,
            )
    _emit_diag(logging.DEBUG,
               f"{tag}solver={solver} success={success} status={status}: accepted "
               f"(sum(w)={float(np.sum(w)):.6g}).",
               context, solver, str(status), "accepted", True,
               "", None, w, constraints, tickers, n)
    return OptimizationOutcome(w, True, solver, str(status), context, constraints=constraints)


def validate_rb_solution(
    optimal_weights: Optional[np.ndarray],
    constraints: Constraints,
    n: int,
    solver: str = "risk_budgeting",
    context: str = "",
    converged: Optional[bool] = None,
    budget_atol: float = 1e-4,
    bound_atol: float = 1e-6,
    c_rows: Optional[np.ndarray] = None,
    c_lhs: Optional[np.ndarray] = None,
    group_atol: float = 1e-4,
) -> Tuple[np.ndarray, bool]:
    """Validate a risk-budgeting solver result (internal CCD / ADMM-CCD).

    The solver raises on failure, so the caller passes ``None`` for a failed
    solve; ``None`` / NaN / infeasible weights are rejected; an optional
    ``converged`` flag is honoured when the caller can derive one. Budget and
    box feasibility are checked against ``constraints`` (risk-budgeting solves
    are fully invested, ``sum(w)=max_exposure``); the group inequality rows
    ``c_rows @ w <= c_lhs`` are checked at ``group_atol`` when provided.
    Its 1e-4 default is a conservative post-solve acceptance band. The solver
    stops on squared residuals in its dimensionless lift (``ADMM_TOL=1e-18``
    for ADMM, ``CCD_TOL=1e-20`` for CCD); a box other than the default [0, 1]
    and the group rows are enforced by the ADMM ``quadprog`` projection, not
    inside CCD, and the solver raises when its normalised weights breach the
    original rows by more than ``FEASIBILITY_ATOL=1e-8``.
    Falls back drifted weights_0 → benchmark → zeros on rejection.

    Args:
        optimal_weights: solver weights, or ``None`` on solver failure.
        constraints: the ticker-aligned Constraints used for the solve.
        n: number of assets.
        solver: solver label for logging.
        context: free-form label (rebalance date / mandate).
        converged: optional convergence flag; ``False`` forces a reject.
        budget_atol, bound_atol: feasibility tolerances.
        c_rows, c_lhs: optional group inequality rows ``C w <= d`` as produced
            by ``Constraints.set_pyrb_constraints``.
        group_atol: absolute tolerance on the group inequality rows.

    Returns:
        (weights, is_valid) — ``weights`` is always finite and length ``n``.
    """
    result = _validate_rb_outcome(
        optimal_weights, constraints, n, solver, context, converged, budget_atol, bound_atol,
        c_rows, c_lhs, group_atol)
    return result.weights, result.accepted


def _validate_rb_outcome(
    optimal_weights: Optional[np.ndarray],
    constraints: Constraints,
    n: int,
    solver: str = "risk_budgeting",
    context: str = "",
    converged: Optional[bool] = None,
    budget_atol: float = 1e-4,
    bound_atol: float = 1e-6,
    c_rows: Optional[np.ndarray] = None,
    c_lhs: Optional[np.ndarray] = None,
    group_atol: float = 1e-4,
) -> OptimizationOutcome:
    """Keep the validation decision and the exact fallback selected for this solve."""
    tickers = list(_resolve_asset_index(constraints, n_assets=n))
    tag = f"[{context}] " if context else ""

    def _reject(reason: str, level: int = logging.ERROR,
                w: Optional[np.ndarray] = None) -> OptimizationOutcome:
        """Return the fallback and record the reason for rejecting the candidate."""
        fallback, source = _compute_fallback(constraints, tickers, n)
        msg = (f"{tag}solver={solver}: REJECTED solution ({reason}); "
               f"falling back to {source}.")
        _emit_diag(level, msg, context, solver, None, "rejected", False,
                   reason, source, w, constraints, tickers, n)
        return OptimizationOutcome(
            fallback, False, solver, None, context, reason=reason,
            fallback_source=source, constraints=constraints)

    if optimal_weights is None:
        return _reject("risk-budgeting solver returned no solution", logging.WARNING)
    # copy -> writable (pandas 3.0 / downstream in-place edits)
    w = np.array(optimal_weights, dtype=float).ravel()
    if converged is False:
        return _reject("risk-budgeting solver reported non-convergence", logging.WARNING, w)
    ok, reason = _validate_weight_vector(
        w, constraints, n, tickers, budget_atol=budget_atol, bound_atol=bound_atol)
    if not ok:
        return _reject(reason, w=w)
    if c_rows is not None and c_lhs is not None:
        group_residuals = np.asarray(c_rows, dtype=float) @ w - np.asarray(c_lhs, dtype=float)
        breach = float(np.max(group_residuals))
        if breach > group_atol:
            j = int(np.argmax(group_residuals))
            return _reject(f"group constraint row {j} violated by {breach:.6g} "
                           f"(atol={group_atol:g})", w=w)
    _emit_diag(logging.DEBUG,
               f"{tag}solver={solver}: accepted (sum(w)={float(np.sum(w)):.6g}).",
               context, solver, None, "accepted", True,
               "", None, w, constraints, tickers, n)
    return OptimizationOutcome(w, True, solver, None, context, constraints=constraints)


def check_covar_conditioning(
    pd_covar: pd.DataFrame,
    cond_warn: float = 1e12,
    neg_eig_atol: float = 1e-10,
    report_worst_pair: bool = True,
    context: str = "",
    emit: bool = True,
) -> Dict[str, Any]:
    """Diagnostic-only conditioning check for a covariance matrix.

    Logs a warning when Σ is (a) indefinite beyond ``neg_eig_atol`` — i.e. a
    negative eigenvalue is leaking to a ``psd_wrap``'d solve — or (b)
    ill-conditioned beyond ``cond_warn`` (near-collinear assets, the GROWM
    root condition). Does NOT modify ``pd_covar``: it changes no result and adds
    no optimisation parameter; ``cond_warn`` / ``neg_eig_atol`` are logging
    thresholds only.

    Args:
        pd_covar: covariance matrix (square, matching index/columns).
        cond_warn: condition-number threshold above which a warning is logged.
        neg_eig_atol: a min eigenvalue below ``-neg_eig_atol`` triggers an
            indefiniteness warning.
        report_worst_pair: if True, also identify the most collinear asset pair
            (largest off-diagonal correlation) to name the likely culprit.
        context: free-form label for the log line.
        emit: if True (default), log the indefinite / ill-conditioned warnings.
            The pre-solve input contract calls this with ``emit=False`` to get
            the numbers without the WARNING, then logs them itself at INFO and
            folds them into the run-level input-contract tally.

    Returns:
        dict with ``min_eig``, ``cond``, ``rank_deficient`` (bool), and — when
        requested — ``worst_pair`` and ``worst_corr``.
    """
    tag = f"[{context}] " if context else ""
    m = pd_covar.to_numpy(dtype=float)
    m = (m + m.T) / 2.0
    eig = np.linalg.eigvalsh(m)
    min_eig, max_eig = float(eig[0]), float(eig[-1])
    cond = float(max_eig / min_eig) if min_eig > 0 else np.inf
    out = {"min_eig": min_eig, "cond": cond,
           "rank_deficient": bool(min_eig <= neg_eig_atol)}

    worst_pair = None
    worst_corr = np.nan
    if report_worst_pair and m.shape[0] > 1:
        d = np.sqrt(np.clip(np.diag(m), 1e-300, None))
        corr = m / np.outer(d, d)
        np.fill_diagonal(corr, 0.0)
        k = int(np.argmax(np.abs(corr)))
        i, j = np.unravel_index(k, corr.shape)
        worst_corr = float(corr[i, j])
        worst_pair = (str(pd_covar.index[i]), str(pd_covar.columns[j]))
        out["worst_pair"] = worst_pair
        out["worst_corr"] = worst_corr

    if emit and min_eig < -neg_eig_atol:
        logger.warning(
            f"{tag}covariance is INDEFINITE (min_eig={min_eig:.3e}); a "
            f"psd_wrap'd solve will treat a non-convex problem as convex.")
    if emit and cond > cond_warn:
        extra = (f" most collinear pair {worst_pair} corr={worst_corr:.4f}"
                 if worst_pair is not None else "")
        logger.warning(
            f"{tag}covariance is ill-conditioned (cond={cond:.3e} > "
            f"{cond_warn:.0e}, min_eig={min_eig:.3e}); optimiser may be "
            f"numerically unstable.{extra}")
    return out


class SolverRejectionSummary(logging.Handler):
    """Logging handler that tallies per-solve outcomes over a run from the
    structured ``SolverDiagnostic`` records the validators attach.

    It reads ``record.solver_diag`` rather than parsing message text, so it is
    robust to message wording. Every solve is counted (accepted solves are
    emitted at DEBUG, rejections at WARNING / ERROR), which is what makes the
    *fallback fraction* meaningful: ERROR = a result the solver called
    optimal/inaccurate but which violated the budget/box (numerical blow-up);
    WARNING = the solver reported no / infeasible / unbounded solution and we
    fell back to prior weights.

    For the accepted (DEBUG) records to reach this handler, the
    ``optimalportfolios.optimization.solver_diagnostics`` logger must be at
    DEBUG; ``configure_run_logging(attach_summary=True)`` sets that. Call
    ``.summary()`` for a one-line tally and ``.check_fallback_gate()`` to fail
    the run loud when too many rebalances fell back.
    """

    def __init__(self) -> None:
        """Create the handler at DEBUG so accepted solves are tallied too."""
        super().__init__(level=logging.DEBUG)   # DEBUG so accepted solves are tallied too
        self.records: List[SolverDiagnostic] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Collect the ``SolverDiagnostic`` on ``record``, ignoring other records."""
        diag = getattr(record, "solver_diag", None)
        if isinstance(diag, SolverDiagnostic):
            self.records.append(diag)

    @property
    def n_total(self) -> int:
        """Number of solves recorded this run."""
        return len(self.records)

    @property
    def n_accepted(self) -> int:
        """Number of solves whose solver output was accepted."""
        return sum(1 for d in self.records if d.accepted)

    @property
    def n_rejected(self) -> int:
        """Number of solves that fell back instead of using the solver output."""
        return sum(1 for d in self.records if not d.accepted)

    @property
    def n_blowup(self) -> int:
        """Rejections logged at ERROR: the numerical blow-up case."""
        return sum(1 for d in self.records
                   if not d.accepted and d.severity >= logging.ERROR)

    @property
    def n_infeasible_fallback(self) -> int:
        """Rejections logged below ERROR: the solver reported no usable solution."""
        return sum(1 for d in self.records
                   if not d.accepted and d.severity < logging.ERROR)

    @property
    def fallback_fraction(self) -> float:
        """Rejected solves / total solves (0.0 when no solves were recorded)."""
        return self.n_rejected / self.n_total if self.n_total else 0.0

    def summary(self) -> str:
        """One-line tally of solves, rejections by severity, and fallback rate."""
        return (f"solver outcomes this run: {self.n_total} solves, "
                f"{self.n_rejected} rejected "
                f"({self.n_blowup} ERROR / numerical blow-up, "
                f"{self.n_infeasible_fallback} WARNING / infeasible-fallback); "
                f"fallback rate {self.fallback_fraction:.1%}")

    def check_fallback_gate(self, max_fraction: float = 0.05,
                            raise_on_breach: bool = False) -> bool:
        """Run-level gate on the fallback fraction.

        A run that falls back on a large minority of rebalances is partly
        held-prior and should not be treated as a clean track. When the fraction
        exceeds ``max_fraction`` this logs at ERROR (so it stands out even on a
        quiet console) and, if ``raise_on_breach``, raises ``RuntimeError`` to
        abort a production pipeline before the output is consumed.

        Returns True when within the gate (or no solves were recorded), False on
        a breach that was logged but not raised.
        """
        if self.n_total == 0:
            return True
        frac = self.fallback_fraction
        if frac > max_fraction:
            msg = (f"FALLBACK GATE breached: {self.n_rejected}/{self.n_total} solves "
                   f"fell back ({frac:.1%} > {max_fraction:.1%}); the run's output "
                   f"is partly held-prior and is not a clean track.")
            logger.error(msg)
            if raise_on_breach:
                raise RuntimeError(msg)
            return False
        logger.info("fallback gate ok: %.1f%% <= %.1f%% (%d/%d solves fell back).",
                    frac * 100.0, max_fraction * 100.0, self.n_rejected, self.n_total)
        return True


class RelaxationSummary(logging.Handler):
    """Logging handler that tallies reportable frozen-overhang relaxations.

    Material relaxations and explicit policy/budget breaches carry a structured
    ``RelaxationRecord`` (``extra={"relaxation": ...}``) and are emitted at INFO
    or ERROR. This handler aggregates those reportable records via ``.summary()``.
    Sub-basis-point feasibility reconciliations are DEBUG-only and intentionally
    absent from the compliance tally unless an explicit policy limit is breached.
    """

    def __init__(self) -> None:
        """Create the handler at DEBUG so every relaxation record is tallied."""
        super().__init__(level=logging.DEBUG)
        self.records: List[RelaxationRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Collect the ``RelaxationRecord`` on ``record``, ignoring other records."""
        rec = getattr(record, "relaxation", None)
        if isinstance(rec, RelaxationRecord):
            self.records.append(rec)

    @property
    def n_rebalances_relaxed(self) -> int:
        """Number of rebalances on which a group bound was relaxed."""
        return len(self.records)

    @property
    def n_breached_budget(self) -> int:
        """Number of relaxed rebalances that breached the budget."""
        return sum(1 for r in self.records if r.breached_budget)

    @property
    def n_breached_tol(self) -> int:
        """Number of relaxed rebalances that breached the magnitude tolerance."""
        return sum(1 for r in self.records if r.breached_tol)

    @property
    def max_relaxation(self) -> float:
        """Largest single relaxation this run (0.0 when none was recorded)."""
        return max((r.max_relaxation for r in self.records), default=0.0)

    def bound_frequency(self) -> Dict[Tuple[str, str], int]:
        """How many rebalances each (group, kind) bound was relaxed on."""
        freq: Dict[Tuple[str, str], int] = {}
        for r in self.records:
            for group, kind, _old, _new in r.items:
                freq[(group, kind)] = freq.get((group, kind), 0) + 1
        return freq

    def summary(self) -> str:
        """One-line tally of relaxed rebalances, most-relaxed bounds, and breaches."""
        if not self.records:
            return "group-bound relaxations this run: none"
        freq = self.bound_frequency()
        top = sorted(freq.items(), key=lambda kv: -kv[1])[:3]
        top_str = "; ".join(f"{g} {k} ({c})" for (g, k), c in top)
        extra = ""
        if self.n_breached_budget or self.n_breached_tol:
            extra = (f"; {self.n_breached_budget} breached budget, "
                     f"{self.n_breached_tol} breached tolerance")
        return (f"group-bound relaxations this run: {self.n_rebalances_relaxed} "
                f"rebalances; most-relaxed: {top_str}; max single relaxation "
                f"{self.max_relaxation:.4f}{extra}")


class DroppedGroupSummary(logging.Handler):
    """Aggregate expected zero-loading group removals without warning spam."""

    def __init__(self) -> None:
        """Create the handler at DEBUG so every dropped-group record is tallied."""
        super().__init__(level=logging.DEBUG)
        self.records: List[DroppedGroupRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Collect the ``DroppedGroupRecord`` on ``record``, ignoring other records."""
        item = getattr(record, 'dropped_groups', None)
        if isinstance(item, DroppedGroupRecord):
            self.records.append(item)

    def summary(self) -> str:
        """One-line tally of dropped zero-loading groups and the most frequent ones."""
        if not self.records:
            return 'zero-loading groups dropped: none'
        frequency: Dict[str, int] = {}
        for record in self.records:
            for group in record.groups:
                frequency[group] = frequency.get(group, 0) + 1
        top = sorted(frequency.items(), key=lambda item: -item[1])[:5]
        detail = '; '.join(f'{group} ({count})' for group, count in top)
        return (f'zero-loading groups dropped: {len(self.records)} aligned '
                f'constraint sets; most frequent: {detail}')


class WarningSummary(logging.Handler):
    """Aggregate captured Python warnings by operational category."""

    def __init__(self) -> None:
        """Create the handler at WARNING, the level captured warnings arrive on."""
        super().__init__(level=logging.WARNING)
        self.counts: Dict[str, int] = {}

    @staticmethod
    def category(record: logging.LogRecord) -> str:
        """Reduce a warning record to a stable, countable category label."""
        message = record.getMessage()
        if 'factorlasso:' in message and 'fewer than warmup_period' in message:
            return 'factorlasso warm-up assets zeroed'
        if 'UserWarning:' in message:
            message = message.split('UserWarning:', 1)[1]
        return message.strip().splitlines()[0][:160]

    def emit(self, record: logging.LogRecord) -> None:
        """Increment the tally for this record's category."""
        category = self.category(record)
        self.counts[category] = self.counts.get(category, 0) + 1

    def summary(self) -> str:
        """One-line tally of captured warnings and the most frequent categories."""
        total = sum(self.counts.values())
        if total == 0:
            return 'captured warnings: none'
        top = sorted(self.counts.items(), key=lambda item: -item[1])[:5]
        detail = '; '.join(f'{category} ({count})' for category, count in top)
        return f'captured warnings: {total}; {detail}'


class _RepeatedWarningFilter(logging.Filter):
    """Keep the first few repeated warm-up warnings in human-readable logs."""

    def __init__(self, max_per_category: int = 3) -> None:
        """Create the filter, keeping ``max_per_category`` records per throttled category."""
        super().__init__()
        self.max_per_category = max_per_category
        self.counts: Dict[str, int] = {}

    def filter(self, record: logging.LogRecord) -> bool:
        """Pass a record through unless it exceeds the warm-up warning quota."""
        if record.name != 'py.warnings':
            return True
        category = WarningSummary.category(record)
        if category != 'factorlasso warm-up assets zeroed':
            return True
        count = self.counts.get(category, 0) + 1
        self.counts[category] = count
        return count <= self.max_per_category


@dataclass(frozen=True)
class InputContractRecord:
    """Structured record of one pre-solve input-contract evaluation.

    Attached to the log record under ``extra={"input_contract": ...}`` so a
    handler can aggregate the per-rebalance findings into one line per category
    instead of flooding the console. ``groups`` is a tuple of (group, kind) with
    kind in {"floor_unreachable", "cap_too_low"}; ``benchmarks`` a tuple of
    (index, kind) with kind in {"cap_exceeded", "below_floor", "sum_out_of_band"};
    ``structural`` carries box-vs-budget infeasibilities; ``covar_issues`` carries
    hard covariance-integrity problems and asymmetry.
    """
    context: str
    ok: bool
    ill_conditioned: bool = False
    cond: float = float("nan")
    min_eig: float = float("nan")
    collinear_pair: Optional[Tuple[str, str]] = None
    groups: Tuple[Tuple[str, str], ...] = ()
    benchmarks: Tuple[Tuple[int, str], ...] = ()
    structural: Tuple[str, ...] = ()
    covar_issues: Tuple[str, ...] = ()
    factorized: bool = False
    n_eigenvalues_floored: int = 0
    stabilized_min_eig: float = float('nan')
    stabilized_cond: float = float('nan')


class InputContractSummary(logging.Handler):
    """Logging handler that tallies the pre-solve input contract over a run from
    the structured ``InputContractRecord`` records ``validate_solver_inputs``
    attaches.

    The per-rebalance contract detail is emitted at INFO (file, not console
    spam); this handler aggregates it into one line per category — how many
    rebalances were ill-conditioned and the most frequent collinear pair, how
    many had a benchmark outside its box (and which index), how many had an
    unreachable group bound (and which group), structural box-budget failures,
    and hard covariance-integrity failures.
    """

    def __init__(self) -> None:
        """Create the handler at DEBUG so every contract evaluation is tallied."""
        super().__init__(level=logging.DEBUG)
        self.records: List[InputContractRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Collect the ``InputContractRecord`` on ``record``, ignoring other records."""
        rec = getattr(record, "input_contract", None)
        if isinstance(rec, InputContractRecord):
            self.records.append(rec)

    @property
    def n_solves(self) -> int:
        """Number of pre-solve contract evaluations recorded."""
        return len(self.records)

    @property
    def n_ill_conditioned(self) -> int:
        """Number of evaluations whose raw covariance was ill-conditioned."""
        return sum(1 for r in self.records if r.ill_conditioned)

    @property
    def n_benchmark(self) -> int:
        """Number of evaluations with a benchmark weight outside its box."""
        return sum(1 for r in self.records if r.benchmarks)

    @property
    def n_group(self) -> int:
        """Number of evaluations with an unreachable group bound."""
        return sum(1 for r in self.records if r.groups)

    @property
    def n_structural(self) -> int:
        """Number of evaluations with a box-versus-budget infeasibility."""
        return sum(1 for r in self.records if r.structural)

    @property
    def n_covar(self) -> int:
        """Number of evaluations with a hard covariance-integrity problem."""
        return sum(1 for r in self.records if r.covar_issues)

    @property
    def worst_min_eig(self) -> float:
        """Smallest raw minimum eigenvalue over ill-conditioned solves, NaN when none."""
        eigs = [r.min_eig for r in self.records if r.ill_conditioned and r.min_eig == r.min_eig]
        return min(eigs) if eigs else float("nan")

    def collinear_frequency(self) -> Dict[Tuple[str, str], int]:
        """How many evaluations each unordered collinear asset pair appeared in."""
        freq: Dict[Tuple[str, str], int] = {}
        for r in self.records:
            if r.collinear_pair is not None:
                key = tuple(sorted(r.collinear_pair))
                freq[key] = freq.get(key, 0) + 1
        return freq

    def group_frequency(self) -> Dict[Tuple[str, str], int]:
        """How many evaluations each ``(group, kind)`` reachability finding appeared in."""
        freq: Dict[Tuple[str, str], int] = {}
        for r in self.records:
            for item in r.groups:
                freq[item] = freq.get(item, 0) + 1
        return freq

    def benchmark_frequency(self) -> Dict[Tuple[int, str], int]:
        """How many evaluations each ``(index, kind)`` benchmark finding appeared in."""
        freq: Dict[Tuple[int, str], int] = {}
        for r in self.records:
            for item in r.benchmarks:
                freq[item] = freq.get(item, 0) + 1
        return freq

    def summary(self) -> str:
        """Report the contract findings, one line per affected category."""
        m = self.n_solves
        if m == 0:
            return "input contract: no solves recorded"
        lines: List[str] = []
        if self.n_ill_conditioned:
            freq = self.collinear_frequency()
            pair_str = ""
            if freq:
                (a, b), c = max(freq.items(), key=lambda kv: kv[1])
                pair_str = f"; most frequent collinear pair {a!r}-{b!r} ({c})"
            factorized = sum(1 for r in self.records if r.ill_conditioned and r.factorized)
            floored = sum(r.n_eigenvalues_floored for r in self.records)
            stabilized = (
                f"; stabilized on {factorized}/{self.n_ill_conditioned} solves "
                f"({floored} eigenvalues floored)" if factorized else "")
            lines.append(f"  conditioning: raw covariance ill-conditioned on "
                         f"{self.n_ill_conditioned}/{m} solves{pair_str}; worst "
                         f"raw min_eig {self.worst_min_eig:.2e}{stabilized}")
        if self.n_benchmark:
            top = sorted(self.benchmark_frequency().items(), key=lambda kv: -kv[1])[:2]
            top_str = "; ".join(f"index {i} {k} ({c})" for (i, k), c in top)
            lines.append(f"  benchmark: outside box on {self.n_benchmark}/{m} "
                         f"rebalances; {top_str}")
        if self.n_group:
            top = sorted(self.group_frequency().items(), key=lambda kv: -kv[1])[:3]
            top_str = "; ".join(f"{g} {k} ({c})" for (g, k), c in top)
            lines.append(f"  group reachability: unreachable on {self.n_group}/{m} "
                         f"rebalances; {top_str}")
        if self.n_structural:
            lines.append(f"  structural: box-vs-budget infeasible on "
                         f"{self.n_structural}/{m} rebalances")
        if self.n_covar:
            lines.append(f"  covariance integrity: {self.n_covar}/{m} "
                         f"rebalances had a hard covariance problem")
        if not lines:
            return f"input contract: no issues across {m} rebalances"
        return "input contract findings:\n" + "\n".join(lines)


class RunDiagnostics:
    """Bundle of the run-level diagnostic handlers returned by
    ``configure_run_logging(attach_summary=True)``.

    Exposes rejection, relaxation, input-contract, zero-loading-group, and
    warning summaries together. ``summary()`` produces persistent log text,
    ``to_frame()`` produces workbook rows, ``check_fallback_gate(...)`` applies
    the run-level quality gate, and ``close()`` detaches owned handlers.
    """

    def __init__(self, rejections: SolverRejectionSummary,
                 relaxations: RelaxationSummary,
                 contract: "Optional[InputContractSummary]" = None,
                 dropped_groups: Optional[DroppedGroupSummary] = None,
                 warnings_summary: Optional[WarningSummary] = None,
                 installed_handlers: Optional[List[Tuple[logging.Logger,
                                                         logging.Handler]]] = None) -> None:
        """Bundle the run-level handlers and record which of them this run installed.

        Args:
            rejections: Per-solve accept/reject tally.
            relaxations: Frozen-overhang group-bound relaxation tally.
            contract: Optional pre-solve input-contract tally.
            dropped_groups: Optional zero-loading group removal tally.
            warnings_summary: Optional captured-warning tally.
            installed_handlers: ``(logger, handler)`` pairs that ``close()`` detaches.
        """
        self.rejections = rejections
        self.relaxations = relaxations
        self.contract = contract
        self.dropped_groups = dropped_groups
        self.warnings_summary = warnings_summary
        self._installed_handlers = installed_handlers or []

    def summary(self) -> str:
        """Concatenate the summary of every attached handler, one section each."""
        parts = [self.rejections.summary(), self.relaxations.summary()]
        if self.contract is not None:
            parts.append(self.contract.summary())
        if self.dropped_groups is not None:
            parts.append(self.dropped_groups.summary())
        if self.warnings_summary is not None:
            parts.append(self.warnings_summary.summary())
        return "\n".join(parts)

    def log_summary(self, logger_: Optional[logging.Logger] = None) -> None:
        """Persist the run summary through configured logging handlers.

        Args:
            logger_: Optional destination logger; defaults to this module's
                logger so installed file/console handlers receive the summary.
        """
        (logger_ or logger).info("run diagnostics summary:\n%s", self.summary())

    def to_frame(self) -> pd.DataFrame:
        """Return a compact, workbook-ready run diagnostics table."""
        rows = [
            ('batch_solver', 'solves', self.rejections.n_total),
            ('batch_solver', 'accepted', self.rejections.n_accepted),
            ('batch_solver', 'rejected', self.rejections.n_rejected),
            ('batch_solver', 'numerical_blowups', self.rejections.n_blowup),
            ('batch_solver', 'infeasible_fallbacks',
             self.rejections.n_infeasible_fallback),
            ('batch_solver', 'fallback_fraction',
             self.rejections.fallback_fraction),
            ('batch_relaxation', 'rebalances_relaxed',
             self.relaxations.n_rebalances_relaxed),
            ('batch_relaxation', 'max_relaxation',
             self.relaxations.max_relaxation),
        ]
        if self.contract is not None:
            rows.extend([
                ('batch_input', 'solves', self.contract.n_solves),
                ('batch_input', 'raw_ill_conditioned',
                 self.contract.n_ill_conditioned),
                ('batch_input', 'benchmark_outside_box',
                 self.contract.n_benchmark),
                ('batch_input', 'unreachable_group_bounds',
                 self.contract.n_group),
                ('batch_input', 'structural_failures',
                 self.contract.n_structural),
                ('batch_input', 'covariance_integrity_failures',
                 self.contract.n_covar),
            ])
        if self.warnings_summary is not None:
            for category, count in sorted(
                    self.warnings_summary.counts.items(), key=lambda item: -item[1]):
                rows.append(('batch_warning', category, count))
        return pd.DataFrame.from_records(
            rows, columns=['category', 'metric', 'value']).set_index(
                ['category', 'metric'])

    def close(self) -> None:
        """Detach handlers installed for this run, making setup reusable."""
        for owner, handler in reversed(self._installed_handlers):
            if handler in owner.handlers:
                owner.removeHandler(handler)
            handler.close()
        self._installed_handlers.clear()

    def check_fallback_gate(self, max_fraction: float = 0.05,
                            raise_on_breach: bool = False) -> bool:
        """Apply the fallback gate; see ``SolverRejectionSummary.check_fallback_gate``."""
        return self.rejections.check_fallback_gate(max_fraction, raise_on_breach)


def log_environment(config_hash: Optional[str] = None) -> None:
    """Log a one-line environment banner (solver/library versions) for
    reproducibility. The 1.5e6 blow-up and the pandas-3.0 read-only crash were
    both version-specific; recording the versions makes a run bisectable.

    Emitted at INFO so it lands in the run-log file. Pass ``config_hash`` to also
    record the config that produced the run.
    """
    import importlib
    import platform

    def _ver(mod_name: str) -> str:
        """Return ``mod_name.__version__``, or ``'n/a'`` when it cannot be imported."""
        try:
            return importlib.import_module(mod_name).__version__
        except Exception:
            return "n/a"

    parts = [f"python={platform.python_version()}"]
    for name in ("clarabel", "cvxpy", "numpy", "pandas", "scipy"):
        parts.append(f"{name}={_ver(name)}")
    if config_hash is not None:
        parts.append(f"config={config_hash}")
    logger.info("run environment: %s", ", ".join(parts))


def configure_run_logging(
    log_path: Optional[str] = None,
    console_level: int = logging.WARNING,
    file_level: int = logging.INFO,
    capture_warnings: bool = True,
    attach_summary: bool = False,
) -> Optional["RunDiagnostics"]:
    """Convenience logging setup for a backtest / production run.

    Call ONCE from the application entry point (not from library code). Wires a
    console handler (``console_level`` — default WARNING) and, if ``log_path`` is
    given, a file handler (``file_level`` — default INFO) that writes the same
    records, timestamped, as a persistent run log. With ``capture_warnings`` any
    remaining ``warnings.warn`` notices are routed through logging too. A
    one-line environment banner (solver/library versions) is logged at INFO for
    reproducibility. Set ``console_level=logging.ERROR`` for a quiet console with
    the detail in the file only.

    Repeated factorlasso warm-up warnings are limited to the first three per
    console/file handler while every occurrence is still counted. Repeated
    calls remove only handlers installed by this helper, preventing duplicate
    logging in notebooks and services. File output uses UTF-8 with a BOM for
    reliable Windows viewing.

    Args:
        log_path: Optional persistent log file. Existing content is replaced.
        console_level: Minimum severity emitted to the console.
        file_level: Minimum severity emitted to ``log_path``.
        capture_warnings: Route Python warnings through ``py.warnings``.
        attach_summary: Attach aggregation handlers and return their lifecycle
            owner.

    Returns:
        A :class:`RunDiagnostics` bundle when ``attach_summary`` is True;
        otherwise None. The bundle owns all aggregation handlers. Enabling it
    lifts the solver-diagnostics logger to DEBUG (so accepted solves are counted)
    and the constraints logger to DEBUG (so reportable relaxations and dropped
    groups are tallied, while sub-material reconciliation remains observable)
    — neither is printed unless you lower ``console_level``. Call
    ``diagnostics.summary()`` for the combined report and
    ``diagnostics.check_fallback_gate(max_fraction=..., raise_on_breach=...)`` to
    fail loud when too large a fraction of rebalances fell back.
    """
    root = logging.getLogger()
    # Reconfiguration is common in notebooks and test runners. Remove only
    # handlers owned by this helper; never disturb application-owned logging.
    managed_loggers = [
        root,
        logging.getLogger(logger.name),
        logging.getLogger('optimalportfolios.optimization.constraints'),
        logging.getLogger('py.warnings'),
    ]
    for managed_logger in managed_loggers:
        for previous in list(managed_logger.handlers):
            if getattr(previous, '_optimalportfolios_run_handler', False):
                managed_logger.removeHandler(previous)
                previous.close()
    root.setLevel(min(console_level, file_level))
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch._optimalportfolios_run_handler = True
    ch.setLevel(console_level)
    ch.setFormatter(fmt)
    ch.addFilter(_RepeatedWarningFilter())
    root.addHandler(ch)
    installed_handlers: List[Tuple[logging.Logger, logging.Handler]] = [(root, ch)]
    if log_path is not None:
        fh = logging.FileHandler(log_path, mode="w", encoding="utf-8-sig")
        fh._optimalportfolios_run_handler = True
        fh.setLevel(file_level)
        fh.setFormatter(fmt)
        fh.addFilter(_RepeatedWarningFilter())
        root.addHandler(fh)
        installed_handlers.append((root, fh))
    if capture_warnings:
        logging.captureWarnings(True)
    log_environment()
    diagnostics = None
    if attach_summary:
        rejections = SolverRejectionSummary()
        rejections._optimalportfolios_run_handler = True
        diag_logger = logging.getLogger(logger.name)
        # accepted solves are emitted at DEBUG; lift this logger to DEBUG so they
        # reach the summary handler. The console/file handlers keep their own
        # (higher) levels, so DEBUG records are tallied but not printed.
        diag_logger.setLevel(logging.DEBUG)
        diag_logger.addHandler(rejections)
        installed_handlers.append((diag_logger, rejections))

        relaxations = RelaxationSummary()
        relaxations._optimalportfolios_run_handler = True
        # Reportable relaxations carry structured records at INFO/ERROR; DEBUG also
        # retains sub-material reconciliation details without tallying them.
        cons_logger = logging.getLogger("optimalportfolios.optimization.constraints")
        cons_logger.setLevel(logging.DEBUG)
        cons_logger.addHandler(relaxations)
        installed_handlers.append((cons_logger, relaxations))

        dropped_groups = DroppedGroupSummary()
        dropped_groups._optimalportfolios_run_handler = True
        cons_logger.addHandler(dropped_groups)
        installed_handlers.append((cons_logger, dropped_groups))

        # the input contract emits per-rebalance records on the solver-diagnostics
        # logger (DEBUG when clean, INFO when it finds issues); this handler tallies
        # them into one line per category. Same logger as the rejection summary;
        # each handler filters by its own record attribute.
        contract = InputContractSummary()
        contract._optimalportfolios_run_handler = True
        diag_logger.addHandler(contract)
        installed_handlers.append((diag_logger, contract))

        warnings_summary = WarningSummary()
        warnings_summary._optimalportfolios_run_handler = True
        warning_logger = logging.getLogger('py.warnings')
        warning_logger.addHandler(warnings_summary)
        installed_handlers.append((warning_logger, warnings_summary))

        diagnostics = RunDiagnostics(rejections=rejections, relaxations=relaxations,
                                     contract=contract,
                                     dropped_groups=dropped_groups,
                                     warnings_summary=warnings_summary,
                                     installed_handlers=installed_handlers)
    return diagnostics


# =============================================================================
# infeasibility diagnosis — turn "infeasible" into "which constraints must give,
# and by how much". Enabled via OptimiserConfig.diagnose_infeasibility (default
# True), threaded to the TAA solvers as the ``diagnose`` argument; a *rejected*
# solve then triggers a second, cheap analysis logged on the same channel:
#   * an infeasible solve runs an elastic (minimum-violation) LP and reports
#     which box / group bounds must relax, and by how much, to make that
#     rebalance solvable while holding full investment and long-only fixed;
#   * a result the solver called optimal/inaccurate but which we rejected (the
#     numerical blow-up), or a numerical_error, runs a covariance-conditioning
#     report instead — because the feasible region was non-empty.
# Costs one extra LP per rejected rebalance (not per rebalance).
# =============================================================================

_INFEASIBLE_TOKENS = ("infeasible",)


def diagnose_solver_failure(problem_status: Optional[str], constraints: Constraints,
                            covar: Optional[np.ndarray] = None,
                            solver: str = "CLARABEL", context: str = "") -> None:
    """Route a rejected solve to the right diagnostic and log the outcome.

    ``infeasible`` / ``infeasible_inaccurate`` → elastic re-solve (constraints).
    Anything else we rejected (optimal/inaccurate blow-up, numerical_error) →
    covariance conditioning, since the feasible region was non-empty.

    Args:
        problem_status: Raw solver status.
        constraints: Aligned constraints for elastic diagnosis and asset labels.
        covar: Optional covariance for conditioning diagnostics.
        solver: Solver/backend name included in logs.
        context: Rebalance or mandate label included in logs.
    """
    status = str(problem_status or "").lower()
    if any(tok in status for tok in _INFEASIBLE_TOKENS):
        diagnose_infeasibility(constraints, covar=covar, solver=solver, context=context)
    elif covar is not None:
        tag = f"[{context}] " if context else ""
        idx = _resolve_asset_index(constraints)
        if idx is not None and np.asarray(covar).shape[0] == len(idx):
            logger.warning("%ssolver=%s status=%s: constraints were feasible; "
                           "running covariance conditioning check.",
                           tag, solver, problem_status)
            check_covar_conditioning(pd.DataFrame(np.asarray(covar, dtype=float),
                                                  index=idx, columns=idx),
                                     context=context)

def diagnose_infeasibility(constraints: Constraints, covar: Optional[np.ndarray] = None,
                           solver: str = "CLARABEL", context: str = "",
                           slack_tol: float = 1e-6,
                           max_report: int = 12) -> Dict[str, float]:
    """Elastic (minimum-violation) re-solve of the constraint set.

    Keeps the investment band and long-only restriction hard. The linear program
    minimises total slack across box, group and signed linear bounds. Non-zero
    slacks quantify the relaxation for the corresponding bounds. If every
    slack is ~0, this subset is satisfiable; constraints outside the subset may
    still explain the original status, so covariance conditioning is also
    reported when available.

    Args:
        constraints: Aligned constraints to relax diagnostically.
        covar: Optional covariance used when infeasibility appears numerical.
        solver: Solver/backend name included in logs.
        context: Rebalance or mandate label included in logs.
        slack_tol: Minimum elastic slack reported as a breach.
        max_report: Maximum number of individual breaches written to the log.

    Returns:
        Constraint label to required relaxation; empty when none is found.
        A formatted summary is also written to the ``logger`` channel.
    """
    import cvxpy as cvx  # lazy: only needed when diagnosis actually runs

    tag = f"[{context}] " if context else ""
    idx = _resolve_asset_index(constraints)
    if idx is None:
        logger.warning("%sinfeasibility diagnosis skipped: box/group subset "
                       "carries no indexed fields.", tag)
        return {}
    assets = [str(a) for a in idx]
    n = len(assets)

    nonneg = bool(getattr(constraints, "is_long_only", True))
    w = cvx.Variable(n, nonneg=nonneg)

    # HARD: full investment (so the question is "which bounds must give to keep
    # full investment", not "drop full investment"). long-only is hard via nonneg.
    exposure = _exposure_facts(constraints)
    max_exp = exposure.maximum or 1.0
    min_exp = exposure.minimum or 1.0
    hard = [cvx.sum(w) == max_exp] if max_exp == min_exp else \
           [cvx.sum(w) <= max_exp, cvx.sum(w) >= min_exp]

    elastic = []
    slack_vars = []
    items = []  # (kind, name, var, elem_or_None, ref_value)

    maxw = getattr(constraints, "max_weights", None)
    if isinstance(maxw, pd.Series):
        mw = _optional_series_to_array(maxw, idx)
        s = cvx.Variable(n, nonneg=True)
        elastic.append(w <= mw + s)
        slack_vars.append(s)
        for i in range(n):
            items.append(("box_max", assets[i], s, i, float(mw[i])))

    minw = getattr(constraints, "min_weights", None)
    if isinstance(minw, pd.Series):
        mw = _optional_series_to_array(minw, idx)
        s = cvx.Variable(n, nonneg=True)
        elastic.append(w >= mw - s)
        slack_vars.append(s)
        for i in range(n):
            items.append(("box_min", assets[i], s, i, float(mw[i])))

    group_constraints = getattr(constraints, "group_lower_upper_constraints", None)
    for bound in _iter_finite_group_bounds(group_constraints, index=idx):
        loadings = bound.loadings.to_numpy(dtype=float)
        if not np.any(~np.isclose(loadings, 0.0)):
            continue
        if bound.lower is not None:
            slack = cvx.Variable(nonneg=True)
            elastic.append(loadings @ w >= bound.lower - slack)
            slack_vars.append(slack)
            items.append(("group_min", str(bound.name), slack, None, bound.lower))
        if bound.upper is not None:
            slack = cvx.Variable(nonneg=True)
            elastic.append(loadings @ w <= bound.upper + slack)
            slack_vars.append(slack)
            items.append(("group_max", str(bound.name), slack, None, bound.upper))

    policy = getattr(constraints, "linear_constraints", None)
    if policy is not None:
        for name, loading, lower, upper in policy.iter_bounds():
            exposure_row = loading.reindex(idx).to_numpy(dtype=float) @ w
            for side, limit in (("min", lower), ("max", upper)):
                if limit is None:
                    continue
                slack = cvx.Variable(nonneg=True)
                elastic.append(exposure_row >= limit - slack if side == "min"
                               else exposure_row <= limit + slack)
                slack_vars.append(slack)
                items.append((f"linear_{side}", str(name), slack, None, limit))

    if not slack_vars:
        logger.warning("%sinfeasibility diagnosis: box/group subset has no bounds "
                       "to test.", tag)
        return {}

    try:
        prob = cvx.Problem(cvx.Minimize(sum(cvx.sum(v) for v in slack_vars)),
                           hard + elastic)
        prob.solve(solver=solver)
    except Exception as exc:  # diagnosis must never crash the run
        logger.warning("%sinfeasibility diagnosis failed to solve: %s", tag, exc)
        return {}

    if prob.status not in ("optimal", "optimal_inaccurate") or any(
            v.value is None for v in slack_vars):
        logger.warning("%sinfeasibility diagnosis inconclusive (elastic status=%s).",
                       tag, prob.status)
        return {}

    def _val(var: Any, elem: Optional[int]) -> float:
        """Read one elastic slack value, indexing ``elem`` for the vector slacks."""
        return float(var.value if elem is None else var.value[elem])

    violations = {}
    rows = []
    max_slack = 0.0
    for kind, name, var, elem, ref in items:
        v = _val(var, elem)
        max_slack = max(max_slack, v)
        if v <= slack_tol:
            continue
        if kind == "box_max":
            rows.append((v, f"  {name} max {ref:.4f} \u2192 {ref + v:.4f} (over {v:.4f})"))
            violations[f"box_max:{name}"] = v
        elif kind == "box_min":
            rows.append((v, f"  {name} min {ref:.4f} \u2192 {ref - v:.4f} (short {v:.4f})"))
            violations[f"box_min:{name}"] = v
        elif kind == "group_min":
            rows.append((v,
                         f"  group '{name}' floor {ref:.4f} \u2192 {ref - v:.4f} (short {v:.4f})"))
            violations[f"group_min:{name}"] = v
        elif kind == "group_max":
            rows.append((v, f"  group '{name}' cap {ref:.4f} \u2192 {ref + v:.4f} (over {v:.4f})"))
            violations[f"group_max:{name}"] = v
        elif kind.startswith("linear_"):
            rows.append((v, f"  {kind} '{name}' requires {v:.4f} of NAV in slack"))
            violations[f"{kind}:{name}"] = v

    if not rows:
        logger.warning(
            "%sinfeasibility diagnosis: %s is satisfiable (max "
            "slack %.2e \u2264 tol); another constraint or numerical conditioning "
            "may explain the infeasible status \u2014 checking covariance conditioning.",
            tag, "box/group/linear subset" if policy is not None else "box/group subset", max_slack)
        if covar is not None and np.asarray(covar).shape[0] == n:
            check_covar_conditioning(pd.DataFrame(np.asarray(covar, dtype=float),
                                                  index=idx, columns=idx),
                                     context=context)
        return {}

    rows.sort(key=lambda r: -r[0])
    shown = rows[:max_report]
    total = sum(violations.values())
    body = "\n".join(line for _, line in shown)
    more = "" if len(rows) <= max_report else f"\n  (+{len(rows) - max_report} more)"
    logger.warning(
        "%sinfeasibility diagnosis \u2014 solvable only if these bounds give "
        "(minimum total violation %.4f):\n%s%s", tag, total, body, more)
    return violations


# =============================================================================
# pre-solve input contract — validate the covariance, constraint self-consistency
# and benchmark *before* the solve, so a broken/infeasible input is flagged at
# entry rather than discovered as a failed solve. Reuses check_covar_conditioning
# and (optionally) diagnose_infeasibility as proactive pre-flight checks.
# =============================================================================

@dataclass(frozen=True)
class InputContractResult:
    """Outcome of the pre-solve input contract.

    Attributes:
        ok: False iff a *hard* problem was found (non-finite / wrong-shape
            covariance) that will make the solve produce garbage; structural
            infeasibility and benchmark issues are surfaced as ``issues`` but do
            not set ``ok`` False (the solve will degrade, not crash).
        issues: human-readable findings (each also logged at its own severity).
        n_assets: problem size implied by the constraints.
        n_dropped: assets removed (NaN / zero-variance) before the solve.
    """
    ok: bool
    issues: List[str]
    n_assets: int
    n_dropped: int


def validate_solver_inputs(pd_covar: pd.DataFrame, constraints: Constraints,
                           context: str = "", n_dropped: int = 0,
                           check_conditioning: bool = True,
                           check_feasibility: bool = True,
                           deep_feasibility: bool = False,
                           solver: str = "CLARABEL",
                           symmetry_atol: float = 1e-8,
                           bound_atol: float = 1e-6,
                           covar_factorization: Optional[
                               CovarianceFactorization] = None) -> InputContractResult:
    """Validate solver inputs at the wrapper entry, before the solve.

    Cheap, deterministic checks run when a wrapper invokes this contract. The
    alpha-over-tracking-error wrapper currently wires
    ``OptimiserConfig.validate_inputs``:

    * covariance integrity — finite, square, dimension matches the constraints,
      symmetric to ``symmetry_atol``;
    * a note when ``n_dropped`` assets were removed (NaN / zero variance);
    * conditioning (``check_conditioning``) — reuses ``check_covar_conditioning``
      so an indefinite or ill-conditioned Σ is flagged at entry, not only after
      a rejection;
    * structural feasibility (``check_feasibility``) — necessary conditions that
      the constraint set can be satisfied at all: box caps reach full investment
      (Σ max_weights ≥ budget) and floors fit within it (Σ min_weights ≤ budget),
      each group bound is reachable given the box, and the benchmark lies within
      its own box / budget.

    Optional heavyweight check:

    * ``deep_feasibility`` — runs the elastic min-violation LP
      (``diagnose_infeasibility``) over the box/group subset, reporting exactly
      which represented bounds must give. Off by default (one extra LP per
      solve); other constraint types remain outside this partial model.

    Findings are returned in :class:`InputContractResult` and emitted as ONE
    structured :class:`InputContractRecord` per solve (covar integrity at ERROR;
    conditioning / benchmark / group-reachability folded into a single INFO line
    so an :class:`InputContractSummary` can tally them instead of flooding the
    console). Never raises and never mutates the inputs.

    Args:
        pd_covar: Filtered covariance matrix entering the solver.
        constraints: Ticker-aligned constraints for the same universe.
        context: Rebalance or mandate label included in diagnostic records.
        n_dropped: Number of assets removed before this validation.
        check_conditioning: Evaluate raw covariance conditioning.
        check_feasibility: Evaluate cheap box, group, and benchmark necessary
            conditions.
        deep_feasibility: Run the optional elastic feasibility program.
        solver: Solver name used by the deep feasibility diagnostic.
        symmetry_atol: Maximum accepted covariance asymmetry.
        bound_atol: Tolerance for structural box and benchmark comparisons.
        covar_factorization: Optional factorization already computed by the
            wrapper. Its raw/stabilized telemetry avoids another eigen solve.

    Returns:
        ``InputContractResult`` with hard-integrity status and all findings.
    """
    tag = f"[{context}] " if context else ""
    issues: List[str] = []
    groups: List[Tuple[str, str]] = []
    benchmarks: List[Tuple[int, str]] = []
    structural: List[str] = []
    covar_issues: List[str] = []
    ill_conditioned = False
    cond_v = float("nan")
    mineig_v = float("nan")
    collinear_pair: Optional[Tuple[str, str]] = None

    idx = _resolve_asset_index(constraints)
    n = len(idx) if idx is not None else (pd_covar.shape[0] if pd_covar is not None else 0)

    def _record(ok: bool) -> InputContractRecord:
        """Snapshot the findings gathered so far as an ``InputContractRecord``."""
        return InputContractRecord(
            context=context, ok=ok, ill_conditioned=ill_conditioned,
            cond=cond_v, min_eig=mineig_v, collinear_pair=collinear_pair,
            groups=tuple(groups), benchmarks=tuple(benchmarks),
            structural=tuple(structural), covar_issues=tuple(covar_issues),
            factorized=covar_factorization is not None,
            n_eigenvalues_floored=(
                covar_factorization.n_eigenvalues_floored
                if covar_factorization is not None else 0),
            stabilized_min_eig=(
                covar_factorization.stabilized_min_eigenvalue
                if covar_factorization is not None else float('nan')),
            stabilized_cond=(
                covar_factorization.stabilized_condition_number
                if covar_factorization is not None else float('nan')),
        )

    # --- covariance integrity (hard -> ERROR + early return) ---
    if pd_covar is None:
        issues.append("covariance is None")
        covar_issues.append("none")
        logger.error("%sinput contract: covariance is None.", tag,
                     extra={"input_contract": _record(False)})
        return InputContractResult(ok=False, issues=issues, n_assets=n, n_dropped=n_dropped)

    m = pd_covar.to_numpy(dtype=float)
    hard = False
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        issues.append(f"covariance is not square (shape={m.shape})")
        covar_issues.append("not_square")
        hard = True
    if not np.all(np.isfinite(m)):
        n_bad = int(np.sum(~np.isfinite(m)))
        issues.append(f"covariance has {n_bad} non-finite entries")
        covar_issues.append("non_finite")
        hard = True
    if idx is not None and m.ndim == 2 and m.shape[0] != len(idx):
        issues.append(f"covariance dim {m.shape[0]} != n_constraints {len(idx)}")
        covar_issues.append("dim_mismatch")
        hard = True
    if (not hard) and m.shape[0] == m.shape[1] and np.all(np.isfinite(m)):
        asym = float(np.max(np.abs(m - m.T))) if m.size else 0.0
        if asym > symmetry_atol:
            issues.append(f"covariance asymmetric (max |Σ-Σ'|={asym:.2e})")
            covar_issues.append("asymmetric")

    if n_dropped > 0:
        logger.info("%sinput contract: %d asset(s) dropped (NaN / zero variance) "
                    "before solve.", tag, n_dropped)

    if hard:
        logger.error("%sinput contract (%d issue%s): %s", tag, len(issues),
                     "" if len(issues) == 1 else "s", "; ".join(issues),
                     extra={"input_contract": _record(False)})
        return InputContractResult(ok=False, issues=issues, n_assets=n, n_dropped=n_dropped)

    # --- conditioning (computed silently; folded into the contract record) ---
    if check_conditioning:
        if covar_factorization is not None:
            cond_v = covar_factorization.raw_condition_number
            mineig_v = covar_factorization.raw_min_eigenvalue
            pair = None
            if m.shape[0] > 1:
                d = np.sqrt(np.clip(np.diag(m), 1e-300, None))
                corr = m / np.outer(d, d)
                np.fill_diagonal(corr, 0.0)
                pos = np.unravel_index(int(np.argmax(np.abs(corr))), corr.shape)
                pair = (str(pd_covar.index[pos[0]]), str(pd_covar.columns[pos[1]]))
            rank_deficient = mineig_v <= 1e-12
        else:
            condd = check_covar_conditioning(pd_covar, context=context, emit=False)
            cond_v = float(condd.get("cond", float("nan")))
            mineig_v = float(condd.get("min_eig", float("nan")))
            pair = condd.get("worst_pair")
            rank_deficient = bool(condd.get("rank_deficient"))
        if rank_deficient or (cond_v == cond_v and cond_v > 1e12):
            ill_conditioned = True
            collinear_pair = tuple(pair) if pair is not None else None
            pair_str = f", pair {pair[0]!r}/{pair[1]!r}" if pair is not None else ""
            if covar_factorization is not None:
                issues.append(
                    f"raw covariance ill-conditioned (cond={cond_v:.2e}, "
                    f"min_eig={mineig_v:.2e}{pair_str}); stabilized with "
                    f"{covar_factorization.n_eigenvalues_floored} eigenvalue(s) "
                    f"floored (min_eig="
                    f"{covar_factorization.stabilized_min_eigenvalue:.2e})")
            else:
                issues.append(f"covariance ill-conditioned (cond={cond_v:.2e}, "
                              f"min_eig={mineig_v:.2e}{pair_str})")

    # --- cheap structural feasibility ---
    if check_feasibility and idx is not None:
        for finding in _static_reachability_findings(
                constraints, index=idx, atol=bound_atol):
            issues.append(finding.message)
            if finding.kind == "structural":
                structural.append(finding.message)
            elif finding.kind == "group":
                groups.append((str(finding.name), finding.code))
            elif finding.kind == "benchmark":
                benchmarks.append((int(finding.position), finding.code))

    # --- elastic box/group subset pre-flight (opt-in; emits WARNING) ---
    if deep_feasibility:
        covar_np = pd_covar.to_numpy(dtype=float)
        violations = diagnose_infeasibility(constraints, covar=covar_np,
                                            solver=solver, context=context)
        if violations:
            issues.append(f"elastic pre-flight: {len(violations)} bound(s) must relax")

    # --- one consolidated emission: INFO when issues found, DEBUG when clean ---
    if issues:
        logger.info("%sinput contract (%d issue%s): %s", tag, len(issues),
                    "" if len(issues) == 1 else "s", "; ".join(issues),
                    extra={"input_contract": _record(True)})
    else:
        logger.debug("%sinput contract: ok", tag,
                     extra={"input_contract": _record(True)})
    return InputContractResult(ok=True, issues=issues, n_assets=n, n_dropped=n_dropped)
