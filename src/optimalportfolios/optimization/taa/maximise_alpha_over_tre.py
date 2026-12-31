"""
Alpha-maximising portfolio optimisation with tracking error constraints.

Solves the tactical asset allocation (TAA) problem relative to a benchmark:

    max_w  α'(w - w_b)

    s.t.   (w - w_b)' Σ (w - w_b) <= TE²_max   (tracking error budget)
           ||w - w_0||_1 <= TO_max               (turnover limit, optional)
           1'w = 1                                (full investment)
           w >= 0                                 (long-only, optional)
           w_min <= w <= w_max                    (weight bounds)

Two formulations are supported:

1. **Hard constraints** (``ConstraintEnforcementType.FORCED_CONSTRAINTS``):
   The tracking error and turnover limits are enforced as explicit CVXPY
   constraints.

2. **Utility penalties** (``ConstraintEnforcementType.UTILITY_CONSTRAINTS``):
   The tracking error and turnover are penalised in the objective:

       max_w  α'(w - w_b) - λ_TE (w - w_b)'Σ(w - w_b) - λ_TO ||w - w_0||_1

The filtered covariance is factorized once by default and reused in objectives,
hard constraints, input diagnostics, and validation. Single-date wrappers return
the portfolio weights together with a structured ``OptimizationOutcome``.

Reference:
    Sepp A., Ossa I., and Kastenholz M. (2026),
    "Robust Optimization of Strategic and Tactical Asset Allocation
    for Multi-Asset Portfolios",
    The Journal of Portfolio Management, 52(4), 86-120.
    Available at https://www.pm-research.com/content/iijpormgmt/52/4/86
"""
import numpy as np
import pandas as pd
import cvxpy as cvx
from typing import Dict, Optional, Tuple, Union

# optimalportfolios
from optimalportfolios.optimization.constraints import Constraints, ConstraintEnforcementType
from optimalportfolios.optimization.covar_factorization import factorize_covariance
from optimalportfolios.optimization.solver_diagnostics import (
    _store_rolling_outcome,
    OptimizationOutcome,
    diagnose_solver_failure,
    validate_solution,
    validate_solver_inputs,
)
from optimalportfolios.utils.filter_nans import filter_covar_and_vectors_for_nans
from optimalportfolios.optimization.config import OptimiserConfig
from optimalportfolios.utils.weights_drift import apply_drift_to_weights_0


def rolling_maximise_alpha_over_tre(prices: pd.DataFrame,
                                    alphas: Optional[pd.DataFrame],
                                    constraints: Constraints,
                                    benchmark_weights: Union[pd.Series, pd.DataFrame],
                                    covar_dict: Dict[pd.Timestamp, pd.DataFrame],
                                    rebalancing_indicators: pd.DataFrame = None,
                                    optimiser_config: OptimiserConfig = OptimiserConfig(),
                                    benchmark_beta_loadings: Optional[pd.DataFrame] = None,
                                    volatility_covar_dict: Optional[
                                        Dict[pd.Timestamp, pd.DataFrame]
                                    ] = None,
                                    outcomes: Optional[
                                        Dict[pd.Timestamp, OptimizationOutcome]
                                    ] = None,
                                    ) -> pd.DataFrame:
    """
    Compute rolling alpha-maximising portfolios with tracking error control.

    Args:
        prices: Asset price panel, used for column alignment and, when
            ``use_drifted_weights_0`` is set, to drift the previous weights to each date.
        alphas: Alpha signals per asset. Forward-filled. ``None`` gives pure
            benchmark tracking only in utility mode (``UTILITY_CONSTRAINTS``); in
            the default forced mode it raises ``AttributeError``.
        constraints: Portfolio constraints including TE budget.
        benchmark_weights: SAA benchmark. Series (static) or DataFrame (time-varying).
        covar_dict: Pre-computed covariance matrices keyed by rebalancing date.
        rebalancing_indicators: Optional binary DataFrame for position freezing.
        optimiser_config: Solver configuration, including covariance
            factorization and input-validation policy per rebalance.
        benchmark_beta_loadings: Per-date beta loadings (T x N) for the
            ``constraints.benchmark_beta_constraint`` — beta(w) = loadings @ w
            at each date. Required when that constraint is set; aligned to
            ``covar_dict`` dates with as-of lookback.
        volatility_covar_dict: Optional dated covariance overrides for the absolute
            volatility cap only. Each rebalance requires an exact date match.
        outcomes: Optional dictionary to fill with solver outcomes by decision date.

    Returns:
        DataFrame of portfolio weights.

    References:
        Sepp, A., Ossa, I. and Kastenholz, M. (2026). Robust Optimization of Strategic and
        Tactical Asset Allocation for Multi-Asset Portfolios. The Journal of Portfolio
        Management, 52(4), 86–120. DOI 10.3905/jpm.2025.1.806. Tactical allocation by alpha over
        tracking error with limits per asset class, turnover groups and mixed rebalancing.

        Sepp, A., Hansen, E. H. and Kastenholz, M. (2027). Capital Market Assumptions and
        Strategic Asset Allocation Using Multi-Asset Tradable Factors. The Journal of Portfolio
        Management, forthcoming. DOI 10.3905/jpm.2026.108. Strategic allocation from capital
        market assumptions.
    """
    rebalancing_dates = list(covar_dict.keys())

    if alphas is not None:
        alphas = alphas.reindex(index=rebalancing_dates, method='ffill').fillna(0.0)

    if isinstance(benchmark_weights, pd.DataFrame):
        benchmark_weights = benchmark_weights.reindex(index=rebalancing_dates,
                                                      method='ffill').fillna(0.0)
    else:
        benchmark_weights = benchmark_weights.to_frame(
            name=rebalancing_dates[0]).T.reindex(index=rebalancing_dates,
                                                 method='ffill').fillna(0.0)

    if rebalancing_indicators is not None:
        rebalancing_indicators = rebalancing_indicators.reindex(index=rebalancing_dates).fillna(0.0)

    # benchmark-beta loadings ride the same per-date injection path as
    # weights_0: the constraint spec is static, the loadings roll with covar.
    if constraints.benchmark_beta_constraint is not None:
        if benchmark_beta_loadings is None:
            raise ValueError('benchmark_beta_loadings must be given when '
                             'constraints.benchmark_beta_constraint is set')
        benchmark_beta_loadings = benchmark_beta_loadings.reindex(
            index=rebalancing_dates, method='ffill')

    weights = {}
    weights_0 = None
    prev_date = None

    for date, pd_covar in covar_dict.items():
        rebalancing_indicators_t = (
            rebalancing_indicators.loc[date, :] if rebalancing_indicators is not None else None
        )
        alphas_t = alphas.loc[date, :] if alphas is not None else None

        weights_0 = apply_drift_to_weights_0(
            weights_0=weights_0, prices=prices,
            prev_date=prev_date, date=date,
            use_drifted_weights_0=optimiser_config.use_drifted_weights_0,
        )
        if constraints.benchmark_beta_constraint is not None:
            constraints_t = constraints.copy(
                benchmark_beta_constraint=constraints.benchmark_beta_constraint
                .with_loadings(benchmark_beta_loadings.loc[date, :].dropna()))
        else:
            constraints_t = constraints
        if volatility_covar_dict is not None:
            matrix = volatility_covar_dict.get(date)
            if not isinstance(matrix, pd.DataFrame):
                raise ValueError(f"Missing volatility_covar for {date}")
            constraints_t = constraints_t.copy(volatility_covar=matrix)
        weights_, outcome = wrapper_maximise_alpha_over_tre(
            pd_covar=pd_covar,
            alphas=alphas_t,
            benchmark_weights=benchmark_weights.loc[date, :],
            constraints=constraints_t,
            rebalancing_indicators=rebalancing_indicators_t,
            weights_0=weights_0,
            optimiser_config=optimiser_config,
            context=str(pd.Timestamp(date).date())
        )

        if np.all(np.equal(weights_, 0.0)):
            weights_0 = None
            prev_date = None
        else:
            weights_0 = weights_
            prev_date = date
        weights[date] = weights_
        _store_rolling_outcome(outcomes, date, outcome, weights_, prices.columns)

    weights = pd.DataFrame.from_dict(weights, orient='index')
    weights = weights.reindex(columns=prices.columns.to_list()).fillna(0.0)
    return weights


def wrapper_maximise_alpha_over_tre(pd_covar: pd.DataFrame,
                                    alphas: Optional[pd.Series],
                                    benchmark_weights: pd.Series,
                                    constraints: Constraints,
                                    weights_0: pd.Series = None,
                                    rebalancing_indicators: pd.Series = None,
                                    optimiser_config: OptimiserConfig = OptimiserConfig(),
                                    context: str = ''
                                    ) -> Tuple[pd.Series, OptimizationOutcome]:
    """
    Single-date alpha-over-TE optimisation with NaN filtering and routing.

    Routes to ``cvx_maximise_alpha_over_tre`` (hard constraints) or
    ``cvx_maximise_tre_utility`` (utility penalties) based on
    ``constraint_enforcement_type``.

    Args:
        pd_covar: Covariance matrix (N x N) as DataFrame.
        alphas: Alpha signal per asset. ``None`` is accepted only by the utility
            path (``UTILITY_CONSTRAINTS``, ``cvx_maximise_tre_utility``), where it
            gives pure benchmark tracking; the forced path raises
            ``AttributeError`` on ``None``.
        benchmark_weights: SAA benchmark weights.
        constraints: Portfolio constraints including TE budget.
        weights_0: Previous-period weights: the turnover baseline and the
            fallback. The solver is not warm-started from them.
        rebalancing_indicators: Binary series for position freezing.
        optimiser_config: Solver configuration.
        context: Rebalance label included in solver diagnostics.

    Returns:
        Portfolio weights and the structured solver outcome.

    References:
        Sepp, A., Ossa, I. and Kastenholz, M. (2026). Robust Optimization of Strategic and
        Tactical Asset Allocation for Multi-Asset Portfolios. The Journal of Portfolio
        Management, 52(4), 86–120. DOI 10.3905/jpm.2025.1.806. Tactical allocation by alpha over
        tracking error with limits per asset class, turnover groups and mixed rebalancing.

        Sepp, A., Hansen, E. H. and Kastenholz, M. (2027). Capital Market Assumptions and
        Strategic Asset Allocation Using Multi-Asset Tradable Factors. The Journal of Portfolio
        Management, forthcoming. DOI 10.3905/jpm.2026.108. Strategic allocation from capital
        market assumptions.
    """
    if alphas is None:
        vectors = None
    else:
        vectors = dict(alphas=alphas)
    clean_covar, good_vectors = filter_covar_and_vectors_for_nans(
        pd_covar=pd_covar, vectors=vectors, drop_non_finite_vectors=alphas is not None)

    if optimiser_config.apply_total_to_good_ratio:
        total_to_good_ratio = len(pd_covar.columns) / len(clean_covar.columns)
    else:
        total_to_good_ratio = None

    valid_tickers = clean_covar.columns.to_list()
    constraints1 = constraints.update_with_valid_tickers(context=context,
        valid_tickers=valid_tickers,
        total_to_good_ratio=total_to_good_ratio,
        weights_0=weights_0,
        benchmark_weights=benchmark_weights,
        rebalancing_indicators=rebalancing_indicators,
        max_relaxation_tol=optimiser_config.max_constraint_relaxation
    )

    policy = constraints1.linear_constraints
    if (policy is not None and policy.relative_to_invested and constraints1.is_long_only
            and constraints1.min_exposure > 0.):
        # Every invested allocation is a weighted average of the eligible loadings.
        eligible = policy.loadings
        if constraints1.max_weights is not None:
            eligible = eligible.loc[constraints1.max_weights.reindex(eligible.index).gt(0.)]
        if eligible.empty:
            raise ValueError(f'{context}: no eligible holdings can meet minimum investment')
        if policy.lower is not None:
            unreachable = policy.lower[policy.lower > eligible.max() + 1e-9]
            if not unreachable.empty:
                raise ValueError(
                    f'{context}: eligible holdings cannot meet allocation floors: '
                    f'{unreachable.to_dict()}')
        if policy.upper is not None:
            unreachable = policy.upper[policy.upper < eligible.min() - 1e-9]
            if not unreachable.empty:
                raise ValueError(
                    f'{context}: eligible holdings cannot satisfy allocation caps: '
                    f'{unreachable.to_dict()}')

    if optimiser_config.validate_inputs:
        validate_solver_inputs(
            clean_covar, constraints1, context=context,
            n_dropped=len(pd_covar.columns) - len(clean_covar.columns),
            solver=optimiser_config.solver)

    alphas_np = good_vectors['alphas'].to_numpy() if alphas is not None else None

    if constraints.constraint_enforcement_type == ConstraintEnforcementType.UTILITY_CONSTRAINTS:
        outcome = cvx_maximise_tre_utility(
            covar=clean_covar.to_numpy(),
            alphas=alphas_np,
            constraints=constraints1,
            solver=optimiser_config.solver,
            verbose=optimiser_config.verbose,
            context=context,
            diagnose=optimiser_config.diagnose_infeasibility,
            factorize_covar=optimiser_config.factorize_covar,
        )
    else:
        outcome = cvx_maximise_alpha_over_tre(
            covar=clean_covar.to_numpy(),
            alphas=alphas_np,
            constraints=constraints1,
            solver=optimiser_config.solver,
            verbose=optimiser_config.verbose,
            context=context,
            diagnose=optimiser_config.diagnose_infeasibility,
            factorize_covar=optimiser_config.factorize_covar,
        )

    weights = outcome.weights.copy()

    weights[np.isinf(weights)] = 0.0
    weights = pd.Series(weights, index=valid_tickers)
    weights = weights.reindex(index=pd_covar.index).fillna(0.0)
    policy = constraints.linear_constraints
    if policy is not None and policy.relative_to_invested:
        # Check the delivered full-universe book, including fallback and filtered rows.
        breaches = [r.name for r in outcome.constraint_residuals if r.hard and not r.passed]
        if not outcome.accepted and breaches:
            raise ValueError(f'{context}: infeasible {outcome.fallback_source} fallback after '
                             f'{outcome.reason}: {breaches}')
        total = float(weights.sum())
        tolerance = 1e-4
        if (not np.isfinite(total) or total <= 0. or total < constraints.min_exposure - tolerance
                or total > constraints.max_exposure + tolerance):
            raise ValueError(f'{context}: invested exposure {total} is outside the mandate')
        # Mirror alignment's precedence, retaining the original unfiltered positions.
        prior = weights_0 if weights_0 is not None else constraints.weights_0
        if prior is not None and rebalancing_indicators is not None:
            frozen = rebalancing_indicators.index[~np.isclose(rebalancing_indicators, 1.)]
            changed = (weights.reindex(frozen, fill_value=0.) -
                       prior.reindex(frozen, fill_value=0.)).abs()
            if changed.gt(tolerance).any():
                violations = changed[changed.gt(tolerance)]
                raise ValueError(f'{context}: frozen holdings changed: {violations.to_dict()}')
        shares = policy.loadings.T @ weights.reindex(policy.loadings.index, fill_value=0.) / total
        outside = pd.Series(False, index=shares.index)
        if policy.lower is not None:
            outside |= shares.lt(policy.lower - tolerance)
        if policy.upper is not None:
            outside |= shares.gt(policy.upper + tolerance)
        breached = shares[outside]
        if len(breached):
            raise ValueError(f'{context}: allocation limits breached: {breached.to_dict()}')
    return weights, outcome


def cvx_maximise_alpha_over_tre(covar: np.ndarray,
                                alphas: np.ndarray,
                                constraints: Constraints,
                                solver: str = 'CLARABEL',
                                verbose: bool = False,
                                context: str = '',
                                diagnose: bool = False,
                                factorize_covar: bool = True,
                                ) -> OptimizationOutcome:
    """
    Maximise active alpha subject to a hard tracking error constraint.

    Solves:

        max_w  α'(w - w_b)

        s.t.   (w - w_b)' Σ (w - w_b) <= TE²_max
               ||w - w_0||_1 <= TO_max   (if active)
               1'w = 1,  w >= 0,  bounds

    Args:
        covar: Covariance matrix (N x N).
        alphas: Alpha signal vector (N,).
        constraints: Constraints with benchmark_weights and TE budget injected.
        solver: CVXPY solver name.
        verbose: If True, print CVXPY solver diagnostics.
        context: free-form label (e.g. rebalance date) used in diagnostic logs.
        diagnose: if True, a rejected solve triggers the elastic infeasibility
            / conditioning diagnosis (see OptimiserConfig.diagnose_infeasibility).
        factorize_covar: Use an explicit covariance square root for risk terms.
    Returns:
        Structured outcome containing safe weights and diagnostics.
    """
    raw_covar = np.asarray(covar, dtype=float)
    covar_factorization = (
        factorize_covariance(raw_covar) if factorize_covar else None)
    solver_covar = (
        covar_factorization.covar
        if covar_factorization is not None else raw_covar
    )
    n = raw_covar.shape[0]
    nonneg = constraints.is_long_only
    w = cvx.Variable(n, nonneg=nonneg)
    covar_psd = cvx.psd_wrap(solver_covar)

    benchmark_weights = constraints.benchmark_weights.to_numpy()
    objective_fun = alphas.T @ (w - benchmark_weights)
    objective = cvx.Maximize(objective_fun)

    constraints_ = constraints.set_cvx_all_constraints(
        w=w,
        covar=covar_psd,
        covar_factorization=covar_factorization,
    )

    problem = cvx.Problem(objective, constraints_)
    try:
        problem.solve(verbose=verbose, solver=solver)
        solved_status = problem.status
    except cvx.error.SolverError:
        # CLARABEL (and other backends) can raise rather than return a status when the
        # constraint geometry is numerically degenerate -- e.g. a difficult alpha colliding
        # with a tight tracking-error budget. Route this into the same fallback path as an
        # honestly-reported infeasibility instead of propagating and killing the run.
        w.value = None
        solved_status = 'solver_error'

    outcome = validate_solution(
        w.value, solved_status, constraints, n, solver=solver, context=context,
        covar=solver_covar, covar_factorization=covar_factorization)
    if (not outcome.accepted) and diagnose:
        diagnose_solver_failure(solved_status, constraints, raw_covar,
                                solver=solver, context=context)

    return outcome


def cvx_maximise_tre_utility(covar: np.ndarray,
                             constraints: Constraints,
                             alphas: Optional[np.ndarray] = None,
                             solver: str = 'CLARABEL',
                             verbose: bool = False,
                             context: str = '',
                             diagnose: bool = False,
                             factorize_covar: bool = True,
                             ) -> OptimizationOutcome:
    """
    Maximise utility with tracking error and turnover penalties.

    Solves:

        max_w  α'(w - w_b) - λ_TE (w - w_b)'Σ(w - w_b) - λ_TO ||w - w_0||_1

        s.t.   1'w = 1,  w >= 0,  bounds

    Args:
        covar: Covariance matrix (N x N).
        constraints: Constraints with benchmark_weights and penalty weights.
        alphas: Alpha signal vector (N,). None for pure benchmark tracking.
        solver: CVXPY solver name.
        verbose: If True, print CVXPY solver diagnostics.
        context: free-form label (e.g. rebalance date) used in diagnostic logs.
        diagnose: if True, a rejected solve triggers the elastic infeasibility
            / conditioning diagnosis (see OptimiserConfig.diagnose_infeasibility).
        factorize_covar: Use an explicit covariance square root for risk terms.
    Returns:
        Structured outcome containing safe weights and diagnostics.
    """
    raw_covar = np.asarray(covar, dtype=float)
    covar_factorization = (
        factorize_covariance(raw_covar) if factorize_covar else None)
    solver_covar = (
        covar_factorization.covar
        if covar_factorization is not None else raw_covar
    )
    n = raw_covar.shape[0]
    nonneg = constraints.is_long_only
    w = cvx.Variable(n, nonneg=nonneg)
    covar_psd = cvx.psd_wrap(solver_covar)

    constraints1 = constraints.copy()
    objective_fun, constraints_ = constraints1.set_cvx_utility_objective_constraints(
        w=w,
        alphas=alphas,
        covar=covar_psd,
        covar_factorization=covar_factorization,
    )

    problem = cvx.Problem(cvx.Maximize(objective_fun), constraints_)
    try:
        problem.solve(verbose=verbose, solver=solver)
        solved_status = problem.status
    except cvx.error.SolverError:
        # CLARABEL (and other backends) can raise rather than return a status when the
        # constraint geometry is numerically degenerate. Route this into the same fallback path
        # as an honestly-reported infeasibility instead of propagating and killing the run.
        w.value = None
        solved_status = 'solver_error'

    outcome = validate_solution(
        w.value, solved_status, constraints, n, solver=solver, context=context,
        covar=solver_covar, covar_factorization=covar_factorization)
    outcome._capture_duals(constraints_)
    if (not outcome.accepted) and diagnose:
        diagnose_solver_failure(solved_status, constraints, raw_covar,
                                solver=solver, context=context)

    return outcome
