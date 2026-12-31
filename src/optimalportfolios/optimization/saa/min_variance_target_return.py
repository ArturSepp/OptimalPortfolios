"""
Minimum-variance portfolio optimisation with a target return constraint.

Solves the strategic asset allocation (SAA) problem:

    min_w  (w - w_b)' Σ (w - w_b)     [if benchmark provided]
    min_w  w' Σ w                      [if no benchmark]

    s.t.   α'w >= r_target             (return floor, always hard)
           ||w - w_0||_1 <= TO_max     (turnover limit, optional)
           1'w = 1                     (full investment)
           w >= 0                      (long-only, optional)
           w_min <= w <= w_max         (weight bounds)
           group constraints           (AC L1/L2 bands)

Two formulations are supported:

1. **Hard constraints** (``ConstraintEnforcementType.FORCED_CONSTRAINTS``):
   Minimise portfolio variance (or tracking error variance) subject to
   a hard return floor.

2. **Utility penalties** (``ConstraintEnforcementType.UTILITY_CONSTRAINTS``):
   The risk minimisation is combined with turnover penalties:

       min_w  (w - w_b)'Σ(w - w_b) + λ_TO ||w - w_0||_1

       s.t.   α'w >= r_target   (still hard)

Both CVXPY formulations factor the filtered covariance once by default and
reuse the stabilized matrix and square root in objectives, compatible
constraints, and validation.

Reference:
    Sepp A., Ossa I., and Kastenholz M. (2026),
    "Robust Optimization of Strategic and Tactical Asset Allocation
    for Multi-Asset Portfolios",
    The Journal of Portfolio Management, 52(4), 86-120.
    Available at https://www.pm-research.com/content/iijpormgmt/52/4/86
"""
import warnings
import numpy as np
import pandas as pd
import cvxpy as cvx
from typing import Union, Dict, Tuple, Optional

from optimalportfolios.optimization.constraints import (
    ConstraintEnforcementType,
    Constraints,
    cvx_covar_variance,
)
from optimalportfolios.optimization.constraints.backends import (
    _make_cvx_total_turnover_penalty,
    _set_cvx_utility_hard_constraints,
)
from optimalportfolios.optimization.covar_factorization import factorize_covariance
from optimalportfolios.optimization.solver_diagnostics import (
    _store_rolling_outcome,
    OptimizationOutcome,
    validate_solution,
)
from optimalportfolios.utils.filter_nans import filter_covar_and_vectors_for_nans
from optimalportfolios.optimization.config import OptimiserConfig
from optimalportfolios.utils.weights_drift import apply_drift_to_weights_0


def rolling_min_variance_target_return(prices: pd.DataFrame,
                                       expected_returns: pd.DataFrame,
                                       target_returns: pd.Series,
                                       constraints: Constraints,
                                       benchmark_weights: Union[pd.Series, pd.DataFrame, None],
                                       covar_dict: Dict[pd.Timestamp, pd.DataFrame],
                                       rebalancing_indicators: pd.DataFrame = None,
                                       optimiser_config: OptimiserConfig = OptimiserConfig(),
                                       outcomes: Optional[
                                           Dict[pd.Timestamp, OptimizationOutcome]
                                       ] = None,
                                       ) -> pd.DataFrame:
    """
    Compute rolling minimum-variance portfolios with a target return floor.

    Args:
        prices: Asset price panel, used for column alignment and, when
            ``use_drifted_weights_0`` is set, to drift the previous weights to each date.
        expected_returns: Expected returns per asset. Forward-filled to
            rebalancing dates; dates before its first row get zero expected
            returns.
        target_returns: Minimum portfolio return at each date, forward-filled to
            the keys of ``covar_dict``. Dates before its first entry get a missing
            target: with CVXPY 1.9 the solve raises ``ValueError``, which this
            function does not catch; with CVXPY 1.7 the solution fails validation
            and the date takes the ``validate_solution`` fallback (zeros without
            ``weights_0`` or a benchmark).
        constraints: Portfolio constraints.
        benchmark_weights: Optional benchmark. Series (static) or DataFrame
            (time-varying). None for absolute variance minimisation.
        covar_dict: Pre-computed covariance matrices keyed by rebalancing date.
        rebalancing_indicators: Optional binary DataFrame for position freezing.
        optimiser_config: Solver configuration, including covariance
            factorization policy for each single-date solve.
        outcomes: Optional dictionary to fill with solver outcomes by decision date.

    Returns:
        DataFrame of portfolio weights.

    References:
        Sepp, A., Ossa, I. and Kastenholz, M. (2026). Robust Optimization of Strategic and
        Tactical Asset Allocation for Multi-Asset Portfolios. The Journal of Portfolio
        Management, 52(4), 86–120. DOI 10.3905/jpm.2025.1.806. Strategic allocation at a return
        or volatility target.
    """
    rebalancing_dates = list(covar_dict.keys())

    expected_returns = expected_returns.reindex(index=rebalancing_dates, method='ffill').fillna(0.0)
    target_returns = target_returns.reindex(index=rebalancing_dates, method='ffill')

    if benchmark_weights is not None:
        if isinstance(benchmark_weights, pd.DataFrame):
            benchmark_weights = benchmark_weights.reindex(
                index=rebalancing_dates, method='ffill').fillna(0.0)
        else:
            benchmark_weights = benchmark_weights.to_frame(
                name=rebalancing_dates[0]).T.reindex(
                index=rebalancing_dates, method='ffill').fillna(0.0)

    if rebalancing_indicators is not None:
        rebalancing_indicators = rebalancing_indicators.reindex(
            index=rebalancing_dates).fillna(0.0)

    weights = {}
    weights_0 = None
    prev_date = None

    for date, pd_covar in covar_dict.items():
        bw_t = benchmark_weights.loc[date, :] if benchmark_weights is not None else None
        ri_t = rebalancing_indicators.loc[date, :] if rebalancing_indicators is not None else None

        weights_0 = apply_drift_to_weights_0(
            weights_0=weights_0, prices=prices,
            prev_date=prev_date, date=date,
            use_drifted_weights_0=optimiser_config.use_drifted_weights_0,
        )
        weights_, outcome = wrapper_min_variance_target_return(
            pd_covar=pd_covar,
            expected_returns=expected_returns.loc[date, :],
            target_return=target_returns[date],
            benchmark_weights=bw_t,
            constraints=constraints,
            weights_0=weights_0,
            rebalancing_indicators=ri_t,
            optimiser_config=optimiser_config,
            context=str(pd.Timestamp(date).date()))

        if np.all(np.equal(weights_, 0.0)):
            weights_0 = None
            prev_date = None
        else:
            weights_0 = weights_
            prev_date = date
        weights[date] = weights_
        _store_rolling_outcome(outcomes, date, outcome, weights_, prices.columns)

    weights = pd.DataFrame.from_dict(weights, orient='index')
    weights = weights.reindex(columns=prices.columns).fillna(0.0)
    return weights


def wrapper_min_variance_target_return(pd_covar: pd.DataFrame,
                                       expected_returns: pd.Series,
                                       target_return: float,
                                       constraints: Constraints,
                                       benchmark_weights: pd.Series = None,
                                       weights_0: pd.Series = None,
                                       rebalancing_indicators: pd.Series = None,
                                       optimiser_config: OptimiserConfig = OptimiserConfig(),
                                       context: str = ''
                                       ) -> Tuple[pd.Series, OptimizationOutcome]:
    """
    Single-date minimum-variance optimisation with return floor.

    Args:
        pd_covar: Covariance matrix (N x N) as DataFrame.
        expected_returns: Expected returns per asset for the return constraint.
        target_return: Minimum portfolio return (α'w >= target_return). A target
            above the best single-asset expected return is lowered to it with a
            warning; under caps or group bands the lowered target can still be
            infeasible, and the solve is then rejected and falls back.
        constraints: Portfolio constraints.
        benchmark_weights: Optional benchmark for TE-based risk.
        weights_0: Previous-period weights: the turnover baseline and the
            fallback. The solver is not warm-started from them.
        rebalancing_indicators: Binary series for position freezing.
        optimiser_config: Solver configuration.
        context: Rebalance label included in solver diagnostics.

    Returns:
        Portfolio weights and the structured solver outcome.
    """
    # cap the target only at the best single-asset expected return; under caps or group
    # bands the clamped target can still be infeasible, and the solve then falls back
    max_return = expected_returns.reindex(pd_covar.index).max()
    if target_return > max_return + 1e-8:
        warnings.warn(
            f"target_return={target_return:.4%} exceeds max asset return "
            f"({max_return:.4%}). Clamping to max asset return.")
        target_return = max_return

    vectors = dict(expected_returns=expected_returns)
    clean_covar, good_vectors = filter_covar_and_vectors_for_nans(
        pd_covar=pd_covar, vectors=vectors)

    if optimiser_config.apply_total_to_good_ratio:
        total_to_good_ratio = len(pd_covar.columns) / len(clean_covar.columns)
    else:
        total_to_good_ratio = None

    # expected returns: fill NaN with 0 so they don't break the return constraint
    valid_tickers = clean_covar.columns.to_list()
    er_clean = expected_returns.reindex(index=valid_tickers)
    nan_er = er_clean.index[er_clean.isna()].tolist()
    if nan_er:
        warnings.warn(f"NaN expected returns for {nan_er}, setting to 0 in return constraint")
        er_clean = er_clean.fillna(0.0)

    constraints1 = constraints.update_with_valid_tickers(context=context,
        valid_tickers=valid_tickers,
        total_to_good_ratio=total_to_good_ratio,
        weights_0=weights_0,
        benchmark_weights=benchmark_weights,
        asset_returns=er_clean,
        target_return=target_return,
        rebalancing_indicators=rebalancing_indicators)

    if constraints.constraint_enforcement_type == ConstraintEnforcementType.UTILITY_CONSTRAINTS:
        outcome = cvx_min_variance_target_return_utility(
            covar=clean_covar.to_numpy(),
            constraints=constraints1,
            has_benchmark=benchmark_weights is not None,
            solver=optimiser_config.solver,
            verbose=optimiser_config.verbose,
            context=context,
            factorize_covar=optimiser_config.factorize_covar)
    else:
        outcome = cvx_min_variance_target_return(
            covar=clean_covar.to_numpy(),
            constraints=constraints1,
            has_benchmark=benchmark_weights is not None,
            solver=optimiser_config.solver,
            verbose=optimiser_config.verbose,
            context=context,
            factorize_covar=optimiser_config.factorize_covar)

    weights = outcome.weights
    weights[np.isinf(weights)] = 0.0
    weights = pd.Series(weights, index=valid_tickers)
    weights = weights.reindex(index=pd_covar.index).fillna(0.0)
    return weights, outcome


def cvx_min_variance_target_return(covar: np.ndarray,
                                    constraints: Constraints,
                                    has_benchmark: bool = False,
                                    solver: str = 'CLARABEL',
                                    verbose: bool = False,
                                    context: str = '',
                                    factorize_covar: bool = True,
                                    ) -> OptimizationOutcome:
    """
    Minimise portfolio variance subject to a hard return floor.

    Solves:

        min_w  (w - w_b)' Σ (w - w_b)    [if has_benchmark]
        min_w  w' Σ w                     [otherwise]

        s.t.   α'w >= r_target
               1'w = 1,  w >= 0,  bounds,  groups

    Args:
        covar: Covariance matrix (N x N).
        constraints: Constraints with target_return and asset_returns injected.
        has_benchmark: If True, minimise TE variance; else absolute variance.
        solver: CVXPY solver name.
        verbose: If True, print CVXPY solver diagnostics.
        context: Rebalance label included in solver diagnostics.
        factorize_covar: Compute and use an explicit covariance square root.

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

    if has_benchmark and constraints.benchmark_weights is not None:
        w_b = constraints.benchmark_weights.to_numpy()
        risk_expr = cvx_covar_variance(
            active_weights=w - w_b,
            covar=covar_psd,
            covar_factorization=covar_factorization,
        )
    else:
        risk_expr = cvx_covar_variance(
            active_weights=w,
            covar=covar_psd,
            covar_factorization=covar_factorization,
        )

    objective = cvx.Minimize(risk_expr)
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
        # constraint geometry is numerically degenerate -- e.g. a tight return target on a
        # difficult covariance. Route this into the same fallback path as an honestly-reported
        # infeasibility instead of propagating and killing the run.
        w.value = None
        solved_status = 'solver_error'

    outcome = validate_solution(
        w.value, solved_status, constraints, n, solver=solver, context=context,
        covar=solver_covar, covar_factorization=covar_factorization)

    return outcome


def cvx_min_variance_target_return_utility(covar: np.ndarray,
                                            constraints: Constraints,
                                            has_benchmark: bool = False,
                                            solver: str = 'CLARABEL',
                                            verbose: bool = False,
                                            context: str = '',
                                            factorize_covar: bool = True,
                                            ) -> OptimizationOutcome:
    """
    Minimise portfolio variance with turnover penalty and hard return floor.

    Solves:

        min_w  (w - w_b)'Σ(w - w_b) + λ_TO ||w - w_0||_1   [if has_benchmark]
        min_w  w'Σw + λ_TO ||w - w_0||_1                    [otherwise]

        s.t.   α'w >= r_target   (always hard)
               1'w = 1,  w >= 0,  bounds,  groups

    Args:
        covar: Covariance matrix (N x N).
        constraints: Constraints with target_return, asset_returns, and
            optionally benchmark_weights.
        has_benchmark: If True, minimise TE variance; else absolute variance.
        solver: CVXPY solver name.
        verbose: If True, print CVXPY solver diagnostics.
        context: Rebalance label included in solver diagnostics.
        factorize_covar: Compute and use an explicit covariance square root.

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

    if has_benchmark and constraints.benchmark_weights is not None:
        w_b = constraints.benchmark_weights.to_numpy()
        risk_expr = cvx_covar_variance(
            active_weights=w - w_b,
            covar=covar_psd,
            covar_factorization=covar_factorization,
        )
    else:
        risk_expr = cvx_covar_variance(
            active_weights=w,
            covar=covar_psd,
            covar_factorization=covar_factorization,
        )

    objective_fun = risk_expr

    if constraints.weights_0 is not None and constraints.turnover_utility_weight is not None:
        # The shared utility leaf returns a negative reward adjustment for maximization.
        # Subtracting it preserves this solver's positive cost in a minimization objective.
        turnover_term = _make_cvx_total_turnover_penalty(constraints, w)
        objective_fun = objective_fun - turnover_term

    objective = cvx.Minimize(objective_fun)

    constraints_ = _set_cvx_utility_hard_constraints(
        constraints, w, covar=covar_psd, covar_factorization=covar_factorization)

    problem = cvx.Problem(objective, constraints_)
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

    return outcome
