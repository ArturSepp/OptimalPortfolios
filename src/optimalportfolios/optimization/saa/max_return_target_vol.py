"""
Return-maximising portfolio optimisation with a volatility constraint.

Solves the strategic asset allocation (SAA) problem:

    max_w  α'(w - w_b)                [if benchmark provided]
    max_w  α'w                        [if no benchmark]

    s.t.   (w - w_b)' Σ (w - w_b) <= σ²_max   [if benchmark: TE budget]
           w' Σ w <= σ²_max                     [if no benchmark: abs vol]
           ||w - w_0||_1 <= TO_max              (turnover limit, optional)
           1'w = 1                              (full investment)
           w >= 0                               (long-only, optional)
           w_min <= w <= w_max                  (weight bounds)
           group constraints                    (AC L1/L2 bands)

Two formulations are supported:

1. **Hard constraints** (``ConstraintEnforcementType.FORCED_CONSTRAINTS``):
   The volatility budget is enforced as a hard SOCP constraint.

2. **Utility penalties** (``ConstraintEnforcementType.UTILITY_CONSTRAINTS``):
   The variance, or the tracking-error variance with a benchmark, is penalised
   in the objective with weight ``tre_utility_weight``, and the turnover with
   ``turnover_utility_weight`` when ``weights_0`` is given. ``target_vol`` does
   not enter the solve, and its residual is soft, so it never rejects a result.

Both CVXPY formulations factor the filtered covariance once by default and
reuse the stabilized matrix and square root in risk terms and validation.

Reference:
    Sepp A., Ossa I., and Kastenholz M. (2026),
    "Robust Optimization of Strategic and Tactical Asset Allocation
    for Multi-Asset Portfolios",
    The Journal of Portfolio Management, 52(4), 86-120.
    Available at https://www.pm-research.com/content/iijpormgmt/52/4/86
"""
import warnings
from dataclasses import replace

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


def rolling_max_return_target_vol(prices: pd.DataFrame,
                                  expected_returns: pd.DataFrame,
                                  target_vols: pd.Series,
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
    Compute rolling return-maximising portfolios with a volatility budget.

    Args:
        prices: Asset price panel, used for column alignment and, when
            ``use_drifted_weights_0`` is set, to drift the previous weights to each date.
        expected_returns: Expected returns per asset, forward-filled to the keys
            of ``covar_dict``; dates before its first row get zero expected returns.
        target_vols: Maximum portfolio volatility, or tracking error with a
            benchmark, at each date, forward-filled to the keys of ``covar_dict``.
            Dates before its first entry get a missing target: with CVXPY 1.9 the
            solve raises ``ValueError``, which this function does not catch; with
            CVXPY 1.7 the solution fails validation and the date takes the
            ``validate_solution`` fallback (zeros without ``weights_0`` or a
            benchmark). Unused in utility mode.
        constraints: Portfolio constraints.
        benchmark_weights: Optional benchmark. None for absolute vol constraint.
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

    expected_returns = expected_returns.reindex(
        index=rebalancing_dates, method='ffill').fillna(0.0)
    target_vols = target_vols.reindex(index=rebalancing_dates, method='ffill')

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
        weights_, outcome = wrapper_max_return_target_vol(
            pd_covar=pd_covar,
            expected_returns=expected_returns.loc[date, :],
            target_vol=target_vols[date],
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


def wrapper_max_return_target_vol(pd_covar: pd.DataFrame,
                                  expected_returns: pd.Series,
                                  target_vol: float,
                                  constraints: Constraints,
                                  benchmark_weights: pd.Series = None,
                                  weights_0: pd.Series = None,
                                  rebalancing_indicators: pd.Series = None,
                                  optimiser_config: OptimiserConfig = OptimiserConfig(),
                                  context: str = ''
                                  ) -> Tuple[pd.Series, OptimizationOutcome]:
    """
    Single-date return maximisation with volatility budget.

    Args:
        pd_covar: Covariance matrix (N x N) as DataFrame.
        expected_returns: Expected returns per asset (α = CMAs).
        target_vol: Maximum portfolio volatility, or tracking error with a
            benchmark, as a hard constraint in the default forced mode. In
            utility mode it is unused: the variance is penalised with
            ``constraints.tre_utility_weight`` instead.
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
    vectors = dict(expected_returns=expected_returns)
    clean_covar, good_vectors = filter_covar_and_vectors_for_nans(
        pd_covar=pd_covar, vectors=vectors)

    if optimiser_config.apply_total_to_good_ratio:
        total_to_good_ratio = len(pd_covar.columns) / len(clean_covar.columns)
    else:
        total_to_good_ratio = None

    valid_tickers = clean_covar.columns.to_list()

    # expected returns: fill NaN with 0 so they don't break the objective
    er_clean = expected_returns.reindex(index=valid_tickers)
    nan_er = er_clean.index[er_clean.isna()].tolist()
    if nan_er:
        warnings.warn(f"NaN expected returns for {nan_er}, setting to 0")
        er_clean = er_clean.fillna(0.0)

    # wire vol budget into constraints based on benchmark presence
    if benchmark_weights is not None:
        constraints1 = constraints.update_with_valid_tickers(context=context,
            valid_tickers=valid_tickers,
            total_to_good_ratio=total_to_good_ratio,
            weights_0=weights_0,
            benchmark_weights=benchmark_weights,
            rebalancing_indicators=rebalancing_indicators)
        # override TE constraint with target_vol
        constraints1 = replace(
            constraints1,
            tracking_err_vol_constraint=target_vol,
        )
    else:
        constraints1 = constraints.update_with_valid_tickers(context=context,
            valid_tickers=valid_tickers,
            total_to_good_ratio=total_to_good_ratio,
            weights_0=weights_0,
            rebalancing_indicators=rebalancing_indicators)
        # The wrapper target is a forced-mode input only. In utility mode
        # preserve the caller's explicit absolute cap, including None.
        if constraints.constraint_enforcement_type != ConstraintEnforcementType.UTILITY_CONSTRAINTS:
            constraints1 = replace(constraints1, max_target_portfolio_vol_an=target_vol)

    alphas_np = er_clean.to_numpy()

    if constraints.constraint_enforcement_type == ConstraintEnforcementType.UTILITY_CONSTRAINTS:
        outcome = cvx_max_return_target_vol_utility(
            covar=clean_covar.to_numpy(),
            alphas=alphas_np,
            constraints=constraints1,
            has_benchmark=benchmark_weights is not None,
            solver=optimiser_config.solver,
            verbose=optimiser_config.verbose,
            context=context,
            factorize_covar=optimiser_config.factorize_covar)
    else:
        outcome = cvx_max_return_target_vol(
            covar=clean_covar.to_numpy(),
            alphas=alphas_np,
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


def cvx_max_return_target_vol(covar: np.ndarray,
                               alphas: np.ndarray,
                               constraints: Constraints,
                               has_benchmark: bool = False,
                               solver: str = 'CLARABEL',
                               verbose: bool = False,
                               context: str = '',
                               factorize_covar: bool = True,
                               ) -> OptimizationOutcome:
    """
    Maximise expected return subject to a hard volatility constraint.

    Args:
        covar: Covariance matrix (N x N).
        alphas: Expected return vector (N,).
        constraints: Constraints with vol budget already injected.
        has_benchmark: If True, objective is active return α'(w - w_b).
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
        objective_fun = alphas.T @ (w - w_b)
    else:
        objective_fun = alphas.T @ w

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
        # constraint geometry is numerically degenerate -- e.g. a tight volatility target on a
        # difficult covariance. Route this into the same fallback path as an honestly-reported
        # infeasibility instead of propagating and killing the run.
        w.value = None
        solved_status = 'solver_error'

    outcome = validate_solution(
        w.value, solved_status, constraints, n, solver=solver, context=context,
        covar=solver_covar, covar_factorization=covar_factorization)

    return outcome


def cvx_max_return_target_vol_utility(covar: np.ndarray,
                                       alphas: np.ndarray,
                                       constraints: Constraints,
                                       has_benchmark: bool = False,
                                       solver: str = 'CLARABEL',
                                       verbose: bool = False,
                                       context: str = '',
                                       factorize_covar: bool = True,
                                       ) -> OptimizationOutcome:
    """
    Maximise return with volatility and turnover penalties.

    Args:
        covar: Covariance matrix (N x N).
        alphas: Expected return vector (N,).
        constraints: Constraints with penalty weights.
        has_benchmark: If True, use benchmark-relative formulation.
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
        constraints1 = constraints.copy()
        objective_fun, constraints_ = constraints1.set_cvx_utility_objective_constraints(
            w=w,
            alphas=alphas,
            covar=covar_psd,
            covar_factorization=covar_factorization,
        )
    else:
        objective_fun = alphas.T @ w

        if constraints.tre_utility_weight is not None:
            portfolio_variance = cvx_covar_variance(
                active_weights=w,
                covar=covar_psd,
                covar_factorization=covar_factorization,
            )
            objective_fun = (
                objective_fun - constraints.tre_utility_weight * portfolio_variance)

        if constraints.weights_0 is not None and constraints.turnover_utility_weight is not None:
            turnover_term = _make_cvx_total_turnover_penalty(constraints, w)
            objective_fun = objective_fun + turnover_term

        constraints_ = _set_cvx_utility_hard_constraints(
            constraints, w, covar=covar_psd, covar_factorization=covar_factorization)

    objective = cvx.Maximize(objective_fun)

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
