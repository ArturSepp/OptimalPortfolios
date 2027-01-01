"""
Portfolio optimisation using maximum diversification objective.

Maximises the diversification ratio:

    DR(w) = w'σ / sqrt(w'Σw)

where σ is the vector of asset volatilities (sqrt of diagonal of Σ) and
w'Σw is the portfolio variance.

Uses scipy SLSQP for the non-convex ratio objective.

References:
    Choueifaty Y. and Coignard Y. (2008),
    "Toward Maximum Diversification",
    The Journal of Portfolio Management, 35(1), 40-51.

    Sepp A. (2023),
    "Optimal Allocation to Cryptocurrencies in Diversified Portfolios",
    Risk, October 2023, pp. 1-6.
    Publisher: https://www.risk.net/cutting-edge/7957914/optimal-allocation-to-cryptocurrencies-in-diversified-portfolios
    Preprint: https://ssrn.com/abstract=4217841

Covariance and marginal volatilities must share one caller-supplied frequency; the objective is
scale-invariant and weights are dimensionless, with no annualisation performed in this module.
Main entry points are ``rolling_maximise_diversification``,
``wrapper_maximise_diversification``, and ``opt_maximise_diversification``. Boundary: covariance
estimation, policy definition, and reporting are external.
"""
# packages
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, minimize
from typing import List, Dict, Optional, Tuple

# optimalportfolios
from optimalportfolios.utils.portfolio_funcs import calculate_diversification_ratio
from optimalportfolios.utils.filter_nans import filter_covar_and_vectors_for_nans
from optimalportfolios.optimization.constraints import Constraints
from optimalportfolios.optimization.solver_diagnostics import (
    OptimizationOutcome, _store_rolling_outcome, _validate_scipy_outcome,
)
from optimalportfolios.optimization.config import OptimiserConfig
from optimalportfolios.utils.weights_drift import apply_drift_to_weights_0


def rolling_maximise_diversification(
        prices: pd.DataFrame,
        constraints: Constraints,
        covar_dict: Dict[pd.Timestamp, pd.DataFrame],
        optimiser_config: OptimiserConfig = OptimiserConfig(apply_total_to_good_ratio=True),
        outcomes: Optional[Dict[pd.Timestamp, OptimizationOutcome]] = None,
) -> pd.DataFrame:
    """
    Compute rolling maximum diversification portfolios.

    Args:
        prices: Asset price panel, used for column alignment and, when
            ``use_drifted_weights_0`` is set, to drift the previous weights to each date.
        constraints: Portfolio constraints.
        covar_dict: Pre-computed covariance matrices keyed by rebalancing date.
        optimiser_config: Solver configuration.
        outcomes: Optional dictionary to fill with solver outcomes by decision date.

    Returns:
        DataFrame of portfolio weights.

    References:
        Sepp, A. (2023). Optimal allocation to cryptocurrencies in diversified portfolios. Risk,
        October, 1–6. Preprint DOI 10.2139/ssrn.4217841. Four allocation methods.
        Publisher: https://www.risk.net/cutting-edge/7957914/optimal-allocation-to-cryptocurrencies-in-diversified-portfolios
    """
    weights = {}
    weights_0 = None
    prev_date = None
    for date, pd_covar in covar_dict.items():
        weights_0 = apply_drift_to_weights_0(
            weights_0=weights_0, prices=prices,
            prev_date=prev_date, date=date,
            use_drifted_weights_0=optimiser_config.use_drifted_weights_0,
        )
        weights_, outcome = _diversification_with_outcome(
            pd_covar=pd_covar, constraints=constraints, weights_0=weights_0,
            optimiser_config=optimiser_config, context=str(pd.Timestamp(date).date()))
        weights_0 = weights_
        prev_date = date
        weights[date] = weights_
        _store_rolling_outcome(outcomes, date, outcome, weights_, prices.columns)

    weights = pd.DataFrame.from_dict(weights, orient='index')
    weights = weights.reindex(columns=prices.columns).fillna(0.0)
    return weights


def wrapper_maximise_diversification(
        pd_covar: pd.DataFrame,
        constraints: Constraints,
        weights_0: pd.Series = None,
        optimiser_config: OptimiserConfig = OptimiserConfig(apply_total_to_good_ratio=True),
        context: str = ''
) -> pd.Series:
    """
    Single-date maximum diversification with NaN/zero-variance filtering.

    Args:
        pd_covar: Covariance matrix (N x N) as DataFrame.
        constraints: Portfolio constraints.
        weights_0: Previous-period weights for warm-start / fallback.
        optimiser_config: Solver configuration.

    Returns:
        Portfolio weights as pd.Series aligned to pd_covar.index.
    """
    weights, _ = _diversification_with_outcome(
        pd_covar, constraints, weights_0, optimiser_config, context)
    return weights


def _diversification_with_outcome(
        pd_covar: pd.DataFrame,
        constraints: Constraints,
        weights_0: Optional[pd.Series],
        optimiser_config: OptimiserConfig,
        context: str,
) -> Tuple[pd.Series, OptimizationOutcome]:
    """Filter the covariance, solve once and restore the original asset order."""
    vectors = None
    clean_covar, good_vectors = filter_covar_and_vectors_for_nans(pd_covar=pd_covar,
                                                                  vectors=vectors)

    if optimiser_config.apply_total_to_good_ratio:
        total_to_good_ratio = len(pd_covar.columns) / len(clean_covar.columns)
    else:
        total_to_good_ratio = None

    constraints1 = constraints.update_with_valid_tickers(context=context,
                                                         valid_tickers=clean_covar.columns.to_list(),
                                                         total_to_good_ratio=total_to_good_ratio,
                                                         weights_0=weights_0)

    outcome = _solve_diversification(
        clean_covar.to_numpy(), constraints1, verbose=optimiser_config.verbose, context=context)
    weights = pd.Series(outcome.weights, index=clean_covar.columns)
    return weights.reindex(index=pd_covar.columns).fillna(0.0), outcome


def opt_maximise_diversification(covar: np.ndarray,
                                 constraints: Constraints,
                                 verbose: bool = False,
                                 ftol: float = 1e-8,
                                 maxiter: int = 500,
                                 context: str = ''
                                 ) -> np.ndarray:
    """
    Maximise the diversification ratio via scipy SLSQP.

    Minimises (note sign flip):

        f(w) = -DR(w) = -w'σ / sqrt(w'Σw)

    Args:
        covar: Covariance matrix (N x N).
        constraints: Portfolio constraints.
        verbose: If True, print SLSQP solver diagnostics.
        ftol: Function tolerance for convergence.
        maxiter: Maximum number of SLSQP iterations.

    Returns:
        Optimal weights (N,). Falls back to weights_0 or zeros on failure.
    """
    return _solve_diversification(covar, constraints, verbose, ftol, maxiter, context).weights


def _solve_diversification(
        covar: np.ndarray,
        constraints: Constraints,
        verbose: bool,
        ftol: float = 1e-8,
        maxiter: int = 500,
        context: str = '',
) -> OptimizationOutcome:
    """Retain the SLSQP decision and the fallback source selected by validation."""
    n = covar.shape[0]
    x0 = np.ones(n) / n

    constraints_, bounds = constraints.set_scipy_constraints(covar=covar)
    res = minimize(max_diversification_objective, x0, args=[covar], method='SLSQP',
                   constraints=constraints_,
                   bounds=bounds,
                   options={'disp': verbose, 'ftol': ftol, 'maxiter': maxiter})
    if not res.success and res.status == 8:
        # status 8 (positive directional derivative for linesearch): the line search cannot improve
        # on the current point, which for this smooth objective happens next to the optimum when
        # rounding swamps the finite-difference gradient. Validate that point for feasibility like
        # a converged one rather than replacing it with the drifted fallback, which can breach caps
        res = OptimizeResult(res)
        res.success = True

    optimal_weights = res.x
    if res.success and optimal_weights is not None and constraints.is_long_only:
        # SLSQP can leave tiny negative weights; clip before validating
        optimal_weights = np.where(optimal_weights > 0.0, optimal_weights, 0.0)
    return _validate_scipy_outcome(
        optimal_weights, res, constraints, n, solver='SLSQP', context=context)


def max_diversification_objective(w: np.ndarray, pars: List[np.ndarray]) -> float:
    """Negative diversification ratio (for minimisation)."""
    covar = pars[0]
    return -calculate_diversification_ratio(w=w, covar=covar)
