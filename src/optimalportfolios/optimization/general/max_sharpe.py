"""
Maximum Sharpe ratio portfolio optimisation.

Maximises the Sharpe ratio:

    SR(w) = μ'w / sqrt(w'Σw)

where μ is the vector of expected returns and Σ is the covariance matrix.
The maximum Sharpe portfolio is the tangency portfolio on the mean-variance
efficient frontier of the supplied μ. The solver subtracts no risk-free rate,
and the solution is not invariant to one: pass excess returns when the
excess-return Sharpe ratio is intended. In ``docs/mean_variance_objectives.md``
adding 2% to every mean raises the government-bond weight from 28.5% to 54.7%.

The fractional (ratio) objective is non-convex, but admits an exact convex
reformulation via the Charnes-Cooper transformation: introduce auxiliary
variables (y, k) with y = k*w and k ≥ 0 (the code imposes k >= 0; a long-only
book rules out k = 0), and solve the equivalent SOCP:

    min_y  y'Σy   s.t.  μ'y = c,  constraints(y, k)

then recover w* = y / k. Only the exposure, per-asset, group-allocation,
return-floor and signed ``linear_constraints`` rows are rescaled by k; any
other row is compiled on y, not on w. For a
long-only book with only those rows and a feasible portfolio of positive
expected return, this yields the global optimum without the initialisation
sensitivity of direct ratio optimisation.

Uses CVXPY with pre-computed covariance matrices from any CovarEstimator.
For the fixed-exposure CVXPY path, the filtered covariance is factorized once
and reused in the objective, compatible constraints, and validation. Variable
exposure continues to use the SciPy ratio formulation and ignores this option.
Expected returns are provided externally (e.g., from a CMA model) and
forward-filled to the rebalancing schedule.

Reference:
    Cornuejols G. and Tütüncü R. (2007),
    "Optimization Methods in Finance",
    Cambridge University Press, Section 8.3.

    Charnes A. and Cooper W.W. (1962),
    "Programming with Linear Fractional Functionals",
    Naval Research Logistics Quarterly, 9(3-4), 181-186.

Expected returns and covariance must use consistent caller-supplied annualisation; weights are
dimensionless and this module performs no frequency conversion. Main entry points are
``rolling_maximize_portfolio_sharpe``, ``wrapper_maximize_portfolio_sharpe``, and
``cvx_maximize_portfolio_sharpe``. Boundary: expected-return and covariance estimation, policy
design, and reporting are outside this solver.
"""
import numpy as np
import pandas as pd
import cvxpy as cvx
from typing import Dict, Tuple, Optional

from optimalportfolios.utils.filter_nans import filter_covar_and_vectors_for_nans
from optimalportfolios.optimization.constraints import Constraints, cvx_covar_variance
from optimalportfolios.optimization.covar_factorization import factorize_covariance
from optimalportfolios.optimization.solver_diagnostics import (
    _store_rolling_outcome,
    OptimizationOutcome,
    validate_solution,
)
from optimalportfolios.optimization.config import OptimiserConfig
from optimalportfolios.utils.weights_drift import apply_drift_to_weights_0


def rolling_maximize_portfolio_sharpe(prices: pd.DataFrame,
                                      expected_returns: pd.DataFrame,
                                      constraints: Constraints,
                                      covar_dict: Dict[pd.Timestamp, pd.DataFrame],
                                      optimiser_config: OptimiserConfig = OptimiserConfig(
                                          apply_total_to_good_ratio=True),
                                      outcomes: Optional[
                                          Dict[pd.Timestamp, OptimizationOutcome]
                                      ] = None,
                                      ) -> pd.DataFrame:
    """
    Maximise portfolio Sharpe ratio at each rebalancing date.

    Args:
        prices: Asset price panel, used for column alignment and, when
            ``use_drifted_weights_0`` is set, to drift the previous weights to each date.
        expected_returns: Expected returns per asset. Forward-filled to
            rebalancing dates.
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
    rebalancing_dates = list(covar_dict.keys())
    expected_returns = expected_returns.reindex(index=rebalancing_dates, method='ffill')

    tickers = prices.columns.to_list()
    weights = {}
    weights_0 = None
    prev_date = None
    for date, pd_covar in covar_dict.items():
        weights_0 = apply_drift_to_weights_0(
            weights_0=weights_0, prices=prices,
            prev_date=prev_date, date=date,
            use_drifted_weights_0=optimiser_config.use_drifted_weights_0,
        )
        weights_, outcome = wrapper_maximize_portfolio_sharpe(
            pd_covar=pd_covar,
            means=expected_returns.loc[date, :],
            constraints=constraints,
            weights_0=weights_0,
            optimiser_config=optimiser_config,
            context=str(pd.Timestamp(date).date()))
        weights_0 = weights_
        prev_date = date
        weights[date] = weights_
        _store_rolling_outcome(outcomes, date, outcome, weights_, prices.columns)

    weights = pd.DataFrame.from_dict(weights, orient='index')
    weights = weights.reindex(columns=tickers).fillna(0.0)
    return weights


def wrapper_maximize_portfolio_sharpe(pd_covar: pd.DataFrame,
                                      means: pd.Series,
                                      constraints: Constraints,
                                      weights_0: pd.Series = None,
                                      optimiser_config: OptimiserConfig = OptimiserConfig(
                                          apply_total_to_good_ratio=True),
                                      context: str = ''
                                      ) -> Tuple[pd.Series, OptimizationOutcome]:
    """
    Single-date maximum Sharpe with NaN/zero-variance filtering.

    Args:
        pd_covar: Covariance matrix (N x N) as DataFrame.
        means: Expected returns per asset.
        constraints: Portfolio constraints.
        weights_0: Previous-period weights: the turnover baseline and the
            fallback. The solver is not warm-started from them.
        optimiser_config: Solver configuration.
        context: Rebalance label included in solver diagnostics.

    Returns:
        Portfolio weights and the structured solver outcome.
    """
    vectors = dict(means=means)
    clean_covar, good_vectors = filter_covar_and_vectors_for_nans(
        pd_covar=pd_covar, vectors=vectors, drop_non_finite_vectors=True)

    if optimiser_config.apply_total_to_good_ratio:
        total_to_good_ratio = len(pd_covar.columns) / len(clean_covar.columns)
    else:
        total_to_good_ratio = None

    constraints1 = constraints.update_with_valid_tickers(
        context=context, valid_tickers=clean_covar.columns.to_list(),
        total_to_good_ratio=total_to_good_ratio,
        weights_0=weights_0)

    outcome = cvx_maximize_portfolio_sharpe(
        covar=clean_covar.to_numpy(),
        means=good_vectors['means'].to_numpy(),
        constraints=constraints1,
        solver=optimiser_config.solver,
        verbose=optimiser_config.verbose,
        context=context,
        factorize_covar=optimiser_config.factorize_covar)
    weights = outcome.weights
    weights[np.isinf(weights)] = 0.0
    weights = pd.Series(weights, index=clean_covar.index)
    weights = weights.reindex(index=pd_covar.index).fillna(0.0)
    return weights, outcome


def cvx_maximize_portfolio_sharpe(covar: np.ndarray,
                                  means: np.ndarray,
                                  constraints: Constraints,
                                  verbose: bool = False,
                                  solver: str = 'CLARABEL',
                                  context: str = '',
                                  factorize_covar: bool = True,
                                  ) -> OptimizationOutcome:
    """
    Maximise the Sharpe ratio via the Charnes-Cooper transformation.

    The Charnes-Cooper transformation introduces z = [y; k] where y = k*w
    and k ≥ 0 (imposed as k >= 0). Setting μ'y = c, with c = max_exposure,
    pins the scale and converts the problem to:

        min_z  y'Σy   s.t.  μ'y = c,  constraints(y, k)

    The optimal weights are recovered as w* = y / k. Only the exposure,
    per-asset (``min_weights``, ``max_weights``), group-allocation, return-floor
    and signed ``linear_constraints`` rows are compiled with ``exposure_scaler=k``;
    every other row of ``Constraints``, such as a volatility cap, a turnover or a
    tracking-error limit, is compiled on y = k*w, not on w.

    The transformation requires a fixed-sum equality constraint on portfolio
    exposure (max_exposure == min_exposure). Whenever max_exposure !=
    min_exposure, for a long-only or a long-short book alike, the function
    instead maximises the ratio directly with scipy SLSQP, which handles an
    exposure band at the cost of non-convexity.

    Args:
        covar: Covariance matrix (N x N).
        means: Expected returns vector (N,).
        constraints: Portfolio constraints.
        verbose: If True, print CVXPY solver diagnostics.
        solver: CVXPY solver name (used only for Charnes-Cooper path).
        context: Rebalance label included in solver diagnostics.
        factorize_covar: Use one controlled covariance square root on the
            fixed-exposure CVXPY path. Ignored by the SLSQP route.

    Returns:
        Structured outcome containing safe weights and diagnostics.

    References:
        Sepp, A. and Kastenholz, M. (2027). The Convexity Premium of Portfolio Overlays. Journal
        of Investment Management, 25(1), forthcoming. Coverage-floor allocation.
    """
    if constraints.max_exposure != constraints.min_exposure:
        # exposure band, long-only or long-short: Charnes-Cooper requires equality sum constraint
        return _scipy_maximize_sharpe(covar=covar, means=means,
                                      constraints=constraints, verbose=verbose,
                                      context=context)
    else:
        return _cvx_maximize_sharpe_charnes_cooper(covar=covar, means=means,
                                                    constraints=constraints,
                                                    verbose=verbose, solver=solver,
                                                    context=context,
                                                    factorize_covar=factorize_covar)


def _cvx_maximize_sharpe_charnes_cooper(covar: np.ndarray,
                                         means: np.ndarray,
                                         constraints: Constraints,
                                         verbose: bool = False,
                                         solver: str = 'CLARABEL',
                                         context: str = '',
                                         factorize_covar: bool = True,
                                         ) -> OptimizationOutcome:
    """Solve the fixed-exposure Charnes-Cooper formulation.

    Args:
        covar: Raw covariance matrix.
        means: Expected-return vector.
        constraints: Ticker-aligned fixed-exposure constraints.
        verbose: Forward solver output when True.
        solver: CVXPY solver name.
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
    covar_psd = cvx.psd_wrap(solver_covar)
    n = raw_covar.shape[0]
    z = cvx.Variable(n+1)
    w = z[:n]
    k = z[n]

    objective = cvx.Minimize(cvx_covar_variance(
        active_weights=w,
        covar=covar_psd,
        covar_factorization=covar_factorization,
    ))
    constraints_ = constraints.set_cvx_all_constraints(
        w=w,
        covar=covar_psd,
        exposure_scaler=k,
        covar_factorization=covar_factorization,
    )
    constraints_ += [means.T @ w == constraints.max_exposure]
    constraints_ += [k >= 0]

    problem = cvx.Problem(objective, constraints_)
    try:
        problem.solve(verbose=verbose, solver=solver)
        solved_status = problem.status
    except cvx.error.SolverError:
        # CLARABEL (and other backends) can raise rather than return a status when the
        # constraint geometry is numerically degenerate. Route this into the same fallback path
        # as an honestly-reported infeasibility instead of propagating and killing the run.
        z.value = None
        solved_status = 'solver_error'

    optimal_weights = z.value
    if optimal_weights is not None:
        optimal_weights = optimal_weights[:n] / optimal_weights[n]
    outcome = validate_solution(
        optimal_weights, solved_status, constraints, n, solver=solver, context=context,
        covar=solver_covar, covar_factorization=covar_factorization)

    return outcome


def _scipy_maximize_sharpe(covar: np.ndarray,
                            means: np.ndarray,
                            constraints: Constraints,
                            verbose: bool = False,
                            context: str = ''
                            ) -> OptimizationOutcome:
    """Direct Sharpe-ratio maximisation via SciPy SLSQP when min_exposure != max_exposure.

    Args:
        covar: Asset covariance matrix.
        means: Expected asset returns.
        constraints: Portfolio constraints translated to SciPy form.
        verbose: Display SLSQP iteration output when True.
        context: Rebalance label included in solution diagnostics.

    Returns:
        Structured outcome containing safe weights and diagnostics.
    """
    from scipy.optimize import minimize

    n = covar.shape[0]
    x0 = np.ones(n) / n

    def neg_sharpe(w):
        """Negative portfolio Sharpe ratio, flat at zero vol so SLSQP stays finite."""
        port_ret = means @ w
        port_vol = np.sqrt(w @ covar @ w)
        if port_vol < 1e-12:
            return 0.0
        return -port_ret / port_vol

    constraints_, bounds = constraints.set_scipy_constraints(covar=covar)
    res = minimize(neg_sharpe, x0, method='SLSQP',
                   constraints=constraints_,
                   bounds=bounds,
                   options={'disp': verbose, 'ftol': 1e-10, 'maxiter': 500})

    optimal_weights = res.x
    status = 'optimal' if res.success else 'solver_error'
    outcome = validate_solution(
        optimal_weights, status, constraints, n, solver='SLSQP', context=context,
        covar=covar)

    return outcome
