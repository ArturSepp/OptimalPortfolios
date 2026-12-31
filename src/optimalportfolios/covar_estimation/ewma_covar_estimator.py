"""EWMA covariance estimation from sampled log-return prices.

QIS supplies the return, mean and covariance calculations; this module adds
the estimator interface and selects current or scheduled covariance states.
By default the QIS kernel centers on the current weighted mean and adjusts
the divisor for estimating that mean. With demeaning off it keeps the
zero-seeded second moment. Neither variant applies identity shrinkage.

Span counts return observations and sets decay as 1 - 2 / (span + 1).
It is neither a half-life nor a hard lookback. Class outputs are annualized
using the sampled return index; rebalancing_freq only selects output dates.
Both kernels use only observations through the reporting date.

See docs/covariance_estimators.md in the source checkout for the methodology,
units and timing qualifications. Portfolio weights, objectives and reports
belong to downstream layers.

Usage:
    >>> import numpy as np
    >>> import pandas as pd
    >>> dates = pd.date_range('2020-01-01', periods=260, freq='W-WED')
    >>> drift = np.exp(0.0004 * np.arange(260))
    >>> prices = pd.DataFrame({'A': 100.0 * drift,
    ...                        'B': 100.0 * drift * (1.0 + 0.02 * np.sin(np.arange(260) / 8.0)),
    ...                        'C': 100.0 / drift}, index=dates)
    >>> estimator = EwmaCovarEstimator(returns_freq='W-WED', span=52, rebalancing_freq='QE')
    >>> covar = estimator.fit_current_covar(prices=prices)
    >>> covar.shape
    (3, 3)
    >>> list(covar.columns)
    ['A', 'B', 'C']
    >>> bool(np.allclose(covar, covar.T))  # a covariance matrix is symmetric
    True
    >>> bool((np.diag(covar) > 0.0).all())  # and carries positive variances
    True
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import qis as qis
from typing import Optional, Dict
from dataclasses import dataclass

from optimalportfolios.covar_estimation.covar_estimator import CovarEstimator
from optimalportfolios.covar_estimation.utils import compute_returns_from_prices


def _covariance_tensor(returns: pd.DataFrame, span: int, demean: bool,
                       normalized: bool) -> np.ndarray:
    """Return per-observation covariances on the full sampled return index."""
    x = returns.to_numpy(dtype=float, na_value=np.nan) if demean else returns.to_numpy()
    policy = qis.NanBackfill.ZERO_FILL
    if not normalized or (demean and len(x) < 2):
        return qis.compute_ewm_covar_tensor(
            a=x, span=span, nan_backfill=policy,
            mean_adj_type=qis.MeanAdjType.EWMA if demean else qis.MeanAdjType.NONE,
        )
    if not demean:
        return qis.compute_ewm_covar_tensor_vol_norm_returns(
            a=x, span=span, nan_backfill=policy,
        )[0]

    # Only the historical correlation uses contemporaneous deviations and
    # excludes the first row. Estimate both marginal risks on all raw returns.
    deviations = qis.compute_rolling_mean_adj(returns, span=span).iloc[1:]
    _, corr, _ = qis.compute_ewm_covar_tensor_vol_norm_returns(
        a=deviations.to_numpy(dtype=float, na_value=np.nan), span=span,
        nan_backfill=policy, is_corr=True,
    )
    vol = qis.compute_ewm_vol(x, span=span, mean_adj_type=qis.MeanAdjType.EWMA)
    # A reset removes cross-dependence. Zero volatility gives a zero row,
    # while unavailable marginal risks propagate NaN through both axes.
    np.nan_to_num(corr, copy=False, nan=0.0)
    diagonal = np.arange(x.shape[1])
    corr[:, diagonal, diagonal] = 1.0
    corr *= vol[1:, :, None]
    corr *= vol[1:, None, :]
    return np.concatenate((np.full((1, x.shape[1], x.shape[1]), np.nan), corr))


def estimate_current_ewma_covar(prices: pd.DataFrame,
                                returns_freq: str = 'W-WED',
                                span: int = 52,
                                is_apply_vol_normalised_returns: bool = False,
                                demean: bool = True,
                                apply_an_factor: bool = True,
                                factor_return_types: Optional[dict] = None,
                                **kwargs
                                ) -> pd.DataFrame:
    """Estimate the final QIS EWMA covariance from the supplied price history.

    The first price difference is empty. All subsequent observations enter
    the QIS kernel. Demeaned estimates need two finite returns per asset and
    use observed weights. Raw second moments retain zero initialization and
    the ZERO_FILL reset policy.

    This is a full-panel current fit. Slice prices first for a historical cutoff.
    Volatility normalization uses the QIS kernel that, since qis 5.31.0, seeds each
    volatility with its column's first finite squared return, not a full-array statistic.

    Args:
        prices: Date-by-ticker price panel with an ordered DatetimeIndex. Prices
            should represent the intended total-return convention.
        returns_freq: Frequency for sampling log returns, default 'W-WED'.
        span: EWMA span in sampled return observations. Decay is
            1 - 2 / (span + 1); span is not a half-life or a fixed window length.
        is_apply_vol_normalised_returns: Select the QIS normalized-return kernel,
            which reconstructs covariance using EWMA volatilities. This does not
            shrink covariance toward an identity matrix.
        demean: Estimate the mean and adjust the observed-weight divisor in QIS.
            False estimates second moments about zero.
        apply_an_factor: Multiply by the annualization factor inferred from the
            sampled return index. False leaves per-observation covariance units.
        factor_return_types: Optional exact per-column QIS return types; None retains log returns.
        **kwargs: Accepted for compatibility but not read or forwarded by this helper.

    Returns:
        Square covariance DataFrame on the price tickers, using the last sampled
        return state. Units are fractional log-return squared, annualized when
        apply_an_factor is True.
    """
    returns = compute_returns_from_prices(
        prices=prices, returns_freq=returns_freq, demean=False,
        span=span, factor_return_types=factor_return_types,
    )
    covar_t = _covariance_tensor(returns, span, demean, is_apply_vol_normalised_returns)[-1]
    if apply_an_factor:
        an_factor = qis.infer_annualisation_factor_from_df(data=returns)
    else:
        an_factor = 1.0
    current_covar = pd.DataFrame(an_factor * covar_t, columns=returns.columns,
                                 index=returns.columns)
    return current_covar


@dataclass
class EwmaCovarEstimator(CovarEstimator):
    """Configure current and rolling EWMA covariance estimates through QIS.

    By default QIS estimates the current weighted mean and divides the centered
    sum by W - Q/W, where W and Q sum the observed weights and their squares.
    The normalized variant preserves the correlation of normalized deviations
    and uses the same marginal variances. The class applies no identity shrinkage.

    Current fits use all supplied prices. Rolling fits compute the full tensor
    and select return-grid observations. Since qis 5.31.0 the normalized-return
    option seeds each volatility with its column's first finite squared return, so
    with either kernel later data change no earlier rolling estimate. See
    docs/covariance_estimators.md for the timing qualifications.

    Attributes:
        rebalancing_freq: Inherited calendar frequency selecting rolling outputs,
            default 'QE'. It does not control return sampling.
        returns_freq: Log-return sampling cadence, default 'W-WED'.
        span: EWMA span in return observations, default 52. Decay is
            1 - 2 / (span + 1); this is not a half-life or hard lookback.
        is_apply_vol_normalised_returns: Use the QIS normalized-return covariance
            kernel instead of the ordinary recursion.
        demean: Estimate covariance from the first genuine return with a fitted
            weighted mean. False retains the zero-seeded raw second moment.

    Example:
        >>> import numpy as np
        >>> import pandas as pd
        >>> import qis
        >>> dates = pd.date_range('2020-01-01', periods=260, freq='W-WED')
        >>> drift = np.exp(0.0004 * np.arange(260))
        >>> prices = pd.DataFrame({'A': 100.0 * drift, 'B': 100.0 / drift}, index=dates)
        >>> estimator = EwmaCovarEstimator(returns_freq='W-WED', span=52, rebalancing_freq='QE')

        One matrix per rebalancing date in the period, keyed by that date:

        >>> time_period = qis.TimePeriod(dates[104], dates[-1])
        >>> covar_dict = estimator.fit_rolling_covars(prices=prices, time_period=time_period)
        >>> len(covar_dict)
        12
        >>> all(covar.shape == (2, 2) for covar in covar_dict.values())
        True

        `fit_current_covar` is the same estimate at the end of the panel only:

        >>> estimator.fit_current_covar(prices=prices).shape
        (2, 2)
    """
    returns_freq: str = 'W-WED'
    span: int = 52
    is_apply_vol_normalised_returns: bool = False
    demean: bool = True

    def fit_current_covar(self,
                          prices: pd.DataFrame,
                          ) -> pd.DataFrame:
        """Return annualized EWMA covariance at the final sampled return date.

        Uses the entire supplied panel with the estimator's return cadence, span,
        demeaning and normalization settings. rebalancing_freq has no effect on
        this current fit. Slice prices explicitly for a historical cutoff.

        Args:
            prices: Ordered date-by-ticker price panel in the intended return convention.

        Returns:
            Square covariance DataFrame with price tickers on both axes, in annual
            fractional log-return-squared units inferred from the sampled return index.
        """
        return estimate_current_ewma_covar(
            prices=prices,
            returns_freq=self.returns_freq,
            span=self.span,
            is_apply_vol_normalised_returns=self.is_apply_vol_normalised_returns,
            demean=self.demean,
            apply_an_factor=True
        )

    def fit_rolling_covars(self,
                           prices: pd.DataFrame,
                           time_period: qis.TimePeriod,
                           rebalancing_freq: Optional[str] = None,
                           ) -> Dict[pd.Timestamp, pd.DataFrame]:
        """Select annualized EWMA matrices on the sampled-return rebalance grid.

        The method computes one full covariance tensor before selecting QIS
        rebalancing indicators within time_period, inclusively. History before the
        start still contributes to estimation. The end date filters outputs without
        truncating inputs; both kernels are causal recursions (since qis 5.31.0 for
        the normalized-return option), so each selected matrix equals a current fit
        on the prices through its date.

        This schedule uses return-grid observations and need not match the calendar
        keys produced by factormodels.FactorCovarEstimator. Returned dates do not establish when
        the source observations became available.

        Args:
            prices: Ordered date-by-ticker price history for sampling and estimation.
            time_period: Output-selection bounds, with a required start and optional end.
                Bounds are localized to the sampled return index's timezone.
            rebalancing_freq: Optional override for the inherited output frequency.
                None uses self.rebalancing_freq.

        Returns:
            Dictionary from selected return-grid dates to annual covariance DataFrames
            with price tickers on both axes. If the global schedule exists but no
            selected date falls in time_period, the dictionary is empty.

        Raises:
            ValueError: If the sampled return history has no rebalance indicator at
                the effective frequency.
        """
        freq = rebalancing_freq or self.rebalancing_freq

        returns = compute_returns_from_prices(
            prices=prices, returns_freq=self.returns_freq, demean=False, span=self.span,
        )
        covar_tensor = _covariance_tensor(
            returns, self.span, self.demean, self.is_apply_vol_normalised_returns,
        )

        # The first return contributes to estimation. Keep the existing review
        # calendar, which starts on the second return when a mean is fitted.
        offset = int(self.demean)
        rebalancing_schedule = qis.generate_rebalancing_indicators(
            df=returns.iloc[offset:], freq=freq,
        )
        if np.all(rebalancing_schedule == False):  # noqa: E712
            raise ValueError(
                f"rebalancing schedule is empty for return period "
                f"{qis.get_time_period(df=returns).to_str()} and rebalancing_freq={freq}"
            )

        tickers = prices.columns.to_list()
        an_factor = qis.infer_annualisation_factor_from_df(data=returns)
        start_date = time_period.start.tz_localize(tz=returns.index.tz)
        if time_period.end is not None:
            end_date = time_period.end.tz_localize(tz=returns.index.tz)
        else:
            end_date = None

        covars: Dict[pd.Timestamp, pd.DataFrame] = {}
        for idx, (date, is_rebal) in enumerate(rebalancing_schedule.items(), start=offset):
            if is_rebal and date >= start_date and (end_date is None or date <= end_date):
                covar_t = covar_tensor[idx]
                covars[date] = pd.DataFrame(an_factor * covar_t, index=tickers, columns=tickers)

        return covars
# `estimate_rolling_ewma_covar` used to be defined here. It was an independent reimplementation of
# `qis.estimate_rolling_ewma_covar`, which this package already depends on and which qis documents
# in its core API: two same-named estimators with near-identical signatures, one package depending
# on the other, free to drift apart without anything failing. The name is re-exported from qis so
# that callers are unaffected. See CHANGELOG 6.6.0 for the measured difference between the two.
from qis import estimate_rolling_ewma_covar  # noqa: F401,E402
