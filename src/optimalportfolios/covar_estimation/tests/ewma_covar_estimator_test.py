"""Tests for the EWMA estimator's configuration branches and schedule guard.

Three paths through ``EwmaCovarEstimator`` had no coverage: the vol-normalised return variant on
both the current and the rolling entry points, the guard that refuses an empty rebalancing
schedule, and the open-ended ``time_period`` whose end is left to the data. Each is selected by
configuration rather than by input shape, so nothing in the default-configured suite reached them.
"""

import numpy as np
import pandas as pd
import pytest
import qis

from optimalportfolios.covar_estimation.covar_estimator import CovarEstimator
from optimalportfolios.covar_estimation.ewma_covar_estimator import (
    EwmaCovarEstimator,
    estimate_current_ewma_covar,
)


TICKERS = ["A", "B", "C"]


def _prices(periods: int = 520) -> pd.DataFrame:
    """Return a deterministic daily price panel with unequal asset volatilities."""
    rng = np.random.default_rng(140826)
    dates = pd.date_range("2021-01-01", periods=periods, freq="B")
    scales = np.array([0.004, 0.011, 0.020])
    returns = rng.normal(0.0002, 1.0, size=(periods, len(TICKERS))) * scales
    return pd.DataFrame(
        100.0 * np.exp(np.cumsum(returns, axis=0)), index=dates, columns=TICKERS,
    )


def test_current_and_rolling_match_pandas_on_complete_weekly_returns() -> None:
    """Check all entries at span 52, including the first eligible review."""
    prices = _prices().resample("W-WED").last().dropna()
    returns = np.log(prices).diff().iloc[1:]
    expected = returns.ewm(span=52).cov() * 52
    estimator = EwmaCovarEstimator(span=52)
    current = estimator.fit_current_covar(prices)
    np.testing.assert_allclose(current, expected.loc[prices.index[-1]], rtol=1e-10, atol=0)
    period = qis.TimePeriod(prices.index[0], prices.index[-1])
    rolling = estimator.fit_rolling_covars(prices, period)
    schedule = qis.generate_rebalancing_indicators(df=returns.iloc[1:], freq="QE")
    assert list(rolling) == list(schedule.index[schedule])
    for date, matrix in rolling.items():
        np.testing.assert_allclose(matrix, expected.loc[date], rtol=1e-10, atol=0)


@pytest.mark.parametrize("normalized", [False, True])
def test_marginal_variance_keeps_first_return_and_ragged_warmup(normalized: bool) -> None:
    """Late columns need two observations and a flat asset has zero risk."""
    prices = _prices().resample("W-WED").last().iloc[:8].copy()
    prices.iloc[:4, 1] = np.nan
    prices["C"] = 100.0
    expected = np.log(prices).diff().iloc[1:].ewm(span=52).var()
    for stop in (3, 6, 7, 8):
        current = estimate_current_ewma_covar(
            prices.iloc[:stop], is_apply_vol_normalised_returns=normalized, apply_an_factor=False,
        )
        np.testing.assert_allclose(np.diag(current), expected.iloc[stop - 2], rtol=1e-10)
        if stop <= 6:
            assert current.loc["B"].isna().all() and current["B"].isna().all()
        available = current.dropna(axis=0, how="all").dropna(axis=1, how="all")
        assert (available["C"] == 0).all()
        assert np.linalg.eigvalsh(available).min() >= -1e-14


def test_normalized_covariance_keeps_historical_correlations() -> None:
    """Only the reported marginal scales change on the normalized path."""
    prices = _prices().resample("W-WED").last()
    returns = np.log(prices).diff().iloc[1:]
    deviations = (returns - returns.ewm(span=52, adjust=False).mean()).iloc[1:]
    _, corr, _ = qis.compute_ewm_covar_tensor_vol_norm_returns(
        deviations.to_numpy(), span=52, is_corr=True, nan_backfill=qis.NanBackfill.ZERO_FILL,
    )
    std = returns.ewm(span=52).std()
    estimator = EwmaCovarEstimator(is_apply_vol_normalised_returns=True)
    period = qis.TimePeriod(prices.index[0], prices.index[-1])
    for date, actual in estimator.fit_rolling_covars(prices, period).items():
        scales = std.loc[date].to_numpy()
        expected = 52 * corr[deviations.index.get_loc(date)] * np.outer(scales, scales)
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("normalized", [False, True])
def test_raw_second_moments_keep_existing_kernels(normalized: bool) -> None:
    """With demeaning off, the existing QIS recursion and seed are unchanged."""
    prices = _prices().resample("W-WED").last()
    returns = qis.to_returns(prices, freq="W-WED", drop_first=True, is_log_returns=True,
                             is_first_zero=False).to_numpy()
    kwargs = dict(a=returns, span=52, nan_backfill=qis.NanBackfill.ZERO_FILL)
    if normalized:
        reference, _, _ = qis.compute_ewm_covar_tensor_vol_norm_returns(**kwargs)
    else:
        reference = qis.compute_ewm_covar_tensor(**kwargs)
    result = estimate_current_ewma_covar(
        prices, demean=False, is_apply_vol_normalised_returns=normalized, apply_an_factor=False,
    )
    np.testing.assert_array_equal(result, reference[-1])


def test_config_round_trips_through_the_shared_to_dict() -> None:
    """``CovarEstimator.to_dict`` reports every field needed to rebuild the estimator."""
    estimator = EwmaCovarEstimator(returns_freq="W-WED", span=52, rebalancing_freq="QE")

    config = estimator.to_dict()

    assert config["rebalancing_freq"] == "QE"
    assert config["span"] == 52
    assert EwmaCovarEstimator(**config) == estimator


def test_vol_normalised_returns_change_the_current_covariance() -> None:
    """The vol-normalised variant is a different estimator, not a no-op flag.

    Normalising by rolling volatility before the EWMA changes the correlation weighting across
    assets of unequal volatility, so the two variants must not agree on this fixture — if they did,
    the flag would not be reaching the estimator at all.
    """
    prices = _prices()

    plain = estimate_current_ewma_covar(prices=prices, returns_freq="W-WED", span=52)
    vol_normalised = estimate_current_ewma_covar(
        prices=prices, returns_freq="W-WED", span=52, is_apply_vol_normalised_returns=True,
    )

    assert list(plain.columns) == TICKERS
    assert list(vol_normalised.columns) == TICKERS
    assert np.all(np.isfinite(vol_normalised.to_numpy()))
    assert not np.allclose(plain.to_numpy(), vol_normalised.to_numpy())


def test_vol_normalised_returns_apply_on_the_rolling_path_too() -> None:
    """The rolling entry point honours the same flag as the current one."""
    prices = _prices()
    period = qis.TimePeriod(prices.index[260], prices.index[-1])

    covars = EwmaCovarEstimator(
        returns_freq="W-WED", span=52, rebalancing_freq="QE",
        is_apply_vol_normalised_returns=True,
    ).fit_rolling_covars(prices=prices, time_period=period)

    assert covars
    for covar in covars.values():
        assert list(covar.columns) == TICKERS
        assert np.all(np.isfinite(covar.to_numpy()))


def test_open_ended_time_period_runs_to_the_end_of_the_data() -> None:
    """A ``time_period`` with no end estimates through the last available date."""
    prices = _prices()
    open_ended = qis.TimePeriod(prices.index[260], None)

    covars = EwmaCovarEstimator(
        returns_freq="W-WED", span=52, rebalancing_freq="QE",
    ).fit_rolling_covars(prices=prices, time_period=open_ended)

    assert covars
    assert max(covars) <= prices.index[-1]
    assert max(covars) > prices.index[260]


def test_rebalancing_schedule_with_no_dates_is_refused() -> None:
    """A rebalancing frequency coarser than the sample raises instead of returning nothing.

    An empty schedule yields an empty covariance dict, which reads downstream as "no rebalancing
    was due" rather than "the configuration cannot produce one". The error names the sample period
    and the frequency so the mismatch is visible without instrumenting the caller.
    """
    prices = _prices(periods=40)
    period = qis.TimePeriod(prices.index[0], prices.index[-1])

    with pytest.raises(ValueError, match="rebalancing schedule is empty"):
        EwmaCovarEstimator(
            returns_freq="W-WED", span=12, rebalancing_freq="YE",
        ).fit_rolling_covars(prices=prices, time_period=period)


def test_ewma_estimator_is_a_covar_estimator() -> None:
    """The concrete estimator satisfies the shared interface it is dispatched through."""
    assert isinstance(EwmaCovarEstimator(), CovarEstimator)
