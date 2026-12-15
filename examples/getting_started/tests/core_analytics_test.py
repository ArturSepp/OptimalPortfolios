"""Check the introduction with independent data, risk and timing references."""

import numpy as np
import pandas as pd

from examples.getting_started import core_analytics as lesson
from optimalportfolios.tests.data.multiasset import load_multiasset_data


def test_formation_data_and_no_lookahead():
    """A future shock cannot reach a decision, and momentum skips the latest month."""
    prices = load_multiasset_data().prices.loc[lesson.PRICE_START:lesson.PRICE_END, lesson.ASSETS]
    covars, scores, momentum = lesson.estimate_inputs(prices)
    date = max(covars)
    past = prices.loc[:date]
    np.testing.assert_allclose(momentum, np.log(past.iloc[-2] / past.iloc[-14]), atol=1e-12)
    assert scores.index.equals(prices.columns) and scores.notna().all()
    shocked = prices.copy()
    shocked.loc[shocked.index > date, lesson.ASSETS[0]] *= 2
    later, other_scores, other_momentum = lesson.estimate_inputs(shocked)
    pd.testing.assert_series_equal(other_scores, scores)
    pd.testing.assert_series_equal(other_momentum, momentum)
    pd.testing.assert_frame_equal(later[date], covars[date])
    first = min(covars)
    prefix, _, _ = lesson.estimate_inputs(prices.loc[:first])
    pd.testing.assert_frame_equal(prefix[first], covars[first])


def test_constraints_and_risk_from_the_same_sample():
    """Verify the binding group, an independent risk norm and quarterly decisions."""
    data = load_multiasset_data()
    prices = data.prices.loc[lesson.PRICE_START:lesson.PRICE_END, lesson.ASSETS]
    groups = data.group_data.loc[prices.columns]
    covars, scores, _ = lesson.estimate_inputs(prices)
    date = max(covars)
    limits, capped = lesson.allocation_limits(groups)
    allocations, risk = lesson.compare_allocations(covars[date], scores, date, limits, capped)
    np.testing.assert_allclose(allocations.sum(), 1., atol=1e-7, rtol=0)
    assert allocations.min().min() >= -1e-7 and allocations.max().max() <= .35 + 1e-7
    bonds = allocations.loc[groups.eq("Fixed Income")].sum()
    assert bonds["Min risk"] > .60
    np.testing.assert_allclose(bonds["Capped"], .60, atol=1e-6)
    assert bonds["Momentum"] <= .60 + 1e-7
    assert risk.loc["Capped", "volatility"] > risk.loc["Min risk", "volatility"]
    root = np.linalg.cholesky(covars[date].to_numpy())
    active = allocations["Momentum"] - allocations["Equal"]
    np.testing.assert_allclose(risk.loc["Momentum", "tracking error"],
                               np.linalg.norm(root.T @ active), atol=1e-12)
    assert 0 < risk.loc["Momentum", "tracking error"] <= .02 + 1e-7
    targets, nav = lesson.cost_comparison(prices, covars, capped)
    assert list(targets.index) == sorted(covars) and targets.index[-1] == date
    assert len(targets) == 31
    np.testing.assert_allclose(targets.iloc[-1], allocations["Capped"], atol=1e-6, rtol=0)
    assert (targets.loc[:, groups.eq("Fixed Income")].sum(axis=1) <= .60 + 1e-7).all()
    assert nav.index[0] == targets.index[0] and nav.index[-1] == prices.index[-1]
    assert nav.iloc[0].nunique() == 1
    assert nav.iloc[-1]["10 bp"] < nav.iloc[-1]["No cost"]
