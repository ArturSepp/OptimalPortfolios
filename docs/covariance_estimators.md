---
myst:
  html_meta:
    description: >-
      EWMA covariance and the shared covariance-estimator contract in OptimalPortfolios: return
      conventions, the EWMA recursion, annualization, point-in-time inputs and executable
      examples; the sparse factor estimator has its own page.
---

# Covariance estimators

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-15](https://github.com/ArturSepp/OptimalPortfolios/commit/fb8848d327c0585eaf0933dba6137ec6b8338bbf)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

A covariance estimator summarizes the scale and joint variation of asset returns.
OptimalPortfolios provides direct EWMA and sparse factor estimators with a shared output:
one labeled asset covariance matrix, or a dictionary of matrices keyed by decision date.
This page covers the EWMA estimator and that shared contract; the factor estimator is described
in [Factor covariance with HCGL](factor_covariance_hcgl.md).

## Overview

### Estimator choice

Choose a model from the available history, return cadence and intended risk structure.
A common covariance interface does not mean every optimizer needs only covariance:
some objectives also require expected returns, signals, benchmarks or other inputs.

| Estimator | Appropriate model | Main qualification |
|---|---|---|
| `EwmaCovarEstimator` | A direct estimate for assets sampled at one return frequency. | A short history or wide universe can produce a noisy or singular matrix. |
| `FactorCovarEstimator` | Sparse factor exposures, frequency-specific asset buckets, or an HCGL risk model; see [Factor covariance with HCGL](factor_covariance_hcgl.md). | Requires factor prices, a configured `LassoModel` and sufficient history in every bucket. |

OptimalPortfolios orchestrates return alignment, fitting dates and annualization.
[qis](https://github.com/ArturSepp/QuantInvestStrats) supplies return conversion, EWMA kernels and
calendar utilities ([citation](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff)).
[factorlasso](https://github.com/ArturSepp/FactorLasso) supplies the sparse regression, clustering
and factor decomposition containers of the factor estimator
([citation](https://github.com/ArturSepp/FactorLasso/blob/main/CITATION.cff)).

## Inputs, notation, and assumptions

| Convention | This article |
|---|---|
| Return basis | Log returns: `EwmaCovarEstimator` takes log differences of prices sampled at `returns_freq` |
| Estimation grid | Weekly Wednesdays (`"W-WED"`, the default `returns_freq`) with span 52 in the direct example; month ends (`"ME"`) with span 3 in the three-observation example |
| Rebalancing grid | Quarter ends (`"QE"`, the default `rebalancing_freq`): the rolling wrapper reports the first weekly observation on or after each quarter end |
| Covariance units | Annual, fractional log-return squared: the EWMA state times the observations per year of the sampled returns (52 weekly, 12 monthly) |
| Expected returns | None |
| Weight state | None; the page estimates covariance matrices, not weights |
| Solver | None; the EWMA estimators solve nothing |

The notation follows the [conventions page](conventions.md#notation). In addition:

| Symbol or input | Meaning |
|---|---|
| $P_{i,t}$, $r_{i,t}$ | Positive total-return price and log return of asset $i$ at observation $t$. |
| $m_t$ | Weighted mean vector at the reporting date. |
| $s$, $\lambda$ | Span in return observations and corresponding decay factor. |
| $a$, $S_t$ | Observations per year and unannualized EWMA covariance state. |
| $\Sigma_y$ | Annual asset covariance, in fractional return-squared units. |
| `rebalancing_freq` | Frequency for reported estimation dates; it does not set return sampling frequency. |

Inputs use ordered `DatetimeIndex` rows and unique, consistently ordered instrument labels.
The price panel should represent the intended total-return convention; these estimators do not
add omitted distributions. The direct estimator constructs $r_{i,t}=\log(P_{i,t}/P_{i,t-1})$
after qis sampling at `returns_freq`.

The factor estimator takes factor prices and already constructed asset log returns by frequency
bucket instead. See [mixed-frequency data](mixed_frequency_data.md) for the input clocks and
the [HCGL ownership handoff](factor_covariance_hcgl.md) for the full FM guide's location
in an authorised checkout.

## Methodology

### EWMA covariance

For a span $s \gt 1$, qis uses the following decay and implied half-life $h$, measured in observations:

$$
\lambda = 1-\frac{2}{s+1},
\qquad
h = \frac{\log(1/2)}{\log(\lambda)}.
$$

Thus `span=52` is approximately an 18-observation half-life, not a 52-observation half-life.

> **Insight.** A span is neither a half-life nor a window. The weights decay geometrically but
> never reach zero, so the span imposes no hard lookback cutoff: in the worked example below,
> changing the first of 160 weekly prices still moves the current matrix.

With `demean=True` the estimator drops the empty first price difference. The first
genuine return contributes to the estimate. At date $t$, each observation $k$ has
weight $w_k = \lambda^{t-k}$. On a common observation calendar the estimator uses

$$
W = \sum_k w_k,\qquad Q = \sum_k w_k^2,\qquad
m_t = \frac{\sum_k w_k r_k}{W},
$$

$$
S_t = \frac{\sum_k w_k (r_k-m_t)(r_k-m_t)^{\mathsf T}}{W-Q/W},
\qquad \Sigma_{y,t}=aS_t.
$$

All returns in the sum use the mean at the reporting date. Estimating that mean
reduces the divisor by $Q/W$. The result agrees with
`returns.ewm(span=s).cov()` on a complete panel before annualization.
See the [QIS EW variance convention](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/ewm_variance_convention.md)
for the derivation and the effect of short histories.

Each asset needs two observed returns. Gaps age earlier observations. Each diagonal
uses that asset's own dates and agrees with pandas EW variance. For two assets with
different histories, the numerator sums over shared observations using each asset's
own mean. The divisor is the geometric mean of their two corrected divisors. This
keeps the available covariance block positive semidefinite. Pairwise deletion can
give a different answer.

With `demean=False` the ordinary kernel retains the zero seed and raw second moment
$S_t=\lambda S_{t-1}+(1-\lambda)r_t r_t^{\mathsf T}$. `NanBackfill.ZERO_FILL`
resets non-finite updates on this path. See [incomplete histories](incomplete_histories.md).

With `is_apply_vol_normalised_returns=True` and demeaning enabled, the correlation
matrix $C_t$ retains its historical inputs. The kernel normalizes contemporaneous
deviations after the first row and seeds each scale from the first finite squared
deviation. The output is $D_t C_t D_t$, where $D_t$ holds the corrected marginal
standard deviations from the original returns. A reset contributes zero
off-diagonal correlation. A flat asset has zero risk and an asset still warming up
has a missing row and column. The raw normalized path keeps its original scales.

The sampled return index determines the annualization factor. `rebalancing_freq`
only selects output dates. With a fitted mean, reviews still start on the second
return. Both methods use only prices through the reporting date.

### Factor and HCGL covariance

The factor estimator assembles $\Sigma_y = \beta \Sigma_F \beta^{\top} + D$ from FactorLasso
loadings, a qis factor covariance and residual variances, each in annual units. Its methodology
belongs to FM; the [HCGL ownership handoff](factor_covariance_hcgl.md) identifies the
authorised checkout prerequisite and full guide.

### Common-frequency empirical residual covariance

The empirical residual covariance of the factor estimator estimates residual correlation on
a common return grid. Its full method remains in FM; see the
[HCGL ownership handoff](factor_covariance_hcgl.md) for its location and availability.

### Current fits and rolling dates

A current EWMA fit uses the complete supplied price panel; slice the prices through the intended
date for a historical fit. The direct EWMA wrapper computes a tensor on the return grid and
selects scheduled observations, so its keys are return-grid dates.

FM's `fit_current` requires an explicit `cutoff` and truncates every historical input
through that date. Its `fit_rolling` repeats completed fits on a calendar schedule.
The full point-in-time contract is in the public FM guide identified by the
[HCGL handoff](factor_covariance_hcgl.md). Consequently,
the two wrappers need not produce identical keys for the same frequency string. Neither output
date independently guarantees that the upstream observations were actually available then.

## Worked example

The four Python blocks below run in order on fixed synthetic data and need no download, data file
or random seed. They are excerpts of the canonical script
[`examples/docs/covariance_estimators.py`](../examples/docs/covariance_estimators.py), which runs
them and asserts every number on this page, and its main properties, against a reference
computed a different way:

```console
python -m examples.docs.covariance_estimators
```

The small EWMA example gives an exact arithmetic reference. The factor example is in the
public FM guide identified by the [HCGL ownership handoff](factor_covariance_hcgl.md).

### Create weekly total-return prices

```python
import numpy as np
import pandas as pd

dates = pd.date_range("2021-01-06", periods=160, freq="W-WED")
steps = np.arange(len(dates), dtype=float)
prices = pd.DataFrame(
    {"Equity": 100.0 * np.exp(0.002 * steps + 0.05 * np.sin(steps / 5)),
     "Bonds": 100.0 * np.exp(0.0007 * steps + 0.02 * np.cos(steps / 7))},
    index=dates,
)
```

Estimate current covariance from the synthetic `prices` panel:

```python
import optimalportfolios as opt

estimator = opt.EwmaCovarEstimator(
    returns_freq="W-WED",
    span=52,
    rebalancing_freq="QE",
    demean=True,
)
current_covar = estimator.fit_current_covar(prices=prices)
```

`current_covar` is a 2-by-2 annualized covariance matrix with `Equity` and `Bonds` on both axes.
Changing `rebalancing_freq` would not change this current fit.

### Three observations with an exact result

```python
small_returns = np.array([[0.01, 0.02], [-0.02, 0.01], [0.03, -0.01]])
small_prices = pd.DataFrame(
    100.0 * np.exp(np.vstack([np.zeros(2), np.cumsum(small_returns, axis=0)])),
    index=pd.date_range("2023-12-31", periods=4, freq="ME"),
    columns=["A", "B"],
)
small_estimator = opt.EwmaCovarEstimator(returns_freq="ME", span=3, demean=False)
small_covar = small_estimator.fit_current_covar(prices=small_prices)
```

The three monthly log-return vectors receive weights **1/8, 1/4 and 1/2**, in chronological
order. Their sum is 7/8 because the recursion starts from zero. Multiplying the weighted
second moments by 12 gives:

| Annual covariance | A | B |
|---|---:|---:|
| A | 0.006750 | -0.002100 |
| B | -0.002100 | 0.001500 |

The numbers are fractional return-squared units, not volatility percentages. The example turns
demeaning off to expose the recursion; it does not change the class default.

### Construct factor prices and asset returns

The factor example builds four factors and eight assets on a monthly and a quarterly grid.
It lives in the public FM guide identified by the [HCGL handoff](factor_covariance_hcgl.md).

### Fit HCGL at an explicit cutoff

The HCGL fit at an explicit cutoff, with each component checked against an independent reference,
lives in the public FM guide identified by the [HCGL handoff](factor_covariance_hcgl.md).

### Obtain rolling matrices

```python
import qis

ewma_period = qis.TimePeriod(dates[60], dates[100])
rolling_covars = estimator.fit_rolling_covars(prices=prices, time_period=ewma_period)
```

In this fixture, the EWMA keys are **6 April, 6 July and 5 October 2022**, on the weekly
observation grid. Rolling factor matrices are keyed by calendar quarter ends instead.
The full rolling-fit contract is in the public FM guide identified by the
[HCGL ownership handoff](factor_covariance_hcgl.md).

> **Pitfall.** Rolling EWMA keys are return-grid dates, not calendar quarter ends. With weekly
> Wednesday returns and quarter-end rebalancing, the example's keys are 6 April, 6 July and
> 5 October 2022, so a lookup of 31 March 2022 finds no matrix.

## Implementation in optimalportfolios

| Entry point | Inputs and output |
|---|---|
| `EwmaCovarEstimator.fit_current_covar` | Price panel to one annual covariance matrix. |
| `EwmaCovarEstimator.fit_rolling_covars` | Price panel and reporting period to a date-keyed dictionary. |
| `estimate_current_ewma_covar` | The function behind `fit_current_covar`; `apply_an_factor=False` keeps per-observation units. |

FM's `FactorCovarEstimator.fit_current` returns a completed `FactorModelSnapshot`;
`fit_rolling` returns a `RollingFactorModel`. These differ from OP's matrix-returning
EWMA methods; OP consumes the selected covariance from the completed upstream model.
The [HCGL ownership handoff](factor_covariance_hcgl.md) identifies the implementation
guide in the public FM repository. OP's direct EWMA class has no separate
shrinkage-to-identity parameter. The legacy exported `estimate_rolling_ewma_covar`
function is a QIS re-export; do not assume its defaults and date semantics are identical to this
class.

### Reproduction and verification context

The [canonical script](../examples/docs/covariance_estimators.py) runs the worked example and
checks the EWMA weighted sums, the exact three-observation weights, the rolling key dates and the
future-price timing properties of both EWMA kernels. The test suite runs it, and so does the
offline examples lane of CI.

## Interpretation and limitations

### Units and validation

Optimizer covariance inputs are not automatically resampled or annualized. Supply annual units
when using annual volatility or tracking-error limits. Check identical row/column labels, finite
values after the chosen asset policy, symmetry, eigenvalues and marginal volatilities.
Some solver paths factorize or regularize the supplied matrix; inspect their diagnostics rather
than treating solver acceptance as a certificate of data quality.

For historical use, preserve data as it was known on each date. Both direct EWMA kernels, the
ordinary one and the optional normalized-return one, pass a future-price perturbation check in
the worked example, and each of their rolling matrices equals a current fit on the prices
through its date. A long warm-up may reduce initialization effects but does not prove that
look-ahead is absent.

The factor estimator has its own limitations, among them zero-filled assets that look riskless
and the selected residual weight. Regression demeaning is configured through
`LassoModel.demean`; FM's public estimator has no top-level `demean` field. The
[HCGL ownership handoff](factor_covariance_hcgl.md) identifies the public FM guide
for the full interpretation and limitations.

## See also

- [HCGL ownership handoff](factor_covariance_hcgl.md) for the location and availability
  of the full factor-estimator, residual-policy and point-in-time guide.
- [Rolling factor covariance from CSV](rolling_factor_covar_from_csv.md) for the complete
  Yahoo-to-CSV and CSV-to-HCGL workflow, including the ROSAA-free MATF handoff.
- [Mixed-frequency data](mixed_frequency_data.md) and [incomplete histories](incomplete_histories.md).
- [API reference](api.rst) for the estimator classes.
- [Offline mixed-frequency covariance example](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/covar_estimation/demo_covar_different_estimation_freqs.py).
- [Factor covariance example](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/covar_estimation/lasso_covar_estimation.py)
  (requires network data).
- [Analytics gallery](analytics_gallery.md#covariance-estimators) for a fixed offline exhibit
  that feeds six covariance estimates to one minimum-variance construction on a simulation with
  known covariance; the [documentation standard](documentation_standard.md#covariance-comparison-family-preview)
  records its provenance.

## References

- [OptimalPortfolios software citation](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).
- [qis software citation](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).
- [factorlasso software citation](https://github.com/ArturSepp/FactorLasso/blob/main/CITATION.cff).
- OptimalPortfolios: [EWMA estimator](../src/optimalportfolios/covar_estimation/ewma_covar_estimator.py)
  and [return preparation](../src/optimalportfolios/covar_estimation/utils.py).
- FactorModels: factor estimator at `src/factormodels/estimation.py` in an authorised
  FM checkout ([availability](supplied_risk_inputs.md#factormodels-availability)).
- qis: [EWMA kernels](https://github.com/ArturSepp/QuantInvestStrats/blob/main/src/qis/models/linear/ewm.py).
