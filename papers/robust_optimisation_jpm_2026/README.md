# Robust Optimization of Strategic Asset Allocation

Example implementation of the Hierarchical Clustering Group Lasso (HCGL)
covariance estimation method and risk-budgeted Strategic Asset Allocation (SAA)
as introduced in:

**Sepp A., Ossa I., and Kastenholz M. (2026),
"Robust Optimization of Strategic and Tactical Asset Allocation for Multi-Asset Portfolios",
*The Journal of Portfolio Management*, 52(4), 86-120.**

Published version: https://www.pm-research.com/content/iijpormgmt/52/4/86


## What this example demonstrates

The script `replication/hcgl_covar_for_rolling_backtest.py` implements a minimal end-to-end
pipeline from the paper:

1. **HCGL covariance estimation** — rolling factor model where asset betas
   are estimated via Group LASSO with hierarchical clustering of assets into
   groups. The LASSO penalty encourages sparsity (most assets load on a
   small number of factors), while the group structure ensures assets within
   the same cluster share factor exposure patterns.

2. **Risk-budgeted SAA** — each asset has the same target contribution to
   portfolio risk. The solver in `optimalportfolios` (`risk_budgeting_solver.py`)
   uses cyclic coordinate descent for this long-only allocation. Additional
   instrument bounds or group constraints use ADMM with quadratic projections.

3. **Rolling backtest** — covariance matrices are estimated on an expanding
   window (no look-ahead), the SAA portfolio is rebalanced quarterly, and
   the resulting weights are backtested with realistic transaction costs and
   implementation lag.


## HCGL method overview

The paper introduces a three-step covariance estimation procedure:

**Step 1: Factor model estimation.** For each asset *i* and factor *j*,
estimate the EWMA regression beta β_{ij} using Group LASSO:

    min_β  Σ_t λ^{T-t} ||r_t - B f_t||² + λ Σ_g ||β_g||₂

where *g* indexes asset groups (determined by hierarchical clustering of
the asset correlation matrix) and the group norm penalty encourages entire
groups of betas to be zero simultaneously.

**Step 2: Factor covariance.** Estimate the factor covariance matrix Σ_f
using EWMA on factor returns.

**Step 3: Asset covariance reconstruction.**

    Σ_y = B Σ_f B' + D

where D is the diagonal residual variance matrix. The residual variance
weight parameter controls the blend between the pure factor model (D=0,
for TAA tracking error) and the full model (D included, for SAA risk budgeting).


## Running the example

Public status: the existing methodological example remains tracked. Manuscripts, presentations and local working records are excluded by default. This is not an exact frozen exhibit rebuild.

Run the example from the repository root in an external Python environment.
Install the packages for the solver, market data and factor model first.

```bash
python -m pip install "optimalportfolios[riskbudget,data]" factormodels
python -m papers.robust_optimisation_jpm_2026.replication.hcgl_covar_for_rolling_backtest
```

The script uses `yfinance` to download price data for a 6-asset multi-asset
universe: SPY (US equities), EZU (Europe equities), EEM (EM equities),
TLT (US Treasuries), HYG (High Yield), GLD (Gold).
Yahoo can revise these histories, so the results can differ from the published exhibits.
Set `OPTIMALPORTFOLIOS_OUTPUT_PATH` to an external directory for the factsheet PDF.
The script uses `optimalportfolios.local_path.get_output_path()` to resolve the directory.


## Code walkthrough

```python
import pandas as pd
import qis
from factorlasso import LassoModel, LassoModelType
from factormodels import FactorCovarEstimator
from optimalportfolios import Constraints, rolling_risk_budgeting
from papers.robust_optimisation_jpm_2026.replication.hcgl_covar_for_rolling_backtest import (
    fetch_universe_data,
)

universe_prices, risk_factor_prices, group_data = fetch_universe_data()
time_period = qis.TimePeriod('31Dec2004', '30Jun2025')

# 1. configure the LASSO factor model
lasso_model = LassoModel(
    model_type=LassoModelType.HIERARCHICAL_CLUSTER_GROUP_LASSO,  # hierarchical clustering groups
    reg_lambda=1e-5,   # LASSO regularisation strength
    span=36,           # EWMA span in monthly returns for beta estimation
    warmup_period=12)  # minimum months before first beta estimate

# 2. configure the factor covariance estimator
covar_estimator = FactorCovarEstimator(
    lasso_model=lasso_model,
    factor_returns_freq='ME',   # monthly factor returns
    rebalancing_freq='QE',      # quarterly covariance updates
    factor_covar_span=36)       # EWMA span for factor covariance

# 3. estimate rolling covariance matrices
asset_returns_dict = qis.compute_asset_returns_dict(
    prices=universe_prices, is_log_returns=True, returns_freqs='ME')
rolling_covar_data = covar_estimator.fit_rolling(
    risk_factor_prices=risk_factor_prices,
    asset_returns_dict=asset_returns_dict,
    time_period=time_period)

# 4. solve risk budgeting with the estimated covariance
risk_budget = pd.Series({asset: 1.0 / len(universe_prices.columns)
                         for asset in universe_prices.columns})
saa_rolling_weights = rolling_risk_budgeting(
    prices=universe_prices,
    covar_dict=rolling_covar_data.covariances,
    risk_budget=risk_budget,
    constraints=Constraints(is_long_only=True))
```

The key insight from the paper is that the HCGL covariance estimator
produces more stable portfolio weights than sample EWMA covariance because
the factor model structure reduces estimation noise — particularly important
for multi-asset universes with heterogeneous asset classes, mixed return
frequencies, and illiquid alternatives.


## Key parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `reg_lambda` | 1e-5 | LASSO penalty. Higher → sparser betas, more factor model shrinkage |
| `span` | 36 | EWMA span in monthly returns for beta estimation (a span, not a half-life) |
| `factor_returns_freq` | 'ME' | Monthly factor returns for beta regression |
| `factor_covar_span` | 36 | EWMA span in monthly returns for the factor covariance (the estimator's default is 52) |
| `rebalancing_freq` | 'QE' | Quarterly SAA rebalancing |
| `residual_var_weight` | 1.0 | Multiplier on the residual variance of the assembled covariance. The example uses the full covariance; the article also measures tracking error with the full covariance, so a weight below one is a package option, not the article's method |


## Connection to the full ROSAA framework

This example demonstrates the SAA component of the ROSAA (Robust Optimization
of Strategic and Tactical Asset Allocation) framework. The full production
implementation additionally includes:

- **Tactical Asset Allocation (TAA)** with alpha-over-tracking-error
  optimisation using momentum, low-beta, and managers alpha signals
- **Mixed-frequency covariance estimation** for universes combining
  monthly-rebalanced equities with quarterly-rebalanced alternatives
- **Group constraints** for asset class allocation bounds
- **Turnover management** via utility penalties or hard constraints

The private `rosaa` package combines these components. In the public example,
`factorlasso` supplies the regression model, `factormodels` fits the rolling
covariances, `optimalportfolios` computes the weights and `qis` runs the backtest.


## References

Sepp A., Ossa I., and Kastenholz M. (2026),
"Robust Optimization of Strategic and Tactical Asset Allocation for Multi-Asset Portfolios",
*The Journal of Portfolio Management*, 52(4), 86-120. [Publisher](https://eprints.pm-research.com/17511/143431/index.html).

Sepp A., Hansen E. H., and Kastenholz M. (2027),
"Capital Market Assumptions and Strategic Asset Allocation Using Multi-Asset Tradable Factors",
[*The Journal of Portfolio Management*](https://doi.org/10.3905/jpm.2026.108), forthcoming. [SSRN supplement 6785958](https://ssrn.com/abstract=6785958).

Spinu F. (2013),
"An Algorithm for Computing Risk Parity Weights",
*SSRN Working Paper*.
