---
myst:
  html_meta:
    description: >-
      Optimize multi-asset portfolios in Python and run rolling backtests with transaction costs.
      Explore the ROSAA allocation case study and an offline minimum-variance example.
---

<a id="optimalportfolios-production-portfolio-construction-and-rolling-backtesting"></a>

<a id="optimalportfolios"></a>

# Portfolio optimization and rolling backtests in Python

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-08-09](https://github.com/ArturSepp/OptimalPortfolios/commit/254505981ed43e0dbc12a19c98c034d351b8d059)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

[OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios) is a Python library for
multi-asset portfolio construction and rolling backtesting. At each rebalancing date it turns
dated risk estimates, expected returns and constraints into target weights under a chosen
objective: risk budgets, maximum diversification, minimum variance, maximum Sharpe, tracking
error against a benchmark, or expected utility under fat-tailed returns. Holdings simulation,
transaction costs and reporting belong to
[qis](https://github.com/ArturSepp/QuantInvestStrats), and factor-model preparation to
[FactorModels](supplied_risk_inputs.md#factormodels-availability), which uses FactorLasso.
OptimalPortfolios is the reference implementation for the
[ROSAA case study on strategic and tactical asset allocation](app_rosaa_multi_asset_allocation.md)
by Sepp, Ossa and Kastenholz (2026). To follow a portfolio from quarterly targets to trades,
run the offline example in the [rolling portfolio backtest guide](rolling_backtests.md#minimal-offline-example).

## Start here

Run the [offline quickstart](quickstart.md) to estimate covariance, compute minimum-variance
weights and backtest them with trade timing and costs. The data ships with the package.

The [completed optimisation example](completed_output.md) shows how to turn supplied
alphas, covariance and constraints into target weights and inspect the solver outcome.
It runs with the base installation and writes nothing by default.

| You have | Call | You get |
|---|---|---|
| Prices | `EwmaCovarEstimator.fit_rolling_covars` | `{date: covariance}`, annualised |
| A fitted factor model | `factormodels.FactorCovarEstimator.fit_rolling(...).covariances` | The same dictionary |
| Covariances and risk budgets | `rolling_risk_budgeting` | Strategic weights |
| Covariances, alphas and a benchmark | `rolling_maximise_alpha_over_tre` | Tactical weights within a tracking-error budget |
| Covariances and expected returns | `rolling_min_variance_target_return`, `rolling_max_return_target_vol` | Weights at a return or volatility target |
| Covariances only | `compute_rolling_optimal_weights` with a `PortfolioObjective` | Minimum variance, maximum diversification, equal risk contribution |
| A rolling run to audit | `outcomes=` on a `rolling_*` function, then `summarise_rolling_outcomes` | One row per date with acceptance, fallback and violation, plus weight on unpriced assets when you supply weights and prices |
| One date | The matching `wrapper_*` | Weights for that date |
| Holdings, model weights and ticket limits | `solve_execution_portfolio` | Trades with their audit |
| Weights | `qis.backtest_model_portfolio` | `qis.PortfolioData` |

Follow the [execution examples](execution_examples.md) from a two-trade switch to a
complete order list. See how compulsory trades use cash and tickets, inspect the
seven-asset problem and compare Exact, Ranked and Kernel with the same constraints.

1. [Install optimalportfolios](installation.md) and choose its optional features. The core
   installation command is `python -m pip install optimalportfolios`.
2. Keep the [conventions and glossary](conventions.md) at hand. Return basis, estimation and
   rebalancing grids, covariance units, weight states, notation and solver defaults are defined
   there once for every page.
3. Browse the [analytics gallery](analytics_gallery.md) for reproducible exhibits, or the
   [examples guide](examples_readme.md) for complete workflows and their data requirements.

## Versions and compatibility

Use [stable documentation](https://optimalportfolios.readthedocs.io/en/stable/) for a released
package and [latest documentation](https://optimalportfolios.readthedocs.io/en/latest/) for main.
Stable can lag the newest PyPI release: compare the site's build version with your installed
version. Latest can describe unreleased work. Channel links lead to the home page because
an individual page may not exist in both versions.

The public examples in this documentation use **`optimalportfolios>=7.21.0`** as their minimum
supported released version unless a guide states a higher requirement or labels work development-only. This is a verified
support floor for these examples, not a claim about when each API first appeared. Obtain
repository-only scripts from the matching release or the source revision cited by a guide.

| Capability | Minimum supported release for these examples |
|---|---|
| Offline constrained allocation and rolling backtests | `optimalportfolios>=7.21.0` |
| [Exact, Ranked, Kernel and audited fallback examples](execution_examples.md) | `optimalportfolios>=10.0.4`; matching source checkout |
| [Completed optimisation result and separate solver outcome](completed_output.md) | `optimalportfolios>=8.0.0` with the matching source checkout |
| [Variable investment and limits relative to invested capital](execution.md#investment-bounds-for-exact-and-ranked) | `optimalportfolios>=10.1.0` |
| Factor construction, GLS premia inference and CMA diagnostics | Install [FactorModels](supplied_risk_inputs.md#factormodels-availability) separately |

If you previously estimated factors in OptimalPortfolios, follow the
[supplied-input migration guide](supplied_risk_inputs.md). The guides to
[GLS inference](gls_factor_premia.md) and [CMA diagnostics](cma_diagnostics.md)
explain how to prepare those inputs in FactorModels.
The [compatibility policy](https://github.com/ArturSepp/OptimalPortfolios/blob/main/GOVERNANCE.md#releases-and-compatibility)
requires explicit changelog/version treatment for public API and default changes; it does not
promise a fixed deprecation period. The footer records the build's resolved dependencies.

OptimalPortfolios source is [MIT licensed](https://github.com/ArturSepp/OptimalPortfolios/blob/main/LICENSE.txt).
Its core stack dependency is MIT-licensed QIS. FactorLasso and FactorModels
are separately installed upstream packages, not OP runtime dependencies.
Each dependency retains its own licence; the OP source licence does not relicense the stack.

Each successful HTML build also emits `llms.txt` and `llms-api.txt`. The page notice links
them. They are generated by the existing Sphinx indexing extension from discovered canonical
pages and the API producer's verified export contract; no second API list is maintained.

<a id="overview"></a>

## The portfolio in one picture

At each rebalancing date $t$, optimalportfolios chooses the target weights

$$
w_t^{\star} = \arg\max_{w \in \mathcal{C}_t} U(w; \hat{\mu}_t, \hat{\Sigma}_t, w^{\mathrm{bm}}, w_{t^-}),
\qquad
\hat{\Sigma}_t = \beta_t \Sigma_{F,t} \beta_t^{\top} + D_t .
$$

Here $U$ is the objective, $\mathcal C_t$ the set of admissible weights, $\hat\mu_t$ the
expected returns or alphas where the objective uses them, $w^{\mathrm{bm}}$ a benchmark and
$w_{t^-}$ the current holdings drifted to $t$. The covariance $\hat\Sigma_t$ is either an EWMA
estimate or the factor model on the right, with loadings $\beta_t$, factor covariance
$\Sigma_{F,t}$ and residual covariance $D_t$. The construction runs through the steps below.

```mermaid
flowchart TB
    subgraph estimate ["Upstream preparation, including FM and FL"]
        direction LR
        A["Prices and<br/>metadata"] --> B["Estimation grid<br/>cadences, ragged histories"]
        B --> C["Completed dated<br/>covariance"]
        B --> D["Expected returns<br/>signals and CMAs"]
    end
    subgraph construct ["OP: complete the allocation"]
        direction LR
        E["Objective and<br/>constraints"] --> F["Solve and check<br/>the outcome"] --> G["Dated target weights<br/>and solver audit"]
    end
    estimate --> construct
    G --> H["Separate QIS backtest<br/>risk, stress and reports"]
```

Upstream preparation supplies risk and expected returns available at the decision date.
OP solves the objective and checks the outcome, completing its allocation. A separate QIS
operation can simulate holdings with price drift, implementation lag and transaction costs,
or report risk and stress. The [completed-output guide](completed_output.md) identifies the
actual fields, units, dates, mutability and explicit persistence boundary.

| Step of the diagram | Pages |
|---|---|
| Estimation grid | [Mixed-frequency data](mixed_frequency_data.md), [incomplete histories](incomplete_histories.md), [universe data and unsmoothing](universe_data_and_unsmoothing.md) |
| Risk model | [Covariance estimators](covariance_estimators.md), [factor covariance with HCGL](factor_covariance_hcgl.md), [rolling factor risk model from CSV](rolling_factor_covar_from_csv.md), [ex-ante risk contributions and betas](portfolio_risk_analytics.md) |
| Expected returns | [Alpha signals](alphas_module_readme.md), [signal diagnostics and alpha-rank portfolios](signal_diagnostics_and_profiling.md), [GLS factor-premia inference](gls_factor_premia.md), [CMA diagnostics and reports](cma_diagnostics.md) |
| Objective and constraints | [Choosing an objective](optimization_module_readme.md), [risk budgeting](risk_budgeting.md), [implied risk budgets](implied_risk_budgets.md), [hierarchical risk parity and cluster budgets](hierarchical_risk_parity_and_cluster_budgets.md), [maximum diversification](maximum_diversification.md), [mean-variance objectives](mean_variance_objectives.md), [target return and target volatility](strategic_allocation_targets.md), [CARA utility under Gaussian mixtures](cara_gaussian_mixture.md), [minimum tracking error](minimum_tracking_error.md), [alpha over tracking error](alpha_over_tracking_error.md), [overlay tail floor](overlay_tail_floor.md), [constraints](constraints.md) |
| Solve and check the outcome | [Choosing an objective](optimization_module_readme.md), [constraints](constraints.md), [solver numerics and outcomes](solver_numerics_and_outcomes.md) |
| Dated target weights and qis backtest | [Rolling backtests](rolling_backtests.md), [turnover and transaction costs](turnover_and_transaction_costs.md) |
| The whole pipeline, applied | [ROSAA](app_rosaa_multi_asset_allocation.md), [cryptocurrencies in diversified portfolios](app_crypto_allocation.md), [capital market assumptions to strategic allocation](app_cma_strategic_allocation.md), [smart diversification with portfolio overlays](app_smart_diversification_overlays.md), [stress testing with options](stress_testing_with_options.md) |

<a id="signals-and-risk-estimates"></a>

## Data and estimation grids

- [Mixed-frequency data](mixed_frequency_data.md): assets observed at different cadences, their
  EWMA spans and signal horizons, and when each observation becomes available.
- [Incomplete histories and frozen positions](incomplete_histories.md): eligibility, warmup,
  frozen target weights and missing prices in rolling workflows and in the qis backtester.
- [Universe data and appraisal unsmoothing](universe_data_and_unsmoothing.md): the
  `UniverseData` container, its group loadings and identifiers, and unsmoothing an
  appraisal-smoothed private-asset series before estimation.

## Risk models

- [Covariance estimators](covariance_estimators.md): EWMA covariance and the estimator contract
  shared with the factor model: return conventions, spans against half-lives, annualisation and
  point-in-time inputs.
- [Factor covariance with HCGL](factor_covariance_hcgl.md): FM owns sparse loadings,
  selected residual covariance, cadence penalties and the point-in-time model contract.
- [Rolling factor risk model from CSV](rolling_factor_covar_from_csv.md): load supplied histories
  with pandas and fit with FM's estimator; completed covariance is handed to OP or QIS.
- [Ex-ante risk contributions, betas and the qis risk model](portfolio_risk_analytics.md):
  Euler risk contributions, benchmark betas and the hand-off to `qis.RiskModel`.

## Expected returns and signals

- [GLS inference of factor risk premia](gls_factor_premia.md): an ownership handoff to FM's
  provider-implied premia, mimicking portfolios, conditional intervals and forecast-box bounds.
- [CMA diagnostics and reports](cma_diagnostics.md): FM-owned accounting, alpha views,
  identification, sensitivity tables and method-specific PDFs from completed results.
- [Alpha signals](alphas_module_readme.md): momentum, low beta, residual momentum and reversal,
  carry and managers' alpha, with cross-sectional and within-cluster scoring.
- [Signal diagnostics and alpha-rank portfolios](signal_diagnostics_and_profiling.md): the rank information
  coefficient and its stability, quantile portfolios, per-component diagnostics and the rank
  profiler.

<a id="construction-and-constraints"></a>

## Portfolio objectives

- [Choosing an objective](optimization_module_readme.md): which objective fits which inputs,
  the rolling dispatcher, solver configuration, return types and solver outcomes.
- [Risk budgeting](risk_budgeting.md): Euler risk contributions, target budgets and the
  allocation when a weight bound binds.
- [Implied risk budgets from target weights](implied_risk_budgets.md): the budgets that
  reproduce a target allocation, the hold rule for hedging assets, and one budget vector
  fitted to a rolling path.
- [Hierarchical risk parity and cluster risk budgets](hierarchical_risk_parity_and_cluster_budgets.md):
  recursive bisection over a linkage, group budgets split within groups, and how both
  compare with equal risk contribution.
- [Maximum diversification](maximum_diversification.md): the diversification ratio, why the
  solution is the minimum-variance portfolio of the correlation matrix, and the equal-correlation
  property of the assets it holds.
- [Minimum variance, quadratic utility and maximum Sharpe](mean_variance_objectives.md): the
  closed forms, the two-fund mix of utility portfolios on the frontier, and the
  Charnes–Cooper route for maximum Sharpe.
- [Strategic allocation: target return and target volatility](strategic_allocation_targets.md):
  minimum variance at a return target and maximum return at a volatility target, their hard
  and utility forms, and the frontier duality between them.
- [CARA utility under Gaussian mixtures](cara_gaussian_mixture.md): expected exponential
  utility under a fitted mixture, its reduction to mean-variance with one component, and what
  a crash component does to the allocation.
- [Execution integration](execution.md) covers instructions, mandatory funding, trade
  sizing, Exact primary and audited Ranked fallback.
- [Minimum tracking error](minimum_tracking_error.md): the allocation closest in risk to a
  supplied benchmark under the constraints.
- [Tactical allocation: alpha over tracking error and yield targets](alpha_over_tracking_error.md): the
  closed-form active weights under a tracking-error budget, the utility form, group limits
  and the yield-target variant.
- [Overlay optimisation with a fixed core](overlay_tail_floor.md): a fixed core exposure and an
  optimised sleeve under a linear downside floor.

## Constraints and solving

- [Portfolio constraints](constraints.md): exposure, box, tracking-error, turnover, group and
  beta limits, hard against utility enforcement, units and backend coverage.
- [Covariance factorisation, solver outcomes and constraint residuals](solver_numerics_and_outcomes.md):
  the eigenvalue floor, outcome acceptance, fallbacks and residuals.

<a id="backtests-and-applied-examples"></a>

## Backtesting and costs

- [Rolling portfolio backtests](rolling_backtests.md): estimation and decision dates, drifted
  holdings, implementation lag and the qis holdings simulation.
- [Turnover and transaction costs](turnover_and_transaction_costs.md): turnover limits and
  penalties at construction, executed notional and cash costs in the backtest.

## Applications

Case studies report the evidence of the research papers in context: the study design, the
configuration in package terms, the paper's results, and what the study does and does not
show.

- [Strategic and tactical allocation with HCGL covariance (ROSAA)](app_rosaa_multi_asset_allocation.md):
  the three layers of the framework in The Journal of Portfolio Management, its study design
  and results, and the same configuration run offline.
- [Cryptocurrencies in diversified portfolios](app_crypto_allocation.md): the four allocation methods of the
  cryptocurrency paper in Risk, its study design and results, and the current API on the
  frozen 2023 panel, ETF-derived columns only.
- [From capital market assumptions to strategic allocation (MATF-CMA)](app_cma_strategic_allocation.md): CMAs and
  covariance from one loading matrix, and a strategic allocation by alpha over tracking error
  against mandate benchmarks, on synthetic inputs.
- [Smart diversification with portfolio overlays](app_smart_diversification_overlays.md): regime
  Sharpe contributions and convexity premia in qis, and the fixed-core coverage-floor
  allocation of the convexity-premium paper, on a simulated 60/40 core and four overlays.
- [Stress testing with options and FCGL clusters](stress_testing_with_options.md): factor
  scenarios and option repricing for a stock-and-option portfolio. It needs network data and
  local prerequisites, and it does not optimise the positions.

<a id="reference-and-project-guidance"></a>

## Implementation and reference

- [Software design and boundaries](software_design.md): component responsibilities, solver
  backends, result contracts, and the division of work with qis and FactorLasso.
- [Choosing a portfolio optimisation library](package_comparison.md): a dated comparison of
  portfolio-library capabilities.
- [Research papers and replication](research_papers.md): the papers behind the methods, the pages
  that use each one, and what a public checkout can reproduce.
- [API reference](api.rst): every public object, grouped by the page that explains it, and the
  configuration fields of the main dataclasses with their defaults.
- [Documentation standard](documentation_standard.md): page forms, notation, citations,
  executable examples and exhibit provenance.

<a id="papers"></a>

## Research papers

The methods are described in the following papers. The
[research papers page](research_papers.md) lists which page uses which paper and how to
reproduce each one.

- Sepp, A., Ossa, I. and Kastenholz, M. (2026). *Robust Optimization of Strategic and Tactical
  Asset Allocation for Multi-Asset Portfolios*.
  [The Journal of Portfolio Management, 52(4), 86–120](https://www.pm-research.com/content/iijpormgmt/52/4/86).
- Sepp, A. (2023). *Optimal Allocation to Cryptocurrencies in Diversified Portfolios*.
  [Risk, October 2023](https://www.risk.net/cutting-edge/7957914/optimal-allocation-to-cryptocurrencies-in-diversified-portfolios);
  [SSRN 4217841](https://ssrn.com/abstract=4217841).
- Sepp, A., Hansen, E. H. and Kastenholz, M. (2027). *Capital Market Assumptions and Strategic Asset
  Allocation Using Multi-Asset Tradable Factors*. [*The Journal of Portfolio Management*](https://doi.org/10.3905/jpm.2026.108), forthcoming.
  [SSRN supplement 6785958](https://ssrn.com/abstract=6785958).

Cite a paper for its method, and the software records for the packages an implementation uses:
[optimalportfolios](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff),
[qis](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff) and
[FactorLasso](https://github.com/ArturSepp/FactorLasso/blob/main/CITATION.cff).

<a id="project-links"></a>

## Project resources

- [PyPI](https://pypi.org/project/optimalportfolios/) and the
  [rendered documentation](https://optimalportfolios.readthedocs.io/en/latest/).
- [Source repository](https://github.com/ArturSepp/OptimalPortfolios) and
  [issue tracker](https://github.com/ArturSepp/OptimalPortfolios/issues).
- [Governance, maintenance and support](https://github.com/ArturSepp/OptimalPortfolios/blob/main/GOVERNANCE.md).
- [Changelog](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CHANGELOG.md).
- The [author's research catalogue](https://artursepp.com/research/).

<!-- The sidebar mirrors the groups above. Keep each document in exactly one tree. -->

```{toctree}
:hidden:
:maxdepth: 2
:caption: Start here

installation
completed_output
supplied_risk_inputs
quickstart
conventions
analytics_gallery
examples_readme
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Data and estimation grids

mixed_frequency_data
incomplete_histories
universe_data_and_unsmoothing
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Risk models

covariance_estimators
factor_covariance_hcgl
rolling_factor_covar_from_csv
portfolio_risk_analytics
factor_diagnostics_workflow
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Expected returns and signals

alphas_module_readme
signal_diagnostics_and_profiling
cma_diagnostics
gls_factor_premia
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Portfolio objectives

optimization_module_readme
risk_budgeting
implied_risk_budgets
hierarchical_risk_parity_and_cluster_budgets
maximum_diversification
mean_variance_objectives
strategic_allocation_targets
cara_gaussian_mixture
minimum_tracking_error
execution
execution_examples
execution_v2
alpha_over_tracking_error
overlay_tail_floor
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Constraints and solving

constraints
solver_numerics_and_outcomes
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Backtesting and costs

rolling_backtests
turnover_and_transaction_costs
skfolio_interoperability
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Applications

app_rosaa_multi_asset_allocation
app_crypto_allocation
app_cma_strategic_allocation
app_smart_diversification_overlays
stress_testing_with_options
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Implementation and reference

software_design
package_comparison
research_papers
api
documentation_standard
```
