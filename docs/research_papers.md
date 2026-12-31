---
myst:
  html_meta:
    description: >-
      The research papers behind optimalportfolios: the ROSAA framework in The Journal of
      Portfolio Management, cryptocurrency allocation in Risk, multi-asset capital market
      assumptions and the convexity premium of portfolio overlays in the Journal of Investment
      Management, with what each paper contributes and what a public checkout reproduces.
---

# Research papers and replication

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-09-27](https://github.com/ArturSepp/OptimalPortfolios/commit/f752bcefa99dc0afd4188f9d6d714f925ad12110)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

The methods of [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios) are described
in the papers below. This page lists each paper once, with the citation used everywhere on the
site, what it contributes to the package, and what the repository's
[paper folders](https://github.com/ArturSepp/OptimalPortfolios/tree/main/papers) let a public
checkout reproduce.


## How the papers are used

Pages cite a paper by section and equation. A result from a paper is quoted with its study
design and is never restated as a general performance claim. Exhibits on this site are either
regenerated from code and data tracked in the repository or synthetic analogues drawn from a
page's own script; figures of the papers themselves are not reproduced here. An accepted,
forthcoming article is cited by section and equation for its methods, and is otherwise
represented only by specifically approved public introductions and synthetic examples; its
results are not quoted before publication.

## Papers

In the tables, `op` stands for `optimalportfolios`. Each link under **Pinned by** leads to a
script or test that checks the method. These checks cover the implementation on the stated
inputs. The reproduction notes describe which published results are available.

### Exact Execution, Ranked Execution and Kernel Search

Sepp, A. [Replication bundle for Execution-Constrained Portfolio Rebalancing: Trading Costs and Coordinated Trades](https://doi.org/10.5281/zenodo.24354159) (18 November 2026).
Working draft intended for Computers & Operations Research.

The current manuscript stays in the local workspace. The open Zenodo deposit
contains the public manuscript and replication materials. The
[prepared execution optimisation guide](execution_v2.md) describes the methods.
The study compares Exact Execution, Ranked Execution and a documented Kernel
Search adaptation. It retains the 313-case ETF/synthetic cohort and adds 23
prospective difficulty and public-risk cases, including all missing deliveries
and unresolved gaps. The separate Exact-first policy with audited Ranked fallback
is evaluated in the retained cohort. Conditional quality, computation, policy
costs and numerical reliability are reported. The evidence does not establish
realised performance, independent external validation or universal dominance.

| Result | Public function | Methodology page | Pinned by |
|---|---|---|---|
| Exact, Ranked and Kernel execution | `op.solve_execution_portfolio`, `op.wrapper_exact_execution`, `op.wrapper_ranked_execution`, `op.wrapper_kernel_execution`, `op.audit_execution` | [Execution optimisation](execution_v2.md) | [`src/optimalportfolios/execution/tests/primary_test.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/src/optimalportfolios/execution/tests/primary_test.py), [`src/optimalportfolios/execution/tests/formulation_test.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/src/optimalportfolios/execution/tests/formulation_test.py), [`src/optimalportfolios/execution/tests/kernel_execution_test.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/src/optimalportfolios/execution/tests/kernel_execution_test.py) |

### Robust optimization of strategic and tactical asset allocation

Sepp, A., Ossa, I. and Kastenholz, M. (2026). *Robust Optimization of Strategic and Tactical
Asset Allocation for Multi-Asset Portfolios*. The Journal of Portfolio Management, 52(4),
86–120. [Publisher page](https://www.pm-research.com/content/iijpormgmt/52/4/86);
[DOI 10.3905/jpm.2025.1.806](https://doi.org/10.3905/jpm.2025.1.806);
[author-shared copy](https://eprints.pm-research.com/17511/143431/index.html).

The ROSAA framework, of which optimalportfolios is the reference implementation. It contributes:

- the covariance estimated with a hierarchical-clustering group LASSO factor model, assembled as
  $\Sigma = \beta \Sigma_F \beta^{\top} + D$ (see [factor covariance with HCGL](factor_covariance_hcgl.md)
  and FactorLasso);
- strategic allocation by constrained risk budgeting (see [risk budgeting](risk_budgeting.md));
- tactical allocation as alpha over a tracking-error budget against the strategic benchmark (see
  [tactical allocation](alpha_over_tracking_error.md)).

The [ROSAA case study](app_rosaa_multi_asset_allocation.md) reports its study design and
results and runs the same configuration offline.

| Result | Public function | Methodology page | Pinned by |
|---|---|---|---|
| Strategic allocation by risk budgets | `op.rolling_risk_budgeting`, `op.wrapper_risk_budgeting` | [Risk budgeting](risk_budgeting.md) | [`examples/docs/risk_budgeting.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/risk_budgeting.py) |
| Risk budgets fitted to a target allocation | `op.solve_for_risk_budgets_from_given_weights` | [Implied risk budgets](implied_risk_budgets.md) | [`examples/docs/implied_risk_budgets.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/implied_risk_budgets.py) |
| Strategic allocation at a return or volatility target | `op.rolling_min_variance_target_return`, `op.rolling_max_return_target_vol` | [Strategic allocation targets](strategic_allocation_targets.md) | [`examples/docs/strategic_allocation_targets.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/strategic_allocation_targets.py) |
| Tactical allocation by alpha over tracking error with limits per asset class, turnover groups and mixed rebalancing | `op.rolling_maximise_alpha_over_tre`, `op.wrapper_maximise_alpha_over_tre`, `op.GroupTrackingErrorConstraint`, `op.GroupTurnoverConstraint` | [Alpha over tracking error](alpha_over_tracking_error.md), [Constraints](constraints.md) | [`examples/docs/alpha_over_tracking_error.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/alpha_over_tracking_error.py), [`examples/docs/constraints.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/constraints.py) |
| Alpha signals | `op.compute_momentum_alpha`, `op.compute_low_beta_alpha`, `op.compute_managers_alpha` | [Alpha signals](alphas_module_readme.md) | [`examples/docs/alphas_module_readme.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/alphas_module_readme.py) |
| Factor covariance by HCGL | `factormodels.FactorCovarEstimator` | [Factor covariance with HCGL](factor_covariance_hcgl.md) | [`examples/docs/factor_covariance_hcgl.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/factor_covariance_hcgl.py) |

### Optimal allocation to cryptocurrencies

Sepp, A. (2023). *Optimal Allocation to Cryptocurrencies in Diversified Portfolios*. Risk,
October 2023. [Risk](https://www.risk.net/cutting-edge/7957914/optimal-allocation-to-cryptocurrencies-in-diversified-portfolios);
[SSRN 4217841](https://ssrn.com/abstract=4217841).

The paper compares four allocation methods for a diversified portfolio with a
cryptocurrency: equal risk contributions, maximum diversification, maximum Sharpe ratio and
CARA utility under a Gaussian mixture fitted to returns. Each is an objective of the package (see
[choosing an objective](optimization_module_readme.md), [mean-variance objectives](mean_variance_objectives.md) and
[CARA utility under Gaussian mixtures](cara_gaussian_mixture.md)); the manuscript source is tracked in the
repository. The [cryptocurrency case study](app_crypto_allocation.md) reports its study design and results
and runs the four methods offline on the tracked price panel.

| Result | Public function | Methodology page | Pinned by |
|---|---|---|---|
| Four allocation methods | `op.rolling_risk_budgeting`, `op.rolling_maximise_diversification`, `op.rolling_maximize_portfolio_sharpe`, `op.rolling_maximize_cara_mixture`, `op.fit_gaussian_mixture` | [Cryptocurrency allocation](app_crypto_allocation.md) | [`examples/docs/app_crypto_allocation.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/app_crypto_allocation.py) |

### Capital market assumptions from multi-asset tradable factors

Sepp, A., Hansen, E. H. and Kastenholz, M. (2027). *Capital Market Assumptions and Strategic Asset
Allocation Using Multi-Asset Tradable Factors*. [*The Journal of Portfolio Management*](https://doi.org/10.3905/jpm.2026.108), forthcoming.
[SSRN supplement 6785958](https://ssrn.com/abstract=6785958).

The paper derives capital market assumptions from multi-asset tradable factors and uses them for
strategic asset allocation. The
[MATF-CMA case study](app_cma_strategic_allocation.md) builds the workflow from CMAs to a strategic allocation
with the package on synthetic inputs; it reproduces none of the paper's results.

For the inverse question, the separate [GLS factor-premia guide](gls_factor_premia.md)
shows historical estimation with FactorLasso followed by FactorModels inference from supplied
asset forecasts. [CMA diagnostics and reports](cma_diagnostics.md) documents the
conditional intervals, sensitivity tables and PDF interfaces used by consuming
provider workflows. Its public example is synthetic; licensed consensus/JPM data
and exact replication bundles remain local.

| Result | Public function | Methodology page | Pinned by |
|---|---|---|---|
| Strategic allocation from capital market assumptions | `op.rolling_maximise_alpha_over_tre`, `op.wrapper_maximise_alpha_over_tre` | [Strategic allocation from CMAs](app_cma_strategic_allocation.md) | [`examples/docs/app_cma_strategic_allocation.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/app_cma_strategic_allocation.py) |

### The convexity premium of portfolio overlays

Sepp, A., and Kastenholz, M. (2027). [*The Convexity Premium of Portfolio Overlays*](https://joim.com/article/the-convexity-premium-of-portfolio-overlays/).
Journal of Investment Management, 25(1), forthcoming.

The paper studies an overlay's Sharpe contributions in the core portfolio's Bear, Normal and
Bull regimes, and the Bear contribution beyond a Gaussian model with the same Sharpe ratio
and correlation. It contributes:

- the exact regime decomposition of a Sharpe ratio (Section I, Proposition 1 and equation (1)),
  the convexity premium (Definition 2, equation (4)) and the aggregation of Bear-regime
  contributions across overlays (Proposition 4, equation (8)), which
  [qis](https://quantinveststrats.readthedocs.io/en/latest/convexity_premium.html) implements;
- the regime-mixture covariance of the regime betas (Section II, equation (10), derived in
  Appendix B), also computed by qis;
- the overlay allocation with a Bear-regime coverage floor (Section II, program (11)), which OP
  solves as a fixed-core maximum Sharpe ratio with a named linear row (see
  [the coverage floor](overlay_tail_floor.md#the-coverage-floor)).

The [public companion](https://github.com/ArturSepp/OptimalPortfolios/tree/main/papers/smart_diversification_joim_2026)
introduces the concept and runs the pipeline on a synthetic 60/40 overlay allocation, and the
[smart diversification case study](app_smart_diversification_overlays.md) builds the same
workflow from the package's documented pieces on that design. The paper is forthcoming, so its
results are not quoted on this site. The manuscript, empirical
replication and licensed inputs are not included.

| Result | Public function | Methodology page | Pinned by |
|---|---|---|---|
| Coverage-floor allocation | `op.cvx_maximize_portfolio_sharpe` with `op.LinearConstraints` | [Overlay coverage floor](overlay_tail_floor.md) | [`examples/docs/overlay_tail_floor.py`](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/docs/overlay_tail_floor.py) |

## Reproducing the papers

The paper folders are repository-only research code: they are not installed by
`pip install optimalportfolios`, and each folder's README states its own commands and data
requirements. The table summarises what a public checkout can run.

| Paper | Folder | What a public checkout reproduces |
|---|---|---|
| Execution research | Local workspace | [Replication bundle for Execution-Constrained Portfolio Rebalancing: Trading Costs and Coordinated Trades](https://doi.org/10.5281/zenodo.24354159) (18 November 2026) provides the frozen study. The public checkout contains teaching examples. |
| ROSAA | [`robust_optimisation_jpm_2026`](https://github.com/ArturSepp/OptimalPortfolios/tree/main/papers/robust_optimisation_jpm_2026) | A methodological example of the HCGL covariance and risk-budgeted strategic allocation. It downloads its ETF panel with `yfinance`, carries no frozen inputs and records no environment, so it is not an exact rebuild of the published exhibits. |
| Cryptocurrencies | [`crypto_allocation_risk_2023`](https://github.com/ArturSepp/OptimalPortfolios/tree/main/papers/crypto_allocation_risk_2023) | The manuscript source, the analysis code and historical price files; no CI workflow runs this folder's tests. The [cryptocurrency case study](app_crypto_allocation.md) runs the four methods offline on the tracked price panel. The full update route needs licensed Bloomberg data, so the headline numbers are not promised to reproduce exactly. |
| Capital market assumptions | Local shared data and replication workspaces | The MATF-CMA and FAJ snapshots, configuration tables, licensed histories and replication code are not redistributed. |
| Convexity premium | [`smart_diversification_joim_2026`](https://github.com/ArturSepp/OptimalPortfolios/tree/main/papers/smart_diversification_joim_2026) | A self-contained synthetic 60/40 example, with OP allocation and qis illustrations. No manuscript, licensed observations or empirical paper exhibits are distributed. |

Frozen package versions are quoted only from a committed manifest; where a folder records no
environment, none is inferred.

## How to cite

Cite a paper for its method, and the software records for the packages an implementation uses:
[optimalportfolios](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff),
[qis](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff) and
[FactorLasso](https://github.com/ArturSepp/FactorLasso/blob/main/CITATION.cff). FactorLasso's own
papers are listed on its
[research papers page](https://factorlasso.readthedocs.io/en/latest/scientific-replication.html).

## See also

- [Documentation home](index.md)
- [Conventions, notation and glossary](conventions.md)
- [Paper folders and their policy](https://github.com/ArturSepp/OptimalPortfolios/blob/main/papers/README.md)
