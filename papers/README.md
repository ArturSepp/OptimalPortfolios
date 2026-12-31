# Paper Code

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Software: [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Citation: [CITATION.cff](../CITATION.cff).

This directory contains research code associated with papers that use `optimalportfolios`.
The folders do not all provide the same level of reproduction: the table below states what a
public checkout can run and records package versions only where the repository preserves them.

## Index and public reproduction status

| Subdirectory | Paper | What a public checkout reproduces | Recorded package versions |
|---|---|---|---|
| [`crypto_allocation_risk_2023/`](crypto_allocation_risk_2023/) | Sepp (2023), [*Optimal Allocation to Cryptocurrencies in Diversified Portfolios*](https://www.risk.net/cutting-edge/7957914/optimal-allocation-to-cryptocurrencies-in-diversified-portfolios), *Risk* | Historical CSV files are committed, but the scripts also use live `yfinance` data, one report imports the optional `pybloqs` backend, and no frozen environment is recorded. The repository therefore does not promise exact headline-number reproduction. | Not recorded |
| [`robust_optimisation_jpm_2026/`](robust_optimisation_jpm_2026/) | Sepp, Ossa and Kastenholz (2026), [*Robust Optimization of Strategic and Tactical Asset Allocation for Multi-Asset Portfolios*](https://eprints.pm-research.com/17511/143431/index.html), *The Journal of Portfolio Management* 52(4), 86–120 | The folder demonstrates the published HCGL and risk-budgeting workflow, but downloads its ETF panel from `yfinance` and carries neither frozen inputs nor an environment pin. It is a methodological example, not an exact exhibit rebuild. | Not recorded |
| [`smart_diversification_joim_2026/`](smart_diversification_joim_2026/) | Sepp and Kastenholz (2027), [*The Convexity Premium of Portfolio Overlays*](https://joim.com/article/the-convexity-premium-of-portfolio-overlays/), *Journal of Investment Management*, 25(1), forthcoming | A public introduction and an offline synthetic 60/40 overlay example using OP optimization and qis illustrations. The manuscript, empirical replication and licensed data remain local. | Not recorded; the README states the minimum and last-tested optimalportfolios and qis versions |

`execution_portfolio_2026/` is the single, entirely local execution-paper workspace.
It contains the current COR manuscript, archived drafts, replication and internal
research under the standard six-section layout. The former `ranked_execution_2026/`
workspace has been consolidated into it. None of this workspace is included in a
public checkout; separately prepared frozen submission/deposit archives retain
independent provenance and do not grant publication permission for private inputs.

The entirely local shared CMA data layer and both MATF-CMA and FAJ workspaces
now reside under `FactorModels/papers/`. Their YAML `CMA_DATA_PATH` selects the
shared layer there; the former OP copy has been retired. The data, configuration
tables, local production exporter, licensed histories and both manuscript
workspaces remain excluded from public repositories.

The private exporter in `projects/data_export_for_exposure_budget_floor_2026/`
supplies the frozen production CMA comparison for Section 5.3 of the FactorLasso
`papers/exposure_budget_floor_2026/` draft.
The former `prior_targets_2026/` workspace was removed after retaining verified
external backups. No manuscript, licensed input or export code is approved for redistribution.

The private proposal for factor-scenario loss limits and utility penalties lives
in `projects/robust_stress_optimisation_2026/` and has no distribution approval.

## Conventions

- [AGENTS.md](AGENTS.md) defines the six-section paper-workspace contract, publication
  boundaries and the commands that check them. Shared `cma_data/` remains a separate module.
- The existing crypto TeX is tracked, but its PDF is local and its referenced manuscript
  figures are absent. The ROSAA folder publishes only the existing methodological example
  under `replication/`. Neither is presented as a self-contained current manuscript bundle.
- MATF-CMA and the other fully excluded research workspaces remain local. JOIM exposes
  only its approved introduction and synthetic example; its empirical replication remains
  local. Folder maintenance does not change publication rights.
- `drafts/`, `private/` and per-paper `agents/` are always ignored. `paper/` and
  `presentations/` require exact approved exceptions. Code and paper-specific tests belong
  in `replication/`, except the JOIM companion's `run_overlay_example.py`, which the
  manuscript cites at the folder root; approved static inputs in `replication/data/`, restricted inputs in
  `replication/data/local/`. Runtime outputs stay in the prescribed C-local workspace.
- Each paper folder documents its own run commands and data requirements. A missing input is a
  declared limitation, not something to replace with synthetic or live data silently.
- Paper folders are repository-only research artifacts and are not installed by
  `pip install optimalportfolios`.
- Frozen package versions are quoted from a committed manifest when one exists. The older
  folders have no recorded environment, so no version is inferred after the fact.

The exhibits of the papers were computed with package versions that the repository does
not record. From 10.4.0 `EwmaCovarEstimator` uses the observed-weight EW covariance of qis
6.6.0. At spans 12, 24, 36 and 52 its long-run variance level is 1.289, 1.134, 1.087 and
1.060 times the level of 10.3.0 and earlier (`1/k`, `k = λ²·2/(1+λ)`, `λ = 1 − 2/(span+1)`).
Risk budgeting, maximum diversification, minimum variance and maximum Sharpe do not
change under a uniform scale of the covariance. A tracking-error limit binds earlier by the
volatility factor: a tilt shrinks by 4.1% at span 36 and by 11.9% at span 12. With mixed
spans the scale is not uniform: at 36 months for liquid and 12 quarters for illiquid assets
the relative volatility of the illiquid sleeve rises by 8.9%.
[Covariance estimators](../docs/covariance_estimators.md) states the convention.
