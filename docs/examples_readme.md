---
myst:
  html_meta:
    description: >-
      Find OptimalPortfolios examples by task: each article with its canonical script and
      standalone examples, their base, composed, network or local-data lanes, commands and outputs.
---

<a id="examples"></a>

# Examples and recipes

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-05-17](https://github.com/ArturSepp/OptimalPortfolios/commit/703689ff9ca14faf1e5cdb8fcac222d092705405)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

## Start with six assets

Run these from a checkout with OP installed. The [worked examples guide](https://github.com/ArturSepp/OptimalPortfolios/tree/main/examples)
includes the full input tables and exercises.

```console
python -m examples.getting_started.production_quickstart
python -m examples.getting_started.core_analytics
```

The [quickstart](quickstart.md) takes prices to a portfolio. The
[walkthrough](../examples/getting_started/core_analytics.py) explains what moves
the weights. Start with the decision on 30 September 2022.

| Compare | Change | What to look for |
|---|---|---|
| Min risk and Capped | Keep the 35% individual limit and add a 60% fixed-income ceiling | Five percentage points move from Global Bonds to commodities. Fixed income falls from 65% to 60%. |
| Capped and Momentum | Favour 12-month momentum under a 2% annual tracking-error limit relative to equal weights | The signal skips the latest month. Tracking error measures active risk, while volatility measures total risk. |
| No cost and 10 bp | Send the same 31 quarterly Capped targets through two backtests | A one-observation lag means one month. Charging 0.10% of traded value reduces final NAV by about 0.285 on a starting value of 100. |

These are worked results on a fixed test dataset. The last two rows answer
different questions. Only the capped minimum-variance targets enter the cost comparison.

[QIS](https://github.com/ArturSepp/QuantInvestStrats) supplies backtesting, analytics and plots.
[FactorModels](supplied_risk_inputs.md#factormodels-availability) supplies fitted factor
models and factor-premia analytics. [FactorLasso](https://github.com/ArturSepp/FactorLasso)
supplies sparse factor estimation and clustering for the relevant examples.

## Find an example by task

Each row names a task and the article that explains it. The article's canonical script under
`examples/docs/` holds the code the article excerpts and asserts every number the article quotes
(see [executable examples](documentation_standard.md#executable-examples)). The standalone
examples under `examples/` are separate scripts on the same method, often on downloaded or local
data. The [execution lanes](#unattended-execution-lanes) tell you what to prepare.

- **Offline** uses local inputs. Some examples also need the `riskbudget` extra.
- **Composed** adds FactorModels or FactorLasso. FactorModels owns the supplied-bundle loader.
- **Network** includes any script that can import `yfinance`, even through an optional branch.
- **Local** marks a `*_local.py` workflow whose data or optional tools you prepare first.

| Task | Article | Canonical script | Standalone examples |
|---|---|---|---|
| Turn model targets into audited trades and compare execution methods | [Execution examples](execution_examples.md) | Start with the funded switch | [Pair](../examples/execution/coordinated_trades.py), [orders](../examples/execution/trade_list.py), [inputs](../examples/execution/portfolio_problem.py), [policy](../examples/execution/policy.py), [comparison](../examples/execution/compare_methods.py) (offline defaults) |
| Complete and inspect an allocation from supplied alphas and covariance | [Completed optimisation output](completed_output.md) | [`completed_output.py`](../examples/docs/completed_output.py) (Offline) | Explicit optional CSV/JSON table export; no factor packages required. |
| Build a universe with group loadings; unsmooth appraisal-based prices | [Universe data and unsmoothing](universe_data_and_unsmoothing.md) | [`universe_data_and_unsmoothing.py`](../examples/docs/universe_data_and_unsmoothing.py) (Offline) | [`data/universe.py`](../examples/data/universe.py) (Network), [`data/sp500_universe_local.py`](../examples/data/sp500_universe_local.py) (Local) |
| Combine assets observed at different frequencies | [Mixed-frequency data](mixed_frequency_data.md) | [`mixed_frequency_data.py`](../examples/docs/mixed_frequency_data.py) (Composed) | [`covar_estimation/demo_covar_different_estimation_freqs.py`](../examples/covar_estimation/demo_covar_different_estimation_freqs.py) (Composed) |
| Handle late starts, missing prices, index membership and frozen positions | [Incomplete histories](incomplete_histories.md) | [`incomplete_histories.py`](../examples/docs/incomplete_histories.py) (Offline) | [`comparisons/sp500_minvar_spans_local.py`](../examples/comparisons/sp500_minvar_spans_local.py) (Local) |
| Estimate an EWMA covariance and choose its span | [Covariance estimators](covariance_estimators.md) | [`covariance_estimators.py`](../examples/docs/covariance_estimators.py) (Offline) | [`comparisons/parameter_sensitivity.py`](../examples/comparisons/parameter_sensitivity.py) (Network), [`comparisons/sp500_minvar_spans_local.py`](../examples/comparisons/sp500_minvar_spans_local.py) (Local) |
| Estimate a sparse factor covariance | [Factor covariance with HCGL](factor_covariance_hcgl.md) | [`factor_covariance_hcgl.py`](../examples/docs/factor_covariance_hcgl.py) (Composed) | [`covar_estimation/simulate_factor_returns.py`](../examples/covar_estimation/simulate_factor_returns.py) (Offline), [`covar_estimation/lasso_covar_estimation.py`](../examples/covar_estimation/lasso_covar_estimation.py) (Network), [`comparisons/covar_estimators.py`](../examples/comparisons/covar_estimators.py) (Network) |
| Load supplied CSV histories and fit a factor model | [FM CSV workflow and handoff](rolling_factor_covar_from_csv.md) | Released FM estimator and public reference example | Load with pandas; fit and export explicitly. No implicit acquisition. |
| Compute risk contributions and benchmark betas | [Ex-ante risk contributions and betas](portfolio_risk_analytics.md) | [`portfolio_risk_analytics.py`](../examples/docs/portfolio_risk_analytics.py) (Composed) | — |
| Infer factor premia from provider forecasts after historical estimation | [GLS factor-premia inference](gls_factor_premia.md) and [CMA reporting](cma_diagnostics.md) | [`gls_factor_premia.py`](../examples/docs/gls_factor_premia.py) (Composed; synthetic prices, FactorLasso fit, FM GLS and weighted-QR checks) | Exact consensus/JPM workflows require local licensed inputs and are not distributed as public examples. |
| Connect factor diagnostics, alpha uncertainty and forward attribution | [Factor diagnostics workflow](factor_diagnostics_workflow.md) | [`factor_diagnostics_workflow.py`](../examples/docs/factor_diagnostics_workflow.py) (Composed) | Conditional fixed-model inference; no forecast or post-selection coverage guarantee. |
| Build alpha signals | [Alpha signals](alphas_module_readme.md) | [`alphas_module_readme.py`](../examples/docs/alphas_module_readme.py) (Composed) | [`alphas/profile_alpha_signals.py`](../examples/alphas/profile_alpha_signals.py) (Network) |
| Diagnose signals and profile alpha-rank portfolios | [Signal diagnostics](signal_diagnostics_and_profiling.md) | [`signal_diagnostics_and_profiling.py`](../examples/docs/signal_diagnostics_and_profiling.py) (Offline) | [`alphas/profile_alpha_signals.py`](../examples/alphas/profile_alpha_signals.py) (Network) |
| Choose an objective and configure the solver | [Choosing an objective](optimization_module_readme.md) | [`optimization_module_readme.py`](../examples/docs/optimization_module_readme.py) (Offline) | [`backtests/multiasset_saa.py`](../examples/backtests/multiasset_saa.py) (Offline), [`comparisons/optimisers.py`](../examples/comparisons/optimisers.py) (Network) |
| Allocate to target risk budgets | [Risk budgeting](risk_budgeting.md) | [`risk_budgeting.py`](../examples/docs/risk_budgeting.py) (Offline) | [`solvers/risk_budgeting.py`](../examples/solvers/risk_budgeting.py) (Network), [`comparisons/risk_budgeting_ccd_vs_scipy.py`](../examples/comparisons/risk_budgeting_ccd_vs_scipy.py) (Offline) |
| Infer the risk budgets of a target allocation | [Implied risk budgets](implied_risk_budgets.md) | [`implied_risk_budgets.py`](../examples/docs/implied_risk_budgets.py) (Offline) | [`backtests/balanced_risk_budgets.py`](../examples/backtests/balanced_risk_budgets.py) (Network), [`solvers/inverse_risk_budget_bonds.py`](../examples/solvers/inverse_risk_budget_bonds.py) (Offline) |
| Allocate by hierarchical risk parity or cluster budgets | [Hierarchical risk parity and cluster budgets](hierarchical_risk_parity_and_cluster_budgets.md) | [`hierarchical_risk_parity_and_cluster_budgets.py`](../examples/docs/hierarchical_risk_parity_and_cluster_budgets.py) (Composed) | [`comparisons/hrp_linkage_semantics.py`](../examples/comparisons/hrp_linkage_semantics.py) (Composed) |
| Maximise diversification | [Maximum diversification](maximum_diversification.md) | [`maximum_diversification.py`](../examples/docs/maximum_diversification.py) (Offline) | [`solvers/max_diversification.py`](../examples/solvers/max_diversification.py) (Network), [`comparisons/parameter_sensitivity.py`](../examples/comparisons/parameter_sensitivity.py) (Network) |
| Minimise variance, or maximise quadratic utility or the Sharpe ratio | [Mean-variance objectives](mean_variance_objectives.md) | [`mean_variance_objectives.py`](../examples/docs/mean_variance_objectives.py) (Offline) | [`solvers/min_variance.py`](../examples/solvers/min_variance.py) (Network), [`solvers/max_sharpe.py`](../examples/solvers/max_sharpe.py) (Network) |
| Meet a target return or a target volatility | [Target return and target volatility](strategic_allocation_targets.md) | [`strategic_allocation_targets.py`](../examples/docs/strategic_allocation_targets.py) (Offline) | — |
| Allow for fat tails with CARA utility | [CARA utility under Gaussian mixtures](cara_gaussian_mixture.md) | [`cara_gaussian_mixture.py`](../examples/docs/cara_gaussian_mixture.py) (Offline) | [`solvers/carra_mixture.py`](../examples/solvers/carra_mixture.py) (Network) |
| Stay as close as possible to a benchmark | [Minimum tracking error](minimum_tracking_error.md) | [`minimum_tracking_error.py`](../examples/docs/minimum_tracking_error.py) (Offline) | [`solvers/minimum_tracking_error.py`](../examples/solvers/minimum_tracking_error.py) (Network) |
| Allocate alpha within a tracking-error budget or with a yield target | [Alpha over tracking error](alpha_over_tracking_error.md) | [`alpha_over_tracking_error.py`](../examples/docs/alpha_over_tracking_error.py) (Offline) | [`solvers/tracking_error.py`](../examples/solvers/tracking_error.py) (Network), [`solvers/target_return.py`](../examples/solvers/target_return.py) (Network) |
| Optimise a sleeve over a fixed core under a tail floor | [Overlay tail floor](overlay_tail_floor.md) | [`overlay_tail_floor.py`](../examples/docs/overlay_tail_floor.py) (Offline) | [`solvers/overlay_tail_floor.py`](../examples/solvers/overlay_tail_floor.py) (Offline) |
| Set and check portfolio constraints | [Portfolio constraints](constraints.md) | [`constraints.py`](../examples/docs/constraints.py) (Offline) | [`solvers/long_short.py`](../examples/solvers/long_short.py) (Network) |
| Read solver outcomes, fallbacks and constraint residuals | [Solver numerics and outcomes](solver_numerics_and_outcomes.md) | [`solver_numerics_and_outcomes.py`](../examples/docs/solver_numerics_and_outcomes.py) (Offline) | — |
| Run a rolling backtest with drift, lag and costs | [Rolling backtests](rolling_backtests.md) | [`rolling_backtests.py`](../examples/docs/rolling_backtests.py) (Offline) | [`getting_started/production_quickstart.py`](../examples/getting_started/production_quickstart.py) (Offline), [`backtests/minimal_backtest.py`](../examples/backtests/minimal_backtest.py) (Network) |
| Limit turnover and account for transaction costs | [Turnover and transaction costs](turnover_and_transaction_costs.md) | [`turnover_and_transaction_costs.py`](../examples/docs/turnover_and_transaction_costs.py) (Offline) | [`comparisons/drift_policy.py`](../examples/comparisons/drift_policy.py) (Network) |
| Case study: strategic and tactical allocation with HCGL covariance | [ROSAA case study](app_rosaa_multi_asset_allocation.md) | [`app_rosaa_multi_asset_allocation.py`](../examples/docs/app_rosaa_multi_asset_allocation.py) (Composed) | — |
| Case study: cryptocurrencies in a diversified portfolio | [Cryptocurrency case study](app_crypto_allocation.md) | [`app_crypto_allocation.py`](../examples/docs/app_crypto_allocation.py) (Offline) | — |
| Case study: from capital market assumptions to a strategic allocation | [MATF-CMA case study](app_cma_strategic_allocation.md) | [`app_cma_strategic_allocation.py`](../examples/docs/app_cma_strategic_allocation.py) (Offline) | — |
| Case study: overlays on a fixed core under a coverage floor | [Smart diversification case study](app_smart_diversification_overlays.md) | [`app_smart_diversification_overlays.py`](../examples/docs/app_smart_diversification_overlays.py) (Offline) | — |
| Stress test a stock-and-option book | [Stress testing with options](stress_testing_with_options.md) | [`stress_testing_with_options.py`](../examples/docs/stress_testing_with_options.py) (Composed) | [`reports/stress_testing_with_options_local.py`](../examples/reports/stress_testing_with_options_local.py) (Local) |

The local tracking-error decomposition in `backtests/` is left out of this table: it is a
historical illustration whose formulas differ from the current risk analytics.

## Run an example

Start with the [offline quickstart](quickstart.md). It uses the packaged monthly multiasset
test fixture and prints results without downloading data or writing files. The fixture's
original-source attribution remains incomplete; it is a fixed test dataset.

Use the interpreter selected in the [installation guide](installation.md), with the package
installed. The commands below assume the repository root is the working directory:
`examples/` is excluded from wheels, and downloading one script may omit its shared imports.
On this Windows/OneDrive checkout, follow the installation guide's external-environment
setup and use a C-local source export for execution.

```console
python -m examples.solvers.one_date
python -m examples.solvers.minimum_tracking_error --sample
python -m examples.backtests.minimal_backtest --sample
python -m examples.solvers.long_short --sample
```

The [quickstart notebook](../examples/getting_started/production_quickstart.ipynb) mirrors the
canonical Python script. Its hosted setup installs the released package and needs a network
connection; the analysis then uses the packaged fixture.

For the three-objective strategic allocation, risk budgeting and the inverse
55/35/10 fit, install the `riskbudget` extra. The inverse fit uses the whole
sample to match average capital weights. It is a descriptive exercise.

```console
python -m pip install "optimalportfolios[riskbudget]"
python -m examples.backtests.multiasset_saa
python -m examples.solvers.risk_budgeting --sample
python -m examples.backtests.balanced_risk_budgets --sample
```

For a composed factor-model or cluster comparison, install FM alongside OP:

```console
python -m pip install optimalportfolios factormodels
python -m examples.comparisons.hrp_linkage_semantics
```

For a Yahoo-backed solver example, install the published `data` extra first:

```console
python -m pip install "optimalportfolios[data]"
python -m examples.solvers.min_variance
```

Downloaded prices and generated results can change on later runs. Check the selected script's
main guard, data window and output paths before running it. Module execution selects its default
scenario; it does not execute every branch of a `Locals` enum.

### Unattended execution lanes

The [classifier and runner](../.github/scripts/run_examples.py) derives lanes from Python imports.
Its current inventory is **38 offline, 11 composed, 31 network, 80 unattended examples**. The **6 local-data workflows** ending in
`*_local.py` are excluded; this manual category also includes the optional skfolio bridge
using the packaged fixture. Each catalogue row below states the classification.

```console
python .github/scripts/run_examples.py --list
python .github/scripts/run_examples.py --lane offline --jobs 2
python .github/scripts/run_examples.py --lane composed --jobs 2
```

`--list` classifies all examples and runs none. A composed label means FM or FL is reachable
through the example import closure. A network label takes precedence when `yfinance` is reachable
directly or through intra-`examples` imports, including imports inside optional branches.
This is a dependency classification, not a network sandbox or proof that every possible mode is
offline. For example, the HRP comparison's optional `--check-pypfopt` mode needs an additional
comparison package; its default run uses OP and the statistical clustering dependency.

The runner starts each selected module in a separate interpreter, sets `MPLBACKEND=Agg` unless
a backend is already set, and defaults to a 900-second timeout per module. It returns failure
if an example fails, times out, or the selected lane is empty. Headless execution suppresses
interactive plot windows; it does not suppress file writes.

The [examples workflow](../.github/workflows/examples.yml) runs the offline lane and the
introductory, solver and execution tests on Linux, Windows and macOS with Python 3.12
and the `riskbudget` extra. The tests also exercise the offline `--sample` routes
of scripts classified as Network. Its network lane is scheduled daily and advisory
(`continue-on-error`). The [installation guide](installation.md#locked-and-resolved-versions)
explains which dependency versions the PR gate and a pip installation use.

## Layout

```text
examples/
  getting_started/   offline quickstart, notebook and core analytics walkthrough
  data/              shared Yahoo loaders and local universe builders
  solvers/           objective-specific examples
  execution/         Exact, Ranked, Kernel and audited fallback on synthetic inputs
  backtests/         complete rolling workflows
  comparisons/       comparisons of methods or configurations
  covar_estimation/  covariance and factor-model examples
  alphas/            signal profiling
  reports/           manually prepared portfolio reports
  docs/              canonical scripts of the documentation pages
  figures/           existing documentation previews
```

The catalogue is organized by analytical purpose. The lane describes execution prerequisites,
independently of the folder: an estimator example can use synthetic inputs, and a backtest can
use either a packaged fixture or live downloads.

## Examples versus development runners

Automated contracts live in `src/optimalportfolios/**/tests/*_test.py`. Component development
runners live beside production modules in `run_local/*_run.py`. For example:

```console
python -m optimalportfolios.optimization.general.run_local.quadratic_run
python -m optimalportfolios.alphas.signals.run_local.signals_run
python -m optimalportfolios.utils.run_local.gaussian_mixture_run
```

These source-checkout tools expose `Locals` and `run_local(local=...)`, share development data
under `optimalportfolios.run_local.data`, and are excluded from built distributions. Inspect
their prerequisites before selecting a scenario. They are separate from the unattended example
lanes. The five repository-level `*_local.py` workflows below also require manual preparation
of local data or optional tooling.

## `getting_started/` — offline entry point

| Source | Lane | Purpose |
|---|---|---|
| [Core analytics](../examples/getting_started/core_analytics.py) | Offline | Compare four allocations on one date and isolate trading costs on a rolling minimum-variance portfolio. |
| [Production quickstart](../examples/getting_started/production_quickstart.py) | Offline | Six assets from the packaged monthly fixture; EWMA covariance, constrained minimum variance and a QIS backtest. Prints weights, NAV and runtime. See the [calculation and execution conventions](quickstart.md). |

## `oss_portfolio_pipeline/` — composed public ETF study

Start with [run_local.py](../examples/oss_portfolio_pipeline/run_local.py) and the
[pipeline guide](https://github.com/ArturSepp/OptimalPortfolios/blob/main/examples/oss_portfolio_pipeline/README.md).
Install the composed stack with FactorModels, FactorLasso and QIS. The sample uses
CLARABEL and simulated prices. It makes no network requests and saves no reports.

```console
python -m examples.oss_portfolio_pipeline.run_local
```

Select `2020-02-29` in the runner to inspect Friday's decision, the turnover
audit and the cost of execution. The returned `study.explain_rebalance()` shows
the latest executed target with a subsequent valuation. The same study function
supports cached or supplied prices and explicit Yahoo downloads. Use `--plan`
on the CLI to check the solver, stages and number of strategy paths before running.

Network labels reflect reachable acquisition imports. The composed source CI
tests the complete synthetic workflow under `examples/oss_portfolio_pipeline/tests/`.
The examples and their tests stay outside the wheel.

| Source | Lane | Purpose |
|---|---|---|
| [__main__.py](../examples/oss_portfolio_pipeline/__main__.py) | Network | Command-line entry point with a preview of dates, stages and solver. |
| [attribution.py](../examples/oss_portfolio_pipeline/attribution.py) | Network | Model-layer portfolio attribution from supplied pipeline outputs. |
| [backtest.py](../examples/oss_portfolio_pipeline/backtest.py) | Network | Active portfolio optimisation and QIS holdings accounting. |
| [config.py](../examples/oss_portfolio_pipeline/config.py) | Offline | Public ETF universe, fixed benchmark and study configuration. |
| [covariance.py](../examples/oss_portfolio_pipeline/covariance.py) | Network | Monthly factor covariance estimation through FM and FL. |
| [data.py](../examples/oss_portfolio_pipeline/data.py) | Network | Validated Yahoo price acquisition and external cache provenance. |
| [diagnostics.py](../examples/oss_portfolio_pipeline/diagnostics.py) | Network | Factor, alpha and portfolio diagnostics for a completed run. |
| [factors.py](../examples/oss_portfolio_pipeline/factors.py) | Network | Financed factor portfolios and their causal volatility targets. |
| [factsheets.py](../examples/oss_portfolio_pipeline/factsheets.py) | Network | QIS portfolio factsheets from completed pipeline results. |
| [pipeline.py](../examples/oss_portfolio_pipeline/pipeline.py) | Network | Input preparation and seeded sample prices. |
| [rebalance.py](../examples/oss_portfolio_pipeline/rebalance.py) | Network | Link a decision to its audit, executed holdings, turnover and cost. |
| [reporting.py](../examples/oss_portfolio_pipeline/reporting.py) | Network | Aligned portfolio, turnover, cost and tracking-error tables. |
| [run_local.py](../examples/oss_portfolio_pipeline/run_local.py) | Local | PyCharm entry point with an offline sample and four public ETF presets. |
| [stress.py](../examples/oss_portfolio_pipeline/stress.py) | Network | Scenario analysis from supplied fitted risk and portfolio results. |
| [study.py](../examples/oss_portfolio_pipeline/study.py) | Network | Shared study plan and workflow for the local runner, Python and CLI. |
| [study_output.py](../examples/oss_portfolio_pipeline/study_output.py) | Offline | Index one run's files, effective settings and manifest hashes. |

## `execution/` — audited portfolio execution

Work through the [execution examples guide](execution_examples.md) in order.
All six default commands use synthetic inputs and run without a commercial licence.

| Source | Lane | Purpose and prerequisites |
|---|---|---|
| [Coordinated trades](../examples/execution/coordinated_trades.py) | Offline | A tight cash band makes a sale and purchase inseparable. Change the trade cap from one to two. |
| [From holdings to orders](../examples/execution/trade_list.py) | Offline | Trace a model exit, a fixed holding, a closed trading date and a small move. Reconcile mandatory and discretionary trades to cash. |
| [Seven-asset problem](../examples/execution/portfolio_problem.py) | Offline | Inspect model weights, annual risk, bounds, overlapping groups and legal trade sizes. |
| [Exact-primary policy](../examples/execution/policy.py) | Offline | Inspect the actual engine, fallback reason, audited trades and model gaps. Ranked takes over if Exact fails its acceptance checks. |
| [Matched method comparison](../examples/execution/compare_methods.py) | Offline | Compare ticket or cost settings with Ranked. Optional `--native` requires licensed MOSEK for Exact and Kernel. |
| [Position cap comparison](../examples/execution/position_cap.py) | Offline | Solve one book without a cap and under tighter caps on the number of holdings. Optional `--native` requires licensed MOSEK for Exact and Kernel. |

## `integrations/` — optional portfolio bridges

| Source | Lane | Purpose and prerequisites |
|---|---|---|
| [skfolio targets evaluated by QIS](../examples/integrations/skfolio_targets_local.py) | Local | Optional skfolio fitting on the packaged monthly fixture; explicit labels, cutoffs, execution dates, exclusions and QIS trade costs. Install the pinned optional packages in the [interoperability guide](skfolio_interoperability.md). Prints gross/net NAV and costs offline; dedicated optional tests execute this manual workflow. |

## `data/` — fixtures

These helpers include downloaded market data; they are not all frozen test fixtures.

| Source | Lane | Purpose and prerequisites |
|---|---|---|
| [Shared ETF universes](../examples/data/universe.py) | Network | `fetch_benchmark_universe_data()` downloads 15 ETFs across five groups and returns six objects: prices, benchmark prices, group loadings, benchmark weights, group labels and factor proxies. `fetch_minimal_universe_data()` downloads eight ETFs and returns prices, benchmark prices and group labels. |
| [S&P 500 universe builder](../examples/data/sp500_universe_local.py) | Local | Reads the historical-constituents CSV named by `SP500_FILE` under the resource directory's `sp500/` subdirectory. It creates Yahoo or Bloomberg price/inclusion bundles. The main guard selects `CREATE_UNIVERSE_DATA_WITH_BLOOMBERG`, which requires the Bloomberg integration and access; select the Yahoo scenario explicitly for its free-data path. |

The S&P 500 constituent history is sourced from the
[historical-components repository](https://github.com/fja05680/sp500). Inspect the pinned filename
in the builder and supply that input before execution. Inclusion indicators do not recover
delisted price histories missing from the chosen data provider.

## `solvers/` — one demo per single-objective solver

The files illustrate selected single-date or rolling entry points. Their branches and supported
constraints differ; consult the [optimization guide](optimization_module_readme.md) and
[constraints contract](constraints.md) before changing objectives.

The eight Network solvers from minimum variance through target return accept
`--sample` for an offline decision with synthetic data. They also accept
`--one-step` for a single decision using downloaded inputs. Without either flag,
they run their rolling workflows. The rolling settings can differ. For instance,
the momentum example uses a 6% tracking-error cap on one date and 5% when rolling.

Start with `minimum_tracking_error --sample`. The ten holdings start at 10% each.
US equity must fall to 3%. Selling and reinvesting seven percentage points alone
would consume 14% gross turnover. The minimum-tracking-error solution also trims
Treasuries and adjusts other positions. Look for about 20.69% gross turnover and
0.59% annual tracking error. A positive change is a buy. The change column is in
percentage points of portfolio value.

| Source | Lane | Purpose |
|---|---|---|
| [One-date inputs](../examples/solvers/one_date.py) | Offline | Inspect the ten synthetic holdings and four group totals before choosing a solver. |
| [Minimum variance](../examples/solvers/min_variance.py) | Network | `rolling_quadratic_optimisation` with its default `MIN_VARIANCE` objective. |
| [Minimum tracking error](../examples/solvers/minimum_tracking_error.py) | Network | `wrapper_minimise_tracking_error` and `rolling_minimise_tracking_error`; find a feasible portfolio close to a benchmark. |
| [Maximum Sharpe](../examples/solvers/max_sharpe.py) | Network | `rolling_maximize_portfolio_sharpe` with estimated means and covariance. |
| [Maximum diversification](../examples/solvers/max_diversification.py) | Network | `rolling_maximise_diversification`; compare portfolio diversification under constraints. |
| [Risk budgeting](../examples/solvers/risk_budgeting.py) | Network | `rolling_risk_budgeting` with equal or specified risk budgets. |
| [Inverse risk-budget boundary](../examples/solvers/inverse_risk_budget_bonds.py) | Offline | Synthetic central weights of an equity sleeve, a residual sleeve and two bond indices, under three illustrative covariance regimes, show why a non-positive average marginal risk contribution, or an overweight that persists at a tiny positive budget, requires holding the affected asset at its central weight while the other risk budgets are fitted. No private inputs, network or local files are required. |
| [CARA mixture](../examples/solvers/carra_mixture.py) | Network | `rolling_maximize_cara_mixture`; expected utility under a fitted Gaussian mixture. The filename retains the historical `carra` spelling. |
| [Alpha with a tracking-error budget](../examples/solvers/tracking_error.py) | Network | `rolling_maximise_alpha_over_tre`; alpha allocation relative to an ETF benchmark. |
| [Alpha with a target return](../examples/solvers/target_return.py) | Network | `rolling_maximise_alpha_with_target_return`; includes yield and price-return inputs from its own loader. |
| [Long-short allocation](../examples/solvers/long_short.py) | Network | `--sample` runs the quarterly long-short backtest offline. Individual limits of ±25% and net limits of ±100% allow nonzero net exposure. |
| [Overlay tail floor](../examples/solvers/overlay_tail_floor.py) | Offline | Synthetic core and overlay inputs with a homogeneous return-floor constraint. See the [overlay methodology](overlay_tail_floor.md). |

## `backtests/` — end-to-end rolling workflows

| Source | Lane | Purpose and outputs |
|---|---|---|
| [Minimal ETF backtest](../examples/backtests/minimal_backtest.py) | Network | Use `--sample` for synthetic daily prices, 52-week EWMA span, quarterly targets and next-observation trades. The default downloads eight ETFs and produces QIS factsheets. Writes a PDF and three preview images; see output handling below. |
| [Multiasset strategic allocation](../examples/backtests/multiasset_saa.py) | Offline | Uses the packaged monthly fixture, a 36-observation EWMA span and annual decisions. Requires `riskbudget`. The default `OBJECTIVE_SWEEP` prints asset and group weights for three covariance-based objectives; other branches compare NAVs or apply group constraints. |
| [Balanced risk budgets](../examples/backtests/balanced_risk_budgets.py) | Network | Use `--sample` for the synthetic fit with the `riskbudget` extra. The downloaded example infers budgets from a 55/35/10 SPY/IEF/GLD allocation and compares the resulting weights and risk contributions with the static portfolio. Set `is_60_40` to use 60/40 SPY/IEF. The default `ILLUSTRATE_WEIGHTS` scenario writes a PDF to the configured output path. |
| [Tracking-error decomposition](../examples/backtests/tracking_error_decomposition_local.py) | Local | Loads `dow30_prices.csv` through `get_resource_path()`; configure the resource path or prepare the input there. The copy under `examples/data/` is not selected automatically. Imports `yfinance` even when its download helper is not called. Compares total-risk contributions with standalone diagonal-risk magnitudes. |

For current risk-model analytics, use the QIS implementation described in the
[minimum-tracking-error guide](minimum_tracking_error.md). The local decomposition script is a
historical illustration with its own formulas. Its signed diagonal quantities are not an
additive decomposition of total tracking error.

## `comparisons/` — A-vs-B sweeps

These are implementation and sensitivity examples; a comparison does not establish future
performance or a general ranking of optimizers.

| Source | Lane | Purpose and prerequisites |
|---|---|---|
| [Portfolio objectives](../examples/comparisons/optimisers.py) | Network | Compare objectives on shared prices; writes a multi-portfolio report and preview. |
| [Covariance estimators](../examples/comparisons/covar_estimators.py) | Network | Compare EWMA and factor-model configurations with a common objective; writes a report and preview. |
| [EWMA span sensitivity](../examples/comparisons/parameter_sensitivity.py) | Network | Maximum diversification with weekly EWMA spans 5, 13, 26, 52, 104; writes a report and preview. |
| [Risk-budgeting formulations](../examples/comparisons/risk_budgeting_ccd_vs_scipy.py) | Offline | A fixed three-asset covariance compares the internal risk-budgeting solver with a squared-risk-contribution SLSQP formulation. The result is specific to these inputs and formulations. |
| [HRP linkage semantics](../examples/comparisons/hrp_linkage_semantics.py) | Composed | Fixed four-asset inputs isolate direct correlation distances versus distances between distance profiles, using the same allocation routine. The optional external-package comparison is outside the default run. |
| [Local S&P 500 span comparison](../examples/comparisons/sp500_minvar_spans_local.py) | Local | Weekly EWMA spans 26, 52, 104, 208. Requires the Yahoo CSV bundle from the S&P 500 builder and downloads SPY for benchmarking. Writes a factsheet. |
| [Drift-policy comparison](../examples/comparisons/drift_policy.py) | Network | Compare previous target weights with drift-adjusted decision-date weights under a minimum-variance turnover budget. Its diagnostic is measured at decision dates; consult the [turnover guide](turnover_and_transaction_costs.md) for actual lagged trades. |

The span numbers above are EWMA smoothing parameters measured in return observations,
not half-lives or fixed rolling windows. The [covariance guide](covariance_estimators.md)
defines the decay convention. Legacy source comments and calendar-style labels can be
imprecise; use the configured frequency and numerical span. No fixed percentage turnover
improvement is implied by the drift-policy example.

## `covar_estimation/` — estimator demos

| Source | Lane | Purpose |
|---|---|---|
| [Simulated factor returns](../examples/covar_estimation/simulate_factor_returns.py) | Offline | Generate synthetic factors and assets with a known covariance structure. |
| [LASSO covariance](../examples/covar_estimation/lasso_covar_estimation.py) | Network | Fits LASSO factor models to Yahoo asset and benchmark prices downloaded at module import; compares frequencies and estimated exposures. |
| [Mixed estimation frequencies](../examples/covar_estimation/demo_covar_different_estimation_freqs.py) | Composed | Synthetic factor data compare business-daily, Wednesday-weekly and month-end asset/factor frequencies, with covariance heatmaps. See [mixed-frequency data](mixed_frequency_data.md). |

A script's network classification remains unchanged when a particular mode can reuse local inputs.
Follow the CSV workflow's separate fetch/load commands and explicit C-local `--data-dir`.

## `alphas/` — signal profiling demos

| Source | Lane | Purpose |
|---|---|---|
| [Alpha-signal profiling](../examples/alphas/profile_alpha_signals.py) | Network | Carry, low-beta and momentum on a bond ETF universe; builds trailing distribution yields from Yahoo dividend history and produces a QIS multi-strategy report. |

The profiler compares equal-weighted portfolios selected by signal rank with an equal-weight
universe benchmark. It isolates a selection rule without solving a portfolio optimization.
Read the [alpha-signal guide](alphas_module_readme.md), including its timing conventions, and
[signal diagnostics and alpha-rank portfolios](signal_diagnostics_and_profiling.md) before interpreting the example as a
historical trading result.

## `reports/` — portfolio reports

| Source | Lane | Purpose and prerequisites |
|---|---|---|
| [Options stress report](../examples/reports/stress_testing_with_options_local.py) | Local | A stock-and-option stress report using FCGL clusters, QIS stress-report APIs and VOP pricing. Requires `vanilla_option_pricers` and `yfinance`; fetches Yahoo prices unless a verified cache is available. Use explicit C-local cache and fresh output paths. See the [stress-testing guide](stress_testing_with_options.md). |

## `docs/` — canonical scripts of documentation pages

Each script is the canonical example of one documentation page: the page shows excerpts of
it, and the script asserts every number the page quotes. The test suite runs every script,
and some also draw the page's teaching exhibit. Base examples run after
`pip install optimalportfolios`; composed examples require `factormodels` alongside OP.
Two need other checkout files: the overlay
script imports a repository example, and the cryptocurrency script reads the tracked 2023 panel
under `papers/`.

| Source | Lane | Purpose and prerequisites |
|---|---|---|
| [GLS factor-premia inference](../examples/docs/gls_factor_premia.py) | Composed | The [GLS guide](gls_factor_premia.md): synthetic index/factor prices, FactorLasso loadings and historical alpha, FM premium/interval estimates checked independently by weighted QR, and zero/half/full alpha views. |
| [Factor diagnostics and attribution uncertainty](../examples/docs/factor_diagnostics_workflow.py) | Composed | Existing FactorLasso estimates/HAC/bootstrap, MATF spanned/orthogonal alpha and QIS risk/accounting; independent references and a prespecified conditional Gaussian coverage experiment. |
| [Alpha over tracking error](../examples/docs/alpha_over_tracking_error.py) | Offline | The worked example of the [alpha over tracking error](alpha_over_tracking_error.md) page: the closed-form active weights against the solver, the tracking error from `qis.RiskModel`, the utility weight that reproduces the forced solve, group limits and the yield-target variant. |
| [Alpha signals](../examples/docs/alphas_module_readme.py) | Composed | The worked examples of the [alpha signals](alphas_module_readme.md) page: every signal family against its formula, cross-sectional and within-cluster scoring, cluster extraction, mixed cadences, point-in-time signals, the `AlphasData` container and rolling EWMA means. |
| [Capital market assumptions to strategic allocation](../examples/docs/app_cma_strategic_allocation.py) | Offline | The script of the [MATF-CMA case study](app_cma_strategic_allocation.md): CMAs and covariance from one synthetic loading matrix, and the strategic allocation by alpha over tracking error against mandate benchmarks. |
| [Cryptocurrencies in diversified portfolios](../examples/docs/app_crypto_allocation.py) | Offline | The script of the [cryptocurrency case study](app_crypto_allocation.md): the four methods on a synthetic panel with a fat-tailed asset, and on the tracked 2023 price panel of the paper (ETF-derived columns only); needs a source checkout for that panel. |
| [ROSAA case study](../examples/docs/app_rosaa_multi_asset_allocation.py) | Composed | The configuration of the [ROSAA case study](app_rosaa_multi_asset_allocation.md) on a synthetic panel with known loadings: a rolling HCGL factor covariance, strategic risk budgets and a tactical alpha-over-tracking-error overlay, with the mechanism asserted at every quarter end. |
| [Smart diversification with portfolio overlays](../examples/docs/app_smart_diversification_overlays.py) | Offline | The script of the [smart diversification case study](app_smart_diversification_overlays.md): regime Sharpe contributions, convexity premia and the regime-mixture covariance in qis on a simulated 60/40 core and four overlays, and the fixed-core maximum Sharpe ratio under coverage floors on the Bear-regime loss. |
| [CARA utility under Gaussian mixtures](../examples/docs/cara_gaussian_mixture.py) | Offline | The worked example of the [CARA mixture](cara_gaussian_mixture.md) page: the closed-form objective against Monte Carlo, the one-component reduction to mean-variance, the in-house mixture fit and its annualisation, and a crash component's effect on the allocation. |
| [Portfolio constraints](../examples/docs/constraints.py) | Offline | The worked examples of the [portfolio constraints](constraints.md) page: a forced solve against an optimality certificate, hard and soft residuals, universe alignment and frozen-group waivers, and a tracking-error limit as a hard row and as a penalty. |
| [Covariance estimators](../examples/docs/covariance_estimators.py) | Offline | The worked example of the [covariance estimators](covariance_estimators.md) page: direct EWMA covariance against an explicit weighted sum, three monthly observations against exact weights, the rolling grid, and rolling estimates unchanged by later prices. |
| [Factor covariance with HCGL](../examples/docs/factor_covariance_hcgl.py) | Composed | The worked example of the [factor covariance](factor_covariance_hcgl.md) page: an HCGL fit on two cadences assembled from its components, orthogonal and empirical residuals, cadence penalties, factors as clustering references, and point-in-time rolling fits. |
| [Hierarchical risk parity and cluster budgets](../examples/docs/hierarchical_risk_parity_and_cluster_budgets.py) | Composed | The worked example of the [hierarchical risk parity](hierarchical_risk_parity_and_cluster_budgets.md) page: two linkage conventions on a four-asset fixture, recursive bisection against an independent implementation, group budgets through the rolling risk-budgeting solver, and HRP, equal risk contribution and cluster budgets on one block universe. |
| [Implied risk budgets](../examples/docs/implied_risk_budgets.py) | Offline | The worked example of the [implied risk budgets](implied_risk_budgets.md) page: closed-form budgets of one covariance, the round trip through the risk-budgeting solver, the hold rule for hedging assets, and one budget vector fitted to a rolling path. |
| [Incomplete histories](../examples/docs/incomplete_histories.py) | Offline | The worked example of the [incomplete histories](incomplete_histories.md) page: frozen bounds from a stored baseline, drift with a missing price, three holdings paths against an exact ledger of units and cash, covariance filtering and an EWMA state reset. |
| [Maximum diversification](../examples/docs/maximum_diversification.py) | Offline | The worked example of the [maximum diversification](maximum_diversification.md) page: inverse-volatility weights for two assets, the correlation-matrix identity checked against CVXPY, the equal-correlation property, a binding cap, and a rolling allocation on simulated prices. |
| [Mean-variance objectives](../examples/docs/mean_variance_objectives.py) | Offline | The worked example of the [mean-variance objectives](mean_variance_objectives.md) page: minimum variance, tangency and utility portfolios against their closed forms, the Charnes–Cooper and SLSQP routes of maximum Sharpe, and utility portfolios on the frontier. |
| [Minimum tracking error](../examples/docs/minimum_tracking_error.py) | Offline | The worked example of the [minimum tracking error](minimum_tracking_error.md) page: a capped allocation against an optimality certificate, the rolling table, input filtering and covariance stabilization, and the tracking-error cost of each added constraint. |
| [Mixed-frequency data](../examples/docs/mixed_frequency_data.py) | Composed | The worked example of the [mixed-frequency data](mixed_frequency_data.md) page: monthly and quarterly return buckets, momentum windows against endpoint ratios, per-cadence scoring, and a mixed-frequency factor covariance against native per-bucket fits. |
| [Completed optimisation output](../examples/docs/completed_output.py) | Offline | Supplied annual alphas and covariance, accepted solver outcome, independent KKT and Cholesky checks; explicit optional table export. |
| [Choosing an objective](../examples/docs/optimization_module_readme.py) | Offline | The worked examples of the [objective router](optimization_module_readme.md): every objective on one five-asset example against its closed form, the dispatch routes, `OptimiserConfig` defaults across the public entry points, and the compilers. |
| [Overlay tail floor](../examples/docs/overlay_tail_floor.py) | Offline | The worked example of the [overlay tail floor](overlay_tail_floor.md) page: the fixed core and sleeve, the floor against an equality solution and an optimality certificate, the floor coefficients and their rescaling, and the sleeve as the floor tightens. Imports the repository solver demo, so it needs a source checkout. |
| [Ex-ante risk contributions and betas](../examples/docs/portfolio_risk_analytics.py) | Composed | The worked example of the [risk analytics](portfolio_risk_analytics.md) page: Euler contributions, benchmark betas against a regression, and the hand-off to `qis.RiskModel`. |
| [Risk budgeting](../examples/docs/risk_budgeting.py) | Offline | The worked example of the [risk budgeting](risk_budgeting.md) page: budgets met against an independent conic solve, the closed-form diagonal case, and a binding cap against its optimality conditions. |
| [Rolling backtests](../examples/docs/rolling_backtests.py) | Offline | The worked examples of the [rolling backtests](rolling_backtests.md) page: a toy unit ledger, drift against executed holdings, a monthly rolling backtest with costs and lag, and target against drifted weights through quarterly trades. |
| [Signal diagnostics](../examples/docs/signal_diagnostics_and_profiling.py) | Offline | The worked example of the [signal diagnostics](signal_diagnostics_and_profiling.md) page: the rank IC of a synthetic score against its population value, quintile portfolios and their spread, the rank profiler and the per-component diagnostics, and a score's value inside an optimiser. |
| [Solver numerics and outcomes](../examples/docs/solver_numerics_and_outcomes.py) | Offline | The worked example of the [solver numerics](solver_numerics_and_outcomes.md) page: the floored factorisation, NaN filtering, outcome acceptance, fallbacks, residuals and the elastic feasibility diagnosis. |
| [Target return and target volatility](../examples/docs/strategic_allocation_targets.py) | Offline | The worked example of the [strategic allocation](strategic_allocation_targets.md) page on the packaged monthly fixture: the frontier duality round trip at a return and a volatility target, infeasible and slack targets, and where the utility form meets the hard one. |
| [Stress testing with options](../examples/docs/stress_testing_with_options.py) | Composed | An offline version of the [stress testing](stress_testing_with_options.md) workflow: a fixed factor model, Black-Scholes repricing of short options, conditional scenario completion, and the P&L split into delta and gamma parts. |
| [Turnover and transaction costs](../examples/docs/turnover_and_transaction_costs.py) | Offline | The worked examples of the [turnover and transaction costs](turnover_and_transaction_costs.md) page: turnover budgets against a stored baseline, executed trades against an exact currency ledger, reported turnover and costs, and the turnover penalty frontier. |
| [Universe data and unsmoothing](../examples/docs/universe_data_and_unsmoothing.py) | Offline | The worked example of the [universe data](universe_data_and_unsmoothing.md) page: a validated `UniverseData`, its loadings in group constraints and budgets, and an appraisal-smoothed private-equity series unsmoothed against the simulated truth. |

## Recommended reading order for newcomers

1. Run the [quickstart](quickstart.md) and [core walkthrough](../examples/getting_started/core_analytics.py) on the same six assets.
2. Inspect [one-date inputs](../examples/solvers/one_date.py), then try [minimum tracking error](../examples/solvers/minimum_tracking_error.py) and [momentum](../examples/solvers/tracking_error.py) with `--sample`.
3. Compare the [long-only](../examples/backtests/minimal_backtest.py) and [long-short](../examples/solvers/long_short.py) backtests with `--sample`. Both use daily prices and a lag of one business day.
4. Explore [strategic allocation](../examples/backtests/multiasset_saa.py) and [implied budgets](implied_risk_budgets.md).
5. Use [execution examples](execution_examples.md) to reconcile current holdings, targets and trading rules.
6. Continue to [ETF comparisons](../examples/comparisons/optimisers.py), [LASSO covariance](../examples/covar_estimation/lasso_covar_estimation.py) or a [supplied risk model](rolling_factor_covar_from_csv.md).

## Conventions used across the demos

Each script specifies its own sample, return frequency, estimation span, decision cadence,
implementation lag and transaction costs. There is no single date window or cost rate shared
by all examples. The [rolling-backtest guide](rolling_backtests.md) explains why a lag counts
price observations and why drift at a decision date can differ from holdings at execution.

### Output paths and preview images

Console-only and plot-only examples need no factsheet file. Scripts that call
`optimalportfolios.local_path.get_output_path()` use the configured output destination;
inspect that resolved path before execution rather than assuming it is outside the checkout.
In a checkout the default is `<repository>/outputs`. Set the `OPTIMALPORTFOLIOS_OUTPUT_PATH`
environment variable to send that output to another directory without editing `settings.yaml`.

Four scripts also write directly to `examples/figures/` relative to their own source files:
the [minimal backtest](../examples/backtests/minimal_backtest.py),
[objective comparison](../examples/comparisons/optimisers.py),
[span comparison](../examples/comparisons/parameter_sensitivity.py), and
[covariance comparison](../examples/comparisons/covar_estimators.py).
Running them in the primary checkout can overwrite existing documentation previews.
Run such examples in a disposable C-local source export on this host.

The [documentation analytics pipeline](documentation_standard.md#analytical-conventions-and-figures)
provides the separate, registered route for generating and reviewing all six synthetic
documentation previews together. An example run alone is not a reviewed publication or a
refresh of every displayed image. Keep data as-of dates, fixed sample dates and generation
timestamps distinct.

## Migration note

This layout reorganises the previous flat structure. If you have notebooks or
scripts referencing the old paths, update as follows:

| Old module → Current module |
|---|
| `examples.universe` → `examples.data.universe` |
| `examples.optimal_portfolio_backtest` → `examples.backtests.minimal_backtest` |
| `examples.solve_risk_budgets_balanced_portfolio` → `examples.backtests.balanced_risk_budgets` |
| `examples.computation_of_tracking_error` → `examples.backtests.tracking_error_decomposition_local` |
| `examples.multi_optimisers_backtest` → `examples.comparisons.optimisers` |
| `examples.multi_covar_estimation_backtest` → `examples.comparisons.covar_estimators` |
| `examples.parameter_sensitivity_backtest` → `examples.comparisons.parameter_sensitivity` |
| `examples.risk_budgeting_pyrb_vs_scipy` → `examples.comparisons.risk_budgeting_ccd_vs_scipy` |
| `examples.sp500_minvar` → `examples.comparisons.sp500_minvar_spans_local` |
| `examples.long_short_optimisation` → `examples.solvers.long_short` |
| `examples.sp500_universe` → `examples.data.sp500_universe_local` |
| `alphas.profile.profile_alpha_signals` → `examples.alphas.profile_alpha_signals` |

The last row moves an example out of the library's alpha package; it had also shadowed the
exported profiling function.

## See also

- [Installation and contributor environment](installation.md)
- [Optimization entry points](optimization_module_readme.md)
- [Constraints](constraints.md), [covariance estimation](covariance_estimators.md) and [backtest timing](rolling_backtests.md)
- [Documentation and analytics standard](documentation_standard.md)

## References

- [OptimalPortfolios software citation](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff)
- [QIS software citation](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff)
- [FactorLasso software citation](https://github.com/ArturSepp/FactorLasso/blob/main/CITATION.cff)
