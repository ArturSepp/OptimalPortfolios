# Changelog

## [Unreleased]

## [10.5.0] - 2026-12-31

**Plain long-only risk budgeting runs on the base installation.** With weights
in [0, 1] and no group constraints, the solver skips both projections and no
longer raises `ImportError` when `quadprog` is absent. On the 12-, 40- and
120-asset comparisons, each weight changes by less than 1e-12. Tighter
instrument bounds or group constraints still require `optimalportfolios[riskbudget]`.

**The CARA mixture dispatcher uses 312 returns by default.** With
`MAX_CARA_MIXTURE`, `compute_rolling_optimal_weights` now fits each mixture
on 312 returns instead of 20, matching the backtest adapter and direct rolling
fit. Pass `roll_window=20` to reproduce the earlier results.

### Added

- The ten rolling optimisers, `compute_rolling_optimal_weights` and
  `backtest_rolling_optimal_portfolio` accept an `outcomes` dictionary.
  Each solve records its decision and the target weights. The new
  `summarise_rolling_outcomes` table reports acceptance, fallback sources
  and hard constraint violations. With prices and targets it also reports
  the absolute weight on assets without a finite quote.

## [10.4.0] - 2026-12-28

**Demeaned EWMA covariance estimates change.** At span 52 the long-run scale
of every entry in the ordinary matrix rises by a factor of 1.0596, with a larger
correction early in a history. Individual estimates depend on the observed path.
`demean=False` is unchanged.

### Changed

- `estimate_current_ewma_covar`, `EwmaCovarEstimator.fit_current_covar` and
  `fit_rolling_covars` use QIS 6.6.0 or later. Each fit retains the first genuine
  return, centers on the current weighted mean and uses the observed-weight
  divisor. Assets need two returns. The review calendar is unchanged.
- Missing returns no longer reset a fitted variance to zero. A delisted asset
  can retain positive estimated risk and receive a target weight. Use explicit
  inclusion indicators to enforce eligibility.
- Volatility normalization preserves the historical correlation and uses
  corrected marginal variances. The standalone `compute_returns_from_prices`
  transform and the carry and momentum trading signals keep their historical
  scales.

## [10.3.0] - 2026-12-23

- Add `OptimizationOutcome.constraint_diagnostics_frame()` for signed constraint
  slack and shadow prices from accepted single-date alpha-over-tracking-error
  utility solves. No extra solve is needed. Missing prices are not zeros.
  The existing `residuals_frame()` columns and solver objectives are unchanged.

- Require QIS 6.4.1 or later for skewness and kurtosis calculations with single-precision prices.

- Require Docutils 0.23.1 or later to address CVE-2026-144963 and CVE-2026-144966.
  Documentation builds use Python 3.13. Runtime Python support is unchanged.

- Require CVXPY below 1.10 for compatibility with constraint diagnostics and
  the execution sizing cache. The locked version remains 1.9.4.

- Add the runnable example `examples/execution/position_cap.py`. It solves one
  synthetic book without a cap and under caps of eight to three holdings, with
  Ranked by default and Exact and Kernel with `--native`, and restates the
  production capacity check before each solve.

- Add optional `Constraints.volatility_covar` and dated `volatility_covar_dict`
  in rolling alpha-over-TRE. Only the hard portfolio volatility ceiling and its
  residual use this covariance. Objectives, tracking error and supplied benchmark
  beta loadings are unchanged. Omitting it retains the single-model behaviour.

## [10.2.0] - 2026-12-18

- Breaking removal of the operational MIQP: the module `execution.legacy_miqp`
  with `solve_legacy_miqp_portfolio`, the configuration class
  `ExactExecutionConfig`, and the `exact_execution` field of
  `ExecutionPolicyConfig` and its subclasses. Passing `exact_execution=` now
  raises `TypeError`; there is no alias. Release 10.1.0 is the last that ships
  them. Exact, Ranked and Kernel Execution are unchanged by the removal.
- Qualify the native Exact adapter for CVXPY 1.9.4, the release in `uv.lock`.
  The adapter accepted only CVXPY 1.9.2, but the lock has pinned 1.9.3 or 1.9.4
  since 2026-11-06. In a locked environment with MOSEK, every native Exact and
  Kernel solve therefore failed and the policy fell back to Ranked. CI has no
  MOSEK, so those tests skipped. CVXPY 1.9.4 builds native MOSEK tasks and
  inverse maps identical to those of 1.9.2 on the execution tests and the E6 ETF
  path. The qualified releases are `QUALIFIED_CVXPY` and `QUALIFIED_MOSEK_API` in
  `execution/exact_execution.py`, and the Static workflow now fails a pull
  request whose lock pins any other. Numerics and tolerances are unchanged.
- Add an optional cap on the number of noncash holdings to Exact and Kernel
  Execution: `ExecutionRules.position_cap` and `ExecutionPolicyConfig.position_cap`,
  default `None`, which leaves every graph, audit verdict and delivery unchanged.
  `apply_position_cap` applies a cap to a prepared problem: optional held names may
  also be sold to zero, and with a cap `build_execution_target` leaves a new model
  entry as an optional candidate. Under a cap the state compiler gives every interval
  that contains zero and positive weights a separate zero state, so the count of
  holdings is exact at zero. Preparation rejects a capped problem. The production
  functions raise before any solve when the holdings `n`, cap `P`, optional tickets
  `B` and held names with a zero state, `X_m` mandatory and `X_o` optional, satisfy
  `n - P > X_m + min(B, X_o)`. The Ranked search is not extended; the common audit
  rejects a delivery above the cap and now reports the count as `holdings`. The cap
  is qualified for the `CORRIDOR` domain only.
- Utility optimisation now enforces an explicit `max_target_portfolio_vol_an`
  alongside benchmark beta limits. The volatility ceiling applies independently
  of risk and turnover penalties. Portfolios without a configured cap retain
  the previous behaviour.
- The ETF portfolio example now runs offline. Integration tests, documentation
  and network examples use FactorModels 0.8.0. The base installation still
  works without FactorModels.

## [10.1.0] - 2026-12-15

- Support linear limits expressed as a fraction of invested holdings and a
  variable investment budget in the Exact and Ranked execution models.
- Allow settlement cash to move independently of the trade count under a variable
  budget. Check frozen holdings against the original portfolio after filtering
  and omit unbounded policies from invested allocation audits.
- Raise the minimum Python version to 3.11.5 so Dependabot can update QIS
  to 6.1 or later across all supported Python versions.

## [10.0.4] - 2026-11-18

- Add Kernel Execution as a separate public engine with charged perspective
  guidance, one pass of restricted mixed-integer subproblems, and independent
  original-domain and restricted-domain audits. Incumbent comparisons and stage
  cutoffs use the full scored objective, including proportional costs.
- Export `KernelConfig` and `wrapper_kernel_execution`. Native subproblems require
  MOSEK. Their bounds apply to restricted subproblems, not the global problem.
  Existing Exact and Ranked implementations, the Exact-primary policy, hard
  constraints and audit tolerances are unchanged.

## [10.0.3] - 2026-11-17

- Add optional signed weight scores and proportional costs to the matched Exact
  and Ranked execution objective, including cached sizing, conditional trade
  priorities, relaxations and native incumbent retention. Defaults retain pure
  tracking variance. Costs remain relative to original holdings, including on
  trade reversals and replacements; risk diagnostics remain separately reported.
- Add an optional Ranked elapsed-time allowance with best-audited-incumbent
  retention across restarts. In-flight work can overrun the allowance. Preserve
  existing search defaults, preparation, constraint semantics and audit tolerances.
- Report native absolute gaps alongside relative gaps in original objective units.

## [10.0.2] - 2026-11-15

- Reserve numerical headroom on execution group rows while retaining admitted
  reference exposures. Exact records each incumbent's tracking variance and
  accounts separately for the time spent on fixed-state group repair.

## [10.0.1] - 2026-11-03

- Add an experimental supplied-CMA allocation helper with explicit tracking-error,
  name-cap and group-allocation constraints, independently checked risk diagnostics,
  and rejection of inaccurate or fallback solutions. Existing optimiser defaults
  and public dispatchers remain unchanged.
- Retire the execution-paper bundle from the public checkout and enforce the
  consolidated workspace's entirely local publication boundary in policy checks,
  documentation and the paper inventory. Historical released archives remain unchanged.
- Align unattended examples with completed calendar month-end momentum observations
  and an explicitly selected CLARABEL solver; harden workflow network retries and
  automate verified dependency-update merges and failure alerts.


## [10.0.0] - 2026-10-30

- Breaking execution API naming: `execution.ranked_execution`,
  `execution.exact_execution`, and `execution.policy` replace the V2 namespace.
  Exact and Ranked retain the released objective, domain and audit tolerances.
- Retire the V1 ranked projection and its optional fallback. Ranked abstention
  remains a failure; Exact primary retains independently audited Ranked fallback.
- Keep the older operational model separate as `execution.legacy_miqp`.
  Historical 9.2.0 replication remains pinned to its original package and names.

All notable changes to optimalportfolios are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Repair the universe/unsmoothing example for the current QIS AR(1) default while
  retaining explicit regression checks for the supported earlier AR(2) profile.
  Refresh the article and registered teaching exhibit together; OP transformation
  defaults, algorithms and simulation inputs remain unchanged.
- Keep the licence-free native-adapter test double independent of newer CVXPY
  internal classes, so the same protocol checks execute at the declared dependency
  floor. The production native-version guard remains unchanged.

## [9.2.0] - 2026-10-29

- Add an explicit matched CORRIDOR MIQP primary policy with lazy, independently
  audited V2 fallback on the same prepared domain. Default native controls are
  10 seconds, one thread and a 1e-4 original-variance relative gap. Native errors,
  absent audited native witnesses, invalid deliveries and inconsistent bounds
  trigger fallback; valid time-limited audited incumbents remain eligible.
  Preserve all portfolio constraints and audit tolerances. This opt-in policy
  does not change existing V2/V1 fallback or operational MIQP selections.

- Restore the matched Exact native objective constant before optimisation so its
  relative stopping gap is measured against original tracking variance. Avoid
  adding that constant again during inversion, and report native incumbents and
  bounds in original units. Preserve the objective, constraints, all tolerance
  values, operational MIQP and Rosaa production; qualify the corrected matched
  MIQP primary with audited V2 fallback on six independently rolling portfolios.
- Preserve supplied discretionary trade intervals when common V2/Exact preparation
  anchors a holding inside its corridor within the existing zero tolerance.
  Retain exact positive numerical-zero holds inside their original bounds instead
  of imposing a spurious holding-floor purchase during preparation.
  Continue to pin and count genuine compulsory repairs, and retain explicitly
  declared fixed corridor exceptions. Preserve objectives, constraints, audit
  tolerances and Rosaa production; qualify matched MIQP with audited V2 fallback
  on independently rolling holdings.
- Tighten the matched V2 Exact adapter's native integer feasibility setting from
  1e-4 to 1e-9 and balance its quadratic cone without changing the quadratic,
  correcting false optimal termination on public overlapping-group cases.
  Preserve fixed-state QP and continuous relaxation graphs. Retain raw native bounds and flag contradictions with
  delivered incumbents at the existing objective comparison scale. Preserve the
  objective, compiled constraints, audit tolerances, V2 heuristic, operational
  MIQP and Rosaa production; rerun matched public comparisons.
- Reuse verified CVXPY layouts for V2 conditional sizing, avoiding repeated graph
  compilation while retaining every search trial, fresh native solves, numerical
  retry rules and independent audits. Fall back to the original compiler for
  incompatible layouts or other solvers; preserve V1, Exact and MIQP.
- Restore complete documentation coverage for the redirect-target checker by
  documenting its HTML anchor parser; preserve executable behavior.
- Recover a V2 three-position replacement missed by improving-only search using
  bounded restarts from cached audited alternatives. Stop at the first improving
  branch and complete its pair neighbourhood under the existing trial controls.
  Preserve earlier incumbents, the objective, executable constraints, acceptance
  tolerances, V1, MIQP and Rosaa production; report fresh-holdout outcomes and cost.
- Complete V2's scarce-ticket search with a final interval-screened pair phase,
  bounded by the square of the existing rescue allowance across the existing
  anchor limit. Retain joint resizing of selected trades and all earlier audited
  incumbents. Preserve the objective, sizing constraints, audit tolerances, public
  defaults, V1, MIQP and Rosaa production; report the additional search cost.
- Extend V2 combination search with bounded include/exclude guidance around both
  the completed incumbent and tentative relaxed support, including empty optional
  incumbents. Audit every proposed combination through unchanged original-domain
  sizing, retain earlier incumbents, and finish with a replacement sweep. Preserve
  numerical tolerances, public configuration defaults, V1, MIQP and Rosaa production.
- Diversify V2 scarce-ticket search with bounded continuous guidance that
  temporarily excludes incumbent names, replacement rescue around infeasible
  rounded seeds, and final replacement sweeps. Cache original-domain audited
  sizing results across branches and retain the completed incumbent. Recover
  the five public development counterexamples without changing the objective,
  constraints, audit tolerances, Rosaa production or its installed packages.
- Extend V2 scarce-ticket search with an independently sized perspective-guided
  support, complete single-replacement sweeps and capacity-neutral pair replacements.
  Retain the completed original search whenever the extension fails to improve it.
  Preserve the objective, prepared domains, acceptance tolerances and public defaults;
  record the additional bounded search cost. No Rosaa runtime or lock is changed.
- Require QIS 5.44.5 or later for composed source/wheel qualification and the
  public pipeline's attribution study. Its deterministic zero-effect HAC fix
  resolves the QIS 5.44.4 limitation recorded below; keep base installs unchanged.
- Cover MIQP frozen and forced-zero coordinates and the independent audit after
  numerical-dust cleanup with portable regressions; retain the 100% coverage gate.

## [9.1.5] - 2026-10-26

### Changed

- Consolidate the public Ranked Execution manuscript and portable 302-ETF
  benchmark runner, with anonymised identifiers and separately distributed
  numerical inputs. Retain the full internal research workspace locally.
- Unify execution-method references and practical integration documentation,
  and include the supplied-input portfolio pipeline examples.
- Preserve all runtime package code from 9.1.2: V2 production execution,
  independently audited V1 fallback and operational MIQP are unchanged.

### Fixed

- Register the OSS pipeline modules in the example catalogue and place their
  numerical pytest suites in a dedicated tests directory, excluded from example
  execution and exercised by composed source CI. Preserve every numerical test
  body. Use the matching published FactorModels 0.3.0 in composed workflows
  and install the documented data extra for the pipeline provenance tests.
- Link the repository-only pipeline guide through its public source URL so
  strict Sphinx builds do not treat it as an absent documentation source.

### Known issues

- The repository-only pipeline's optional feature-attribution study can fail
  with published QIS 5.44.4 when a feature has an exactly zero effect and its
  HAC alpha p-value is undefined. Six attribution fixture checks expose this
  in a clean environment. A locally modified QIS installation is not a portable
  workaround; production execution and the shipped OP package tests are unaffected.

## [9.1.4] - 2026-10-26

- Not published: strict documentation validation found a repository-only guide
  linked as a Sphinx source. Publication was stopped before upload; the original
  tag is retained unchanged.

## [9.1.3] - 2026-10-26

- Not published: the source release gate rejected the new example catalogue and
  test-layout omissions before upload. The original tag is retained unchanged.

## [9.1.2] - 2026-10-26

### Fixed

- Recover a V2 preparation tie-break that becomes infeasible after fixing a
  near-integral native repair prefix. Re-prove discrete repair selection with
  independent HiGHS precision and presolve disabled, retaining the original
  excursion and turnover caps, hard domain, shared deadline and return audit.
  Genuine breaches and unproved retries remain failures. V1 and operational
  MIQP are unchanged.

## [9.1.1] - 2026-10-26

### Added

- Add V2 common risk-neutral preparation and an opt-in production adapter. The
  adapter preserves supplied lifecycle, calendar and hard group rules, enforces
  actual-ticket minima and caps, and accepts a supplied V1 fallback only after
  the same independent audit. Preparation records compulsory pins and corridor
  exceptions separately from risk optimisation. Existing V1 and MIQP defaults
  remain unchanged; consumers explicitly select V2.

### Changed

- Restart V2 coordinated search from an improved incumbent for at most three
  anchors, sharing the existing total support-trial budget. This recovers useful
  third trades exposed by a jointly sized pair without changing any constraint
  or audit tolerance; `RankedConfig.improvement_passes=1` retains the prior search.

- Migrate composed FactorModels examples and integration tests to the published
  FM 0.3.0 completed-result contract: named snapshot fields, explicit raw-FL risk
  adapters and prepared opportunity/report inputs. Base optimisation remains
  independent of FM. These development workflows require FM 0.3.0.

### Fixed

- Refresh the teaching-exhibit provenance after the FM 0.3.0 example updates.
  Execution implementation and tolerances are unchanged from the qualified candidate.

- Stabilise V2 compulsory preparation after the existing excursion, turnover
  and repair-count objectives: select tied repair identities lexicographically,
  then prefer retained holding states in identity order before continuous sizing.
  Keep numerical-only legal endpoint corrections and whole numerical corridors
  within the existing zero-trade convention, without giving them a material
  repair interval or repair-count cost; pin their endpoints before risk search.
  Require proven tie-break optima within the existing shared deadline. Preserve
  hard constraints, audit tolerances, V1, MIQP and Rosaa production selection.

- Eliminate satisfied constant instrument/group rows from V2 fixed-state sizing
  after funded-coordinate substitution. Exact zero coefficients and unchanged
  endpoints determine removal; keep constant contradictions and every movable
  row. This resolves a CLARABEL iteration-limit stall without changing solver or
  audit tolerances, ticket rules, or native integer hulls. V1, operational MIQP
  and Rosaa production settings remain unchanged.

- Size mandatory intervals with no discretionary tickets before evaluating
  ranked additions. A feasible prepared base need not be the best mandatory-only
  portfolio; previously a non-improving optional selection could hide this case.
  Preserve constraints, audit tolerance, V1 and operational MIQP.

- Refine an Exact candidate rejected only by the group audit with at most one
  fixed-state convex sizing solve inside the remaining Exact time budget. Keep
  the original constraints, audit tolerance and native status; accept only a
  separately audited improvement and record its source. Genuine infeasibility
  remains rejected. V2 Ranked, V1 and operational MIQP are unchanged.

- Compile V2 group constraints with the existing per-row audit tolerance, shared
  by ranked sizing, matched Exact and continuous relaxations. Preserve original
  limits and independent validation: breaches beyond the declared tolerance still
  fail. This resolves tiny pinned-group contradictions without changing ticket,
  holding, funding or instrument-bound rules. V1 and operational MIQP are unchanged.

- Recover V2 sizing after a CLARABEL numerical error with one fresh attempt
  without automatic equilibration. Retain the identical QP, solver tolerances
  and original-space audit; reported infeasibility is not retried. Record native
  attempt counts per sizing trial. V1 and operational MIQP are unchanged.

- Let V2 ranked execution test coordinated optional trades after its existing
  sizing and improvement passes, including useful pairs that scalar ranking
  misses. Rank one- or two-instrument state changes by funded quadratic gain
  and jointly size a bounded shortlist under the existing audit. The existing
  `rescue_trials` setting separately caps this pass; `exchange=False` disables it.
  Constraints, numerical tolerances, V1 and operational MIQP are unchanged.

## [9.0.1] - 2026-10-24

### Fixed

- Apply V1's existing group-bound rounding contract consistently during feasibility
  rescue and final sizing. A rescue that closes a material gap to a rounding-sized
  residual now reaches the audited sizing solve instead of being rejected early.
  Preserve the 0.5 bp group-rounding limit, cash bounds, mandatory pins, strict
  original-bound scopes and target-band policies. V2 and MIQP are unchanged.

## [9.0.0] - 2026-10-24

- Require QIS 5.44.3, including the bounded joint-unsmoothing implementation, and refresh
  the unsmoothing worked example and reviewed teaching exhibits. Fixed inputs and
  independent numerical references are preserved.

- Move the production ranked implementation to `optimalportfolios.execution.v1`,
  retaining unnumbered module aliases and the opt-in guarded/branched methods.
  Add generic target/instruction preparation, target-band ranking, audited cash-start
  recovery and same-date target retry. Consumers supply class labels and policy maps.
- Add `optimalportfolios.execution.MIQP` for Operational Exact, preserving alpha,
  position/ticket caps, repair-on-touch and live/history/inception contracts.
  V2 and its matched Exact comparator retain their separate formulation.
- Share model-support classification at 1e-6 without altering raw model targets or
  the 1e-8 holding/trade tolerance. Add `preserve_model_directions` to resolved V1
  problems and rescue calls so production relaxed rescue retains its original signs.

### Supplied-input namespace

- Move the supplied-input opportunity solver to `optimalportfolios.optimization.opportunity`
  and remove `optimalportfolios.matf`. Update imports of `OpportunityModel`,
  `OpportunitySolution`, `solve_opportunity` and `portfolio_opportunity_metrics` to
  the new module. No compatibility shim remains; the solver implementation,
  defaults, tolerances and numerical behaviour are unchanged.
- Move adjacent tests under `optimization/tests` and update the composed FactorModels
  callers and documentation. Historical research environments and provenance stay intact.

- Fix `UniverseData.load()` with pandas 3.1 and QIS 5.38.1 by passing an explicit
  boolean date-order default to the shared CSV loader. Saved prices, metadata,
  and group loadings retain their existing round-trip behavior.

## [8.0.0] - 2026-10-22

- Publish the supplied-input API as a major release. Factor-model construction and
  estimation belong to separately installed FactorModels/FactorLasso; OP depends
  on QIS and accepts prepared covariance, risk context, alphas and diagnostic tables.
  Removed factor-estimator exports and compatibility aliases require callers to
  migrate to the upstream packages.
- Require Python 3.11 or later. Install `optimalportfolios[riskbudget]` explicitly
  for the existing quadprog projection backend; ordinary imports and base
  optimisation do not require it.
- Include the opt-in `optimalportfolios.execution.v2` prepared execution API and
  optional `exact` extra. Existing execution entry points and solver tolerances
  retain their established behavior.
- Verify composed workflows against the public `factormodels==0.1.0`
  distribution and retain the independently supplied base-package boundary.

- Adapt composed workflows and documentation to the upstream `factormodels`
  namespace (FactorModels). OP continues to consume supplied inputs without a
  FactorModels or FactorLasso runtime dependency. The private verification repository
  and its existing access configuration remain unchanged; numerical algorithms and
  dependency resolutions are unchanged.

## [8.0.0rc2] - 2026-10-21

### Prepared execution research API (local, unpublished)

- Integrate the qualified `optimalportfolios.execution.v2` namespace into the
  owning package: immutable prepared problems, executable states, independent
  audits, ranked selection and joint sizing, matched Exact wrappers and optional
  relaxation bounds. Import v2 explicitly to opt in. Existing execution exports,
  production dispatch, defaults and numerical algorithms are unchanged.
- Add the optional `exact` extra for the qualified MOSEK interface. Ordinary
  imports and ranked sizing do not require it. Native starts remain guarded by
  their qualified canonicalisation versions, and native bounds remain diagnostic.
- Preserve the execution paper's separately frozen inputs, source and research
  wheel. It does not depend on the development worktree or this candidate version.

### Supported Python

- Require Python 3.11 or later. The supported dependency range includes the
  reviewed Pillow security fix available on that Python floor.

## [8.0.0rc1] - 2026-10-19

### Local release candidate (unpublished)

- Prepare the supplied-input optimisation boundary and explicit `riskbudget` extra
  for release-candidate verification. This candidate remains local and unpublished;
  its date records candidate preparation, not a PyPI publication or production cutover.
- Align package, citation and lockfile identity without changing solver algorithms,
  numerical defaults, public APIs or the resolved dependency versions.
- Retain OP's MIT source licence and the complete supplemental dependency notices.
  TradableFactors is a separately supplied upstream pipeline; OP's base installation
  requires neither TradableFactors nor FactorLasso.

### Optional risk-budgeting backend

- Move `quadprog` to `optimalportfolios[riskbudget]` and load it only when a
  risk-budgeting projection is requested. A missing backend raises an actionable
  installation error; the existing algorithm, public signatures and numerical
  tolerances are unchanged when the extra is installed.
- Verify base imports and installed tests without quadprog, TF or FL; test the
  unchanged backend separately. This development change is not yet a PyPI release.
- Package the full supplemental OpenBLAS/LAPACK notices for the exact reviewed
  Windows SCS and SparseDiffPy binaries. Dependency and bundled vendor terms remain
  distinct from OP's MIT source licence.

### Completed-output documentation and TF workflow ownership

- Document the finite supplied-input allocation, separate solver outcome, date and
  units contract, mutability and explicit inspection-table export in a base-install
  offline example with independent numerical checks.
- Move factor covariance, GLS and CMA methodology to TradableFactors. OP keeps
  concise ownership handoffs and existing incoming section anchors; its EWMA and
  solver documentation remain here.
- Remove the OP-only six-file CSV loader/fetch workflow and its canonical example.
  Use the installed TF bundle API and its explicit load, fit and persistence steps.
  Existing historical receipts and reviewed analytical images are unchanged.

### Breaking supplied-input boundary: 8.0.0.dev1 (2026-10-18)

- Remove FactorLasso from runtime dependencies and delete its root aliases and
  the risk-labelling shim. OP imports and runs from supplied inputs without TF/FL.
- Replace `PortfolioOptimisationResult.covar_data` with optional covariance or QIS
  RiskModel context and prepared diagnostic tables. Full selected covariance owns
  total risk; approximate diagonal-reference components are explicitly labelled.
- Move cluster extraction/pooling and statistical opportunity, uncertainty and
  universe diagnostics upstream to TF. Keep OP signal formulas, EWMA and constrained
  solving; opportunity solvers accept prepared covariance and uncertainty arrays.
- Separate persistent base/composed source and installed-wheel checks. Breaking
  API removals carry no forwarding layer. This development checkpoint does not
  cut over Rosaa or paper production environments.

### Breaking migration checkpoint: 8.0.0.dev0

- Factor covariance estimation, GLS/CMA diagnostics, factor risk export and their
  method-specific reports now belong to `tradablefactors`. The old OP modules and
  exports are removed. Use `FactorCovarEstimator.fit_current` / `fit_rolling` and
  the completed TF results; current fits require an explicit information cutoff.
- Plain covariance execution paths construct `qis.RiskModel` directly. Optimisation
  algorithms, constraints and numerical defaults are unchanged.
- This branch is a composed development checkpoint requiring TF alongside OP.
  Remaining internal factor consumers and root FactorLasso exports are removed in
  stage 5 before release; Rosaa and paper production environments cut over later.
  See the TF migration guide for replacement APIs. Historical experiment receipts
  remain attached to their frozen source and dependency cohort.

### Added

- L2: opt-in executed-state decisions via `backtest_with_qis_state`, `ExecutedState`
  and `ExecutedRollingResult` in `optimalportfolios.optimization`. Policies receive
  observed-price prefixes and actual QIS units, weights, cash and NAV. QIS retains
  execution and accounting ownership, including implementation lag, transaction costs
  and unavailable-quote freezes. Existing drifted-target rolling wrappers and defaults
  are unchanged. The bounded cash-security workflow replays prefixes; it does not add
  a broker interface or a resumable execution engine. See [executed-state decisions](
  docs/rolling_backtests.md#optional-executed-state-decisions).
- L3: chronological fit/select/evaluate via `select_portfolio_model`, `ChronologicalFold`
  and `PortfolioSelectionResult` in `optimalportfolios.optimization`, reusing L2.
  Fresh training-only policy factories use explicit observation-based purge and embargo
  bounds. Independent cash-start inner folds select on mean net simple total return;
  one refitted policy then runs on a separately scored, untouched outer period.
  User callbacks remain responsible for causal preprocessing and data access; arbitrary
  event-label cross-validation and repeated outer-period tuning are outside this API.
  See [chronological model selection](
  docs/rolling_backtests.md#chronological-portfolio-model-selection).
- Compatibility: these six additive names are exported by `optimalportfolios.optimization`
  and are available through the existing package-root re-export. Their execution-state
  contract was introduced against QIS 5.37; the current OP
  package requires `qis>=5.38.1`. Install the current declared dependencies rather than
  treating the feature's historical floor as the full package support floor.

## [7.22.1] - 2026-10-17

- Regenerate the registered teaching exhibits and their reviewed provenance after the
  factor-return default documentation update. Preserve the GLS numerical implementation,
  replication inputs and dependency pins from 7.22.0.
- Supersede the unpublished 7.22.0 artifact attempt, whose tagged-source checks caught
  the stale unsmoothing exhibit fingerprint before publication.

## [7.22.0] - 2026-10-17

### GLS resolution and uncertainty extensions

- Add residual visibility and scale-normalized factor resolution diagnostics;
  retain conditional own-residual-scale Student-t intervals as the default.
- Add explicitly supplied forecast-covariance, reference-scale and adviser
  disagreement scenarios, with full cross-covariance for provider contrasts.
  Scenario ranges never replace the default intervals or claim forecast accuracy.
- Add paired loading/alpha stability bands with matching-baseline provenance,
  seed summaries and visible rank/solver failure counts. Preserve the original
  projector and historical replication estimates.
- Extend the optional three-page inference report with these separate diagnostics,
  preserving contributor tables, leave-one-out ranges and forecast-box sensitivity.

### Factor return units and compatibility

- FactorCovarEstimator propagates per-factor ReturnTypes through regression, clustering references and covariance; omitted mappings retain LOG.
- Require QIS 5.38.1 for the released factor-return conversion and index-ordering contract.

- Cover mismatched asset-vector lengths in the Sharpe-accounting public entry points after
  GLS delegation moved the older error-path check; retain the 100% coverage gate.

- Keep executable missing-price documentation compatible with both the QIS dependency floor
  and its retained-holdings behavior from 5.37; refresh the holdings exhibit and provenance.
- Skip the Python 3.11+ release-helper calendar check on Python 3.10, while retaining the
  runtime metadata checks on every supported interpreter.

## [7.22.0.dev1] - 2026-10-16

- Add reusable GLS residual-opportunity diagnostics: factor/control-orthogonal
  alpha capacity, a conditional alpha-estimation noise floor, and residual
  breadth with an explicit, audited one-pass correlation repair. Reuse the
  existing whitened-SVD rank policy; add independent null-space and spectral
  references, strict label validation and degenerate-subspace checks.

## [7.21.0] - 2026-10-16

- Validate release calendar dates in the publication timezone, including around
  UTC midnight, while continuing to reject future publication dates.
- Preserve available asset residual history before a factor's inception by matching
  the regression's missing-predictor treatment; retain missing responses and wholly
  unavailable factor rows. Add orthogonal and empirical covariance regression checks.
- Document the OP-owned GLS workflow across the architecture, CMA, examples and allocation guides; add the `matf/gls_diagnostic/README.md` contributor guide with explicit total/excess forecast and alpha-admission contracts.
- Add `matf.gls_diagnostic` for provider-implied factor premia, whitened-SVD GLS geometry, factor-mimicking portfolios, conditional Student-t intervals and forecast-box sensitivities. Preserve existing OP calling interfaces and report schemas. FactorLasso remains responsible for historical factor estimation; the GLS layer needs no new FactorLasso API or release.

## [7.21.0.dev4] - 2026-10-15

- Report the new Carry FX blend with its construction, conditional intervals and
  sensitivity tables, while retaining correctly labelled historical futures-basket
  reports. Do not show G10/EM pair tests for single-carry models.
- Render unavailable carry factors, volatilities and intervals as N/A, and label
  custom pair contrasts with their actual factors. Verify numerical inference
  against independent weighted-QR references using the existing dependencies.
- Make the existing SLSQP status-8 regression coverage deterministic across
  platforms, including constraint rejection and other failure statuses.

## [7.21.0.dev3] - 2026-10-14

- Add opt-in individual precision and residualized pair identification diagnostics,
  native and volatility-normalized common/spread contrasts with conditional CIs,
  shared-premium F tests and declared-margin equivalence tests. Keep risk factors
  separate and preserve all frozen forecasts and numerical diagnostic tables.
- Include completed identification results in the three-page provider report,
  retaining factor contributions, forecast shocks and leave-one-out ranges.
- Support refitted single-FX-Carry reports, including conditional premium intervals,
  factor-mimicking weights and separately labelled adviser sensitivity envelopes.

## [7.21.0.dev2] - 2026-10-14

- Add opt-in conditional GLS Student-t intervals and joint premium covariance,
  with explicit fixed-model Gaussian error assumptions, residual degrees of
  freedom and unavailable rank/scale cases. Keep frozen diagnostic results intact.
- Display pointwise conditional intervals for every provider scenario alongside
  existing forecast sensitivities and leave-one-out ranges.

## [7.21.0.dev1] - 2026-10-14

- Add a shared three-page provider inference report with explicit forecast vintage,
  horizon, cash and alpha conventions, scenario comparisons, signed factor
  contributors and identification diagnostics. Preserve unavailable factor
  coordinates in reduced universes and leave all numerical inputs unchanged.
- Add frozen-model factor identification and influence diagnostics: asset forecast
  gaps times GLS multipliers, exact 25 bp single-forecast sensitivities, weighted
  loading overlap and conditional information shares.
- Recompute GLS after each asset omission and report factor-premium ranges and
  influence. Exclude nonidentified deletion coordinates explicitly. Preserve
  existing forecasts, fitted loadings, accounting and factor contributions.
- Show compact sensitivity and deletion ranges in CMA reports; retain complete
  numerical detail in the new optional result tables.

## [7.20.0] - 2026-10-13

- Attribute each GLS factor-premium revision to asset-level CMA adjustments.
  Keep minimum-norm coordinate offsets explicit for rank-deficient designs and
  validate that full asset contributions plus offsets reconcile to each revision.
- Add compact top-two/bottom-two contributor tables for every MATF factor in
  both alpha views while retaining the existing residual tails in three pages.

## [7.19.0] - 2026-10-13

- Add a zero-admitted-alpha diagnostic counterfactual holding the risk model,
  calibrated premia, other return channels and scenario shocks fixed.
- Add an optional two-view PDF with a factor-premium comparison and five largest
  positive / five most negative GLS residuals in each view, including their
  squared-Sharpe contributions. Existing single-view rendering remains available.

## [7.18.0] - 2026-10-13

- Unify GLS projection, splitting and factor-mimicking calculations under one
  whitened SVD rank policy. Fix disagreement at the numerical rank cutoff while
  preserving the frozen full-rank CMA reference results.
- Add construction-aware CMA diagnostic inputs and results, full-forecast and
  admission Sharpe accounting, configured admission checks, identification and
  covariance reconciliation. Forecasts and estimation policies are unchanged.
- Add a separate compact CMA PDF renderer consuming the stored numerical result.
  Reports identify rank deficiency, missing diagnostics and illustrative policy
  limits, and retain complete tables outside the PDF.

## [7.17.0] - 2026-10-06

- Add `ExecutionBranchConfig.reserve_swap_budget`, defaulting to True for
  compatibility. False completes the swap-disabled deletion path before using
  spare projections for support exchange, preserving its incumbent under a fixed
  logical budget and no wall-clock stop. Original guards and total work stay fixed.

## [7.16.1] - 2026-10-06

- Fix opt-in relaxed-corridor rescue to admit buys and sales from the actual
  intersected hard intervals, including moves against the original model direction.
  Preserve desk pins, mandate bounds, cadence and strict-corridor defaults.

## [7.16.0] - 2026-10-06

- Add opt-in bounded one-for-one execution support swaps with conditional funded
  risk ordering and a bounded continuation beam. Reserve swap attempts from the
  existing shared projection ceiling; keep strict corridors, protected rows,
  original-baseline caps and independent return qualification. Provisional states
  never replace or reset the eligible incumbent. Defaults preserve prior paths.

## [7.15.0] - 2026-10-06

- Add opt-in `ExecutionBranchConfig.reuse_projection_programs`, requiring projection
  reuse. Parameterize only execution box bounds through the existing complete
  constraint compiler; reuse DPP graph/canonicalization for matching immutable
  geometry and fixed policies. Keep native CLARABEL/MOSEK solves cold, refresh each
  request's original audits and detach outputs. Unsupported requests build fresh
  problems, failed solves evict graphs, and logical budgets remain unchanged.
  Report program builds, hits and bypasses separately; the default stays False.

## [7.14.1] - 2026-10-06

- Reduce memory retained by opt-in execution projection reuse through exact
  serialized-byte block deduplication and shared immutable covariance preparation.
  Key preparation by the filtered matrix, asset order and factorization callable;
  preserve PSD repair, per-request constraints, diagnostics and logical budgets.
  Record preparation calls and hits separately in the search summary. Shared
  covariance/factor arrays are read-only; mutable results remain detached.

## [7.14.0] - 2026-10-06

- Add an optional keyword-only `on_incumbent` callback to branched execution.
  Deliver detached copies of the accepted strict baseline and eligible incumbent
  replacements, excluding exploratory states. Preserve search decisions and
  projection budgets; propagate callback failures. This supports external
  checkpoint persistence without imposing a production deadline or changing
  the existing cooperative-clock/reuse restriction.

## [7.13.0] - 2026-10-05

- Add opt-in reuse of identical successful resolved execution projections within
  one branch search. Keep logical projection budgets and search scheduling
  unchanged, report numerical calls and cache hits separately, and rebuild
  per-request execution metadata and funding audits. Require deterministic work
  budgets rather than cooperative wall-clock stopping; preserve disabled defaults.

## [7.12.0] - 2026-10-05

- Add separate opt-in support-plateau and guarded-continuation controls to
  `ExecutionBranchConfig`. Flat counted-trade steps require an exact eligible
  support deletion and retain the original tracking-error allowance. The
  additional guarded path shares the existing projection/removal ceilings.
  Existing defaults, final return guards and production dispatch are unchanged.

## [7.11.2] - 2026-10-07

- Title documentation pages other than the homepage `<page title> - optimalportfolios`
  instead of ending every title with the full site title, which search results cut off. The
  homepage and sidebar keep the full title.
- Add regression tests for the MATF opportunity, uncertainty and universe-diagnostics
  validation and failure contracts.
- No package code, signature or computed value changes since 7.11.1.

## [7.11.1] - 2026-10-05

- Require FactorLasso 1.0.2 or later for the new inference and residual-uncertainty APIs.
- Add opt-in compression of independent legacy and fixed-ranking branches, with
  final acceptance anchored to original production execution and saved checkpoints.
- Bound shared post-baseline projection work, including feasibility rescue, and
  permit the same optional budget on the existing select-then-compress guard.
  Preserve existing unbudgeted defaults and production behavior.

- Preserve empty optional candidate domains when applying explicit tie priorities;
  do not allow pandas alignment to introduce protected rows into selection.
  Add scorer and combined-search regressions for decisions with no optional trades.

- Add opt-in guarded execution proposals and bounded compression with tracking
  error, ticket-size and turnover limits anchored to the original legacy result.
- Add explicit score-tie priorities without reordering numerical inputs. Preserve
  existing scoring defaults and legacy production behavior. Search time limits are
  cooperative between solves and do not provide a hard deadline guarantee.

- Add opt-in FactorLasso residual-correlation risk to opportunity portfolios.
  Optimisation and reporting use the same full risk; diagonal-D dispersion is retained.
- Preserve null risk directions for singular empirical residual covariance using
  the canonical covariance factorizer with a zero eigenvalue floor.

- Add named fixed-model universe comparisons with exact memberships, reprojected
  dispersion, concentration and conditional noise adjustments. Report signed
  changes relative to the declared baseline, including factor-rank changes.

- Extend matched-size universe diagnostics with optional aligned alpha-estimation
  covariance, subset-specific K noise adjustment and effective contributors.
  Signed adjusted values are retained; negative adjusted RMS is undefined.

- Consume FactorLasso linear and quadratic calibration with explicit interval
  methods, scope and support status. Preserve supplied asymmetric endpoints and
  fixed-model interpretation; keep scenario stability separate from confidence.
- Omit the conic penalty expression when the uncertainty radius is zero, restoring
  the exact baseline solver problem. Preserve production risk and alpha estimates.

- Add opt-in funded partial-trade risk scores and explicit alpha/class-weight
  ablations, bounded audited trade removal and exchange, and a full-admission
  continuous corridor diagnostic. Preserve legacy ranking and production defaults.
- Count actual noncash tickets from original holdings and cap total compression
  tracking-error deterioration relative to the initial accepted portfolio.
- Vectorize the common funded calculation in legacy one-shot scoring; retain the
  scalar reference and captured-call parity checks.

- Propagate FactorLasso EWMA-HAC alpha uncertainty through canonical GLS dispersion,
  contributor and removal diagnostics, and fixed-portfolio alpha intervals. Add
  optional jointly specified ellipsoidal alpha penalties to opportunity frontiers;
  portfolio risk continues to use the existing model. Conditional plug-in bounds
  and Gaussian scenario stability are explicitly distinguished.

- Add `optimalportfolios.matf.opportunity` for labelled statistical-alpha dispersion,
  joint funding/factor GLS capacity, native factor access and portfolio diagnostics,
  and long-only unit-funded opportunity frontiers with total and factor TE limits.
  Reuse canonical Sharpe accounting, OP mandate constraints and qis risk reporting;
  failed or infeasible frontier solves return no fallback holdings.
- Report capacity per asset, its square-root normalization and precision-weighted
  common-level-adjusted alpha dispersion; replication excludes zero-cap TAA assets
  from investable sets while retaining the complete fitted risk/reference axis.
- Add frozen-universe diagnostics for seeded equal-size comparisons, A/J/K
  contribution concentration, and single/bundle removal effects. Recompute
  subset GLS projections using the same CMA estimates and canonical accounting;
  report subset variation separately from estimation uncertainty.
- Add `optimalportfolios.execution` for copied, resolved execution inputs, legacy
  cash-funded alpha/TRE ranking, selected-corridor minimum-TRE projection,
  constraint-directed rescue and audited funding/rounding diagnostics.
- Reuse existing OP constraints and solvers. Consumers retain lifecycle, desk
  instruction, cadence, bootstrap and target-retry orchestration. Requested ticket
  allowances retain legacy rescue semantics; this is not a strict-cardinality solver.
- Add portable synthetic numerical tests and an integration contract. These additions do not switch ROSAA production or claim full fund parity.

## [7.11.0] - 2026-10-03

- Add `optimalportfolios.matf.sharpe_accounting` for factor-model achievable squared
  Sharpe, rank-safe GLS forecast/holdings decomposition, factor access diagnostics,
  full/partial overlay capacity and fixed-book completion on a declared hedgeable set.
  Residual covariance accepts diagonal variances or a full positive-definite matrix.
- Fixed-book completion maximizes signed positive Sharpe and distinguishes finite
  weights from unattained supremum bounds; it reports a separate hedge-only comparator.
  Reordered labels, invalid covariance and unattainable exposure targets raise errors.
- Local package milestone for the FAJ profiling roadmap; existing portfolio estimation,
  optimization and backtesting defaults are unchanged.

## [7.10.2] - 2026-10-01

- Add the smart diversification case study, `docs/app_smart_diversification_overlays.md`:
  the overlay allocation of Sepp and Kastenholz (2026), *The Convexity Premium of Portfolio
  Overlays*, forthcoming in the Journal of Investment Management, built on a simulated 60/40
  core and four overlays. qis computes the regime Sharpe contributions, convexity premia and
  regime-mixture covariance, and the fixed-core maximum Sharpe ratio is solved under coverage
  floors on the Bear-regime loss. The canonical script
  `examples/docs/app_smart_diversification_overlays.py` asserts every number on the page and
  draws a new teaching exhibit. The README links the case study.
- Documentation only: the package code is unchanged from 7.10.1.

## [7.10.1] - 2026-10-01

- Fix checkout detection in `local_path` for the src layout. A checkout was treated as an
  installed package, so with the shipped `settings.yaml` placeholder `get_output_path()` and
  `get_resource_path()` used the current working directory. They now use `<repository>/outputs`
  and the repository root, as documented. Installed packages still use the working directory.
- Add the `OPTIMALPORTFOLIOS_OUTPUT_PATH` environment variable. When set, it takes precedence
  over `settings.yaml` and the defaults for `get_output_path()`. The directory is created if it
  is missing, and a path that cannot be created raises `OSError` instead of falling back.
- Raise the minimum qis version from 5.31.0 to 5.33.1, and lock qis 5.33.1. It is the first
  published qis with `qis.regimes.compute_regime_mixture_covar_from_sample` and
  `qis.plot_overlay_allocation_frontier`, which the JOIM overlay example in
  `papers/smart_diversification_joim_2026` calls, and with qis's input validation of EWM spans
  and turnover inputs. The package itself calls no new qis function.
- Lock urllib3 2.8.0, which fixes CVE-2026-97687, CVE-2026-97688 and CVE-2026-97689 in the
  locked 2.7.0. urllib3 is a transitive dependency, and no package floor changes.

## [7.10.0] - 2026-09-30

- Add `LinearConstraints` and `Constraints.linear_constraints` for named signed affine
  policies, with CVXPY/SciPy enforcement, strict universe alignment, signed box
  reachability checks and named residuals. Benchmark-beta convenience APIs remain supported.
- Forward all four FactorLasso residual covariance choices: orthogonal, full empirical,
  exposure-cluster averages and residual-cluster averages. The two cluster choices reuse
  causal empirical preparation and preserve the native residual variances. Older FactorLasso
  installations raise an upgrade error for unsupported cluster choices; the library default
  remains orthogonal.
- **This changes computed values.** Correct nonzero return-floor scaling in fixed-exposure
  maximum Sharpe and enforce return floors in SciPy compilation. Previously a
  negative floor could produce accepted but suboptimal allocations; the SciPy compiler
  omitted floors of either sign, including zero. `set_scipy_constraints` serves every SLSQP
  objective, so a configured `target_return` is now enforced by maximum Sharpe with an
  exposure band, maximum diversification, CARA utility under a Gaussian mixture and the SLSQP
  risk-budgeting path, whose SciPy rows previously omitted it. Existing
  zero-bound CVXPY encodings retain their mathematical formulation. Other transformed
  risk/trading rows remain outside this fix.
- Update the overlay documentation and JOIM companion for the named linear policy and the
  sample-regime covariance helper in qis. Frozen empirical inputs and published tables are
  preserved and compared independently before migration. The documentation cites the
  accepted JOIM paper, Sepp and Kastenholz (2026), by section and equation.

## [7.9.1] - 2026-09-29

- Forward optional FactorLasso expert-prior HAC bandwidths by asset-return cadence;
  preserve configured scalars after successful or failed fits. Existing estimators
  without this optional feature retain their behavior.

- Add the public, derived inputs and manifests for the literal-lambda and native-prior
  CMA paper snapshots. Licensed return histories, factor NAVs and provider inputs remain local.

## [7.9.0] - 2026-09-28

- Organised public paper workspaces under a common publication policy. Crypto replication inputs
  and tests now sit beside their code; the offline CMA and crypto contracts run in CI. Paper
  manuscripts, private inputs and agent records stay outside built distributions, and the
  staged-source policy check rejects unapproved publication paths.

- **This changes computed values.** The low-beta, residual-momentum and residual-reversal
  alphas (standard and cluster constructors) are now point in time under their default
  `mean_adj_type=EWMA`. Their `qis.EwmLinearModel.fit` call passes `init_type=qis.InitType.X0`,
  so each EWMA mean starts at the column's first return instead of the full-sample mean,
  which let later observations move earlier signals. Fixes issue #85.
- **This changes computed values.** Raised the minimum QIS version from 5.26.0 to 5.31.0. Its
  `InitType.X0` seeds each column with its first finite value; earlier QIS seeded a column
  that starts with a missing value, which every return panel does, with zero. Every QIS EWM
  volatility now starts at the first squared return, which moves the early volatility
  normalisation of momentum, residual momentum, residual reversal and carry. The
  `is_apply_vol_normalised_returns=True` covariance kernel no longer seeds its volatility from
  the full array, so that rolling EWMA path is now point in time as well.
- Combined, on the offline multi-asset fixture, momentum and beta-based scores move by up to
  about 0.9 in the first four years of a series, by less than 0.08 in years four to six, by
  less than 0.003 in years six to ten and by less than 1e-5 after that.
- `opt_maximise_diversification` keeps an SLSQP stop with status 8 (positive directional
  derivative for linesearch) and validates it for feasibility like a converged solve. Such
  stops land next to the optimum; rejecting them fell back to drifted previous weights, which
  breached a 0.2 weight cap on the ubuntu CI runners. Solves that converge are unchanged.
- `round_weights_to_pct` now sums to exactly 100 for fully invested weights, as documented. Its
  largest-remainder step counted the bumps as `int(shortfall * 10**decimals)`, and
  floating-point error put that product just below an integer, 28.999999999999996 for a
  shortfall of 0.29, so a bump was lost: 29 weights of 0.033399 and their complement reported
  a total of 99.99. At two decimals this happened whenever 29, 57, 58 or 113 to 116 bumps were
  due, so only allocations of thirty or more assets were affected. The count is now taken on
  the integer-valued floors, which sum exactly. Reported percentages change only where a bump
  was lost; floors above 100, which need weights summing above one, are still left unbumped.
  The docstring example, which naive rounding also got right, now uses an equal three-asset
  allocation, which naive rounding reports as 99.99. `round_weights_to_pct_test.py` checks
  random allocations of 2 to 150 assets at 0, 1 and 2 decimals against exact arithmetic, and
  the rolling backtests page states the guarantee again.
- Add optional fixed `reg_lambda_freq_dict` penalties to `FactorCovarEstimator`
  and `estimate_lasso_factor_covar_data`. Each native return cadence uses its
  calibrated penalty without changing the model's scalar setting. Omitting the
  map preserves existing results and solver defaults.
- `static.yml` now gates declared dependencies against imports with `deptry`, pinned at 0.25.1
  in the `lint` group. Unconfigured, it reported 102 findings, none a defect: `[tool.deptry]` in
  `pyproject.toml` maps PyYAML to `yaml` and records a reason for every ignore, among them the
  deliberately declared `openpyxl` (pandas Excel engine) and `scs` (CVXPY solver pin). Tagged the
  six untagged README code fences as `text` or `bibtex`. Fixes issue #86.
- Read the Docs builds again. Every hosted build from 2026-09-14 to 2026-09-26 failed at
  `uv venv` with `uv: not found`, because pip does not put the uv entry point on the build
  `PATH`, so both `latest` and `stable` kept serving the documentation of 2026-09-14.
  `.readthedocs.yaml` now runs `python -m uv` and creates the environment with the build's
  Python 3.12. The daily `link-health.yml` run gains a job, `.github/scripts/check_rtd_build.py`,
  that fails when the newest finished `latest` build did not succeed. `stable` keeps the old
  site until the next release tag.
- The first build after that fix failed at the next command with a shell syntax error. Read the
  Docs runs each `build.jobs` command as `/bin/sh -c '<command>'` without escaping it, and the
  `--python "$(python -c '...')"` argument contained single quotes. The environment is now
  created with `python -m uv venv --python 3.12`. `readthedocs_config_test.py` rejects a single
  quote or a bare `uv` in any build-job command, so the test matrix of every pull request catches
  both failures, which `docs.yml` cannot see.
- The next build created the environment and then failed with `No module named uv`: once the
  project virtualenv exists, Read the Docs puts its `bin` directory first on `PATH`, so
  `python -m uv` ran the virtualenv's interpreter, which has no uv. uv is now installed with
  `pip install --target "$READTHEDOCS_VIRTUALENV_PATH.uv"` and called by that path in every step,
  so no uv call depends on `PATH`. The guard test now also rejects `python -m uv` and checks that
  every call uses the installed binary.
- Documentation site, first stage of the Read the Docs roadmap (no package change):
  - A new home page organised by reader question, with *the portfolio in one picture*, a Mermaid
    pipeline diagram and a pipeline-ordered sidebar; a conventions, notation and glossary page; a
    research-papers page with the public paper ledger. The optimisation guide becomes "Choosing an
    objective", with a decision diagram; its old title anchor is kept.
  - The API page body is generated at build time from `tools/docs_inventory.json`: every public
    object under the page that explains it, the re-exports from FactorLasso and qis linked to
    their owners, and one table of fields and defaults per mapped configuration dataclass. It
    replaces the hand-kept list, which had missed `average_rolling_weights`. Object pages keep
    their `generated/` addresses.
  - `tools/check_docs.py` reads the public surface and dataclass fields with `ast` and enforces
    one owning page per object and field, the case-study form, the convention card, the excerpt
    rule for canonical example scripts, planned pages and the paper ledger. Mermaid diagrams
    (`sphinxcontrib-mermaid` in the `docs` extra), a canonical-URL and sitemap extension and
    Insight/Pitfall callouts are added to the site.
  - The analytics operator procedure moves from the documentation standard to
    `tools/docs_analytics/README.md`; the standard keeps its rules and section anchors.
- Documentation site, second stage (no package change): the first article written to the
  canonical-script contract, *Maximum diversification*, proves that under long-only full
  investment the portfolio is the minimum-variance portfolio of the correlation matrix rescaled by
  inverse volatility, and that every held asset has correlation 1/DR with it; its script checks
  both against CVXPY. The first case study reports the ROSAA article's design and results and runs
  its three layers offline on a synthetic panel. Teaching exhibits are drawn by the canonical
  scripts of their pages and published with `tools/docs_analytics/teaching.py` into `docs/images/`;
  `tools.docs_analytics.run --verify` checks them together with the README previews, in the Read
  the Docs pre-build and in `docs.yml`. The canonical scripts under `examples/docs/` run in the
  offline examples lane.
- Documentation site, third stage, first batch (no package change):
  - Mathematics now renders on GitHub as it does on the site. Rendering every page through the
    GitHub Markdown API found 25 faults that MyST and VS Code do not show: `<` and `>` in inline
    math, TeX commands such as `\,` and `\{` whose backslash GitHub strips, math opened after a
    hyphen, a display line starting with `+`, and subscripts that GitHub paired as emphasis. The
    pages are fixed, and `tools/check_docs.py` rejects each fault.
  - Pages no longer carry hand-written version stamps; the footer of every page names the
    versions of its build. The installation, quickstart, examples and software-design pages drop
    statements about an unreconciled lockfile that had been resolved.
  - Eleven pages are adopted: the home, conventions, research-papers, installation, quickstart,
    examples, gallery, software-design and comparison pages and the two R2 pilots.
- Documentation site, third stage, second batch (no package change): the mixed-frequency data,
  incomplete histories, covariance estimators and CSV risk-model pages move to the
  canonical-script contract and are adopted.
  - Each page's Python blocks are excerpts of `examples/docs/<page>.py`, which runs them and
    asserts the page against independent references; the four test modules that executed the
    Markdown blocks are replaced by `documentation_examples_test.py`, which runs every page
    script.
  - New teaching exhibits show which observations enter each asset's momentum window on a
    monthly and quarterly panel, and what a missing price does to NAV and holdings between
    rebalancings, on a rebalance date and at entry. The CSV page gains a diagram of its six-file
    workflow.
  - Stale statements are corrected: the normalized-return EWMA kernel is point in time since qis
    5.31.0; `qis.FxRatesData` sorts FX spots and rates; the FX wrapper's zero-return policy can
    be switched off with `zero_return_to_nan=False`.
- Documentation site, third stage, third batch (no package change): the alpha signals, risk
  budgeting, minimum tracking error and overlay tail floor pages move to the canonical-script
  contract and are adopted; four more block-executing test modules are retired.
  - New teaching exhibits: cross-sectional against within-cluster scores of one signal; target
    budgets against achieved risk shares when a cap binds; the tracking-error cost of each added
    constraint; and the overlay sleeve, risk and return as the tail floor tightens.
  - The alpha page is titled "Alpha signals" and states that the beta-based signals are point in
    time since 7.8.1.dev1; its script asserts it for every standard and cluster family. The
    risk-budgeting page describes the solver routing the code uses: CCD with the default box and
    no group rows, otherwise ADMM with a `quadprog` projection.
- Documentation site, third stage, last batch (no package change): the constraints, rolling
  backtests, turnover and transaction costs, and stress testing with options pages and the
  objective router move to the canonical-script contract and are adopted; every methodology page
  now is. Four more block-executing test modules are retired.
  - New teaching exhibits: a tracking-error limit as a hard row and as a penalty; target against
    drifted weights through quarterly trades; the turnover penalty frontier; and the P&L of an
    option book split into delta and gamma parts by scenario.
  - The stress-testing page gains an offline script for its scenario completion and option
    repricing; its frozen market-data run stays as the local runner's output.
  - The router's decision diagram is redrawn to read at column width, and its
    `apply_total_to_good_ratio` table now covers every public entry point: 14 default to `True`,
    8 (including the alpha-over-tracking-error pair) to `False`.
  - The constraints page states that, since 7.8.0, `soft_tracking_error=True` keeps the total
    turnover penalty when no turnover cap is configured.
- Documentation site, fourth stage, first batch of new methodology pages (no package change):
  factor covariance with HCGL, ex-ante risk contributions and betas with the hand-off to
  `qis.RiskModel`, and covariance factorisation, solver outcomes and constraint residuals. Each
  follows the canonical-script contract.
  - The factor-model sections of the covariance estimators page move to the factor covariance
    page, which leaves the covariance estimators page on EWMA. The solver-outcome sections of the
    objective router move to the solver numerics page.
  - New teaching exhibits: the systematic and residual variance split under orthogonal and
    empirical residuals; capital weights against risk shares for four objectives on one
    covariance; and what the eigenvalue floor changes as two proxies become collinear.
  - The conventions and constraints pages now state that only the CVXPY-family wrappers, maximum
    Sharpe included, return an `OptimizationOutcome`; the SciPy wrappers and risk budgeting return
    a Series.
  - `tools/check_docs.py` now reads the target of a link whose label wraps lines, such as long
    image alt text, so a missing exhibit is reported before the Sphinx build.
- Documentation site, fourth stage, second batch of new methodology pages (no package change):
  implied risk budgets from target weights, hierarchical risk parity and cluster risk budgets,
  and universe data and appraisal unsmoothing. Each follows the canonical-script contract.
  - The group-budget, hierarchical risk parity and partially classified group sections of the
    risk budgeting page move to the hierarchical risk parity page, which leaves the risk
    budgeting page on the solver. The README's cluster-aware allocation section links the new
    page.
  - New teaching exhibits: the implied budgets of a target and the weights of one fitted budget
    vector as the stock-bond correlation drifts; capital and risk by block under HRP, equal risk
    contribution and equal cluster budgets; and the autocorrelation and volatility that
    unsmoothing restores to a private-equity series.
  - The universe page states the observed behaviour where the code and its docstrings differ:
    the unsmoothing copy runs the qis AR(2) default, and resets `liquidity_ac_id`.
- Documentation site, fourth stage, third batch of new methodology pages (no package change):
  minimum variance, quadratic utility and maximum Sharpe; strategic allocation with a target
  return or a target volatility; and CARA utility under Gaussian mixtures. Each follows the
  canonical-script contract; no content moves.
  - New teaching exhibits: the three mean-variance objectives on one frontier; the target-return,
    target-volatility and utility routes on one frontier, with the penalty weight at which the
    utility form meets a volatility target; and the allocation to a fat-tailed asset against risk
    aversion with one and three mixture components.
  - The pages state where the code differs from its docstrings: the Charnes–Cooper route of
    maximum Sharpe rescales only the exposure, box and group rows, so a volatility cap can make
    it infeasible; the utility form of the target-volatility solver ignores `target_vol`; and
    the CARA mixture's fitted weekly components are annualised as one-year regimes.
  - `tools/docs_analytics/teaching.py` draws each exhibit with its own matplotlib settings, so
    a setting one exhibit changes no longer reaches the exhibits drawn after it.
- Documentation site, fourth stage, fourth batch of new methodology pages (no package change):
  signal diagnostics and alpha-rank portfolios, and tactical allocation by alpha over tracking
  error and yield targets. Each follows the canonical-script contract.
  - The profiling and diagnostics subsections of the alpha signals page move to the signal
    diagnostics page; the alpha page keeps pointers and its exhibit, which is unchanged.
  - New teaching exhibits: quintile portfolios and the rolling rank IC of a synthetic score; and
    active weights against the closed form, with the information ratio against the
    tracking-error budget with and without long-only bounds.
  - The router states that the soft tracking-error path of the yield-target solver keeps its
    turnover penalty when no turnover cap is set (since 7.8.0).
- Documentation site, fourth stage, the two remaining case studies (no package change):
  cryptocurrencies in diversified portfolios, and from capital market assumptions to strategic
  allocation (MATF-CMA). Each follows the canonical-script contract.
  - The cryptocurrency case study reports the paper's design and results by section and runs the
    four methods with the current API on the frozen 2023 panel, using only its ETF-derived
    columns; its exhibit is derived from that tracked panel.
  - The MATF-CMA case study is synthetic: it builds the workflow from CMAs to a strategic
    allocation with the package and reproduces none of the paper's results.
- The README, which is also the PyPI description, no longer restates the methodology that the
  documentation site now covers (795 to 516 lines). The key differentiators, package overview,
  installation and highlighted demos become short summaries that link their articles; the
  executed quickstart, the six previews, the citations and every heading and anchor are kept.
  The dependency floors now point to `pyproject.toml`, which removes a stale `qis` floor.
- Documentation site, consolidation (no package change): every page is adopted, and
  `tools/check_docs.py --all` passes.
  - The examples guide becomes "Examples and recipes", with a table mapping each task to its
    article, canonical script and standalone examples by lane.
  - The software design page draws the workflow and the package's module imports as Mermaid
    diagrams, and corrects the factor estimator's inputs and the note on state feedback.
  - The analytics gallery lists all 31 exhibits, and the landing table links every article.
  - The README names `factorlasso.cluster_lineage` for cluster lineage, where it advertised the
    deprecated `risk_labelling` aliases, and lists the ten example folders.
  - `linkcheck_ignore` covers the DOIs of publishers that answer HTTP 403 to automated clients.
- Docstrings and comments only, no code change (checked against the previous source with the
  docstrings removed): stale or wrong statements found while writing the methodology pages are
  corrected in 25 modules and two examples. Among them:
  - `PortfolioObjective`, `UniverseData` (all ten fields) and `FactorCovarEstimator`
    (`reg_lambda_freq_dict`) are documented;
  - the EWMA covariance docstrings say the normalised-return kernel is point in time since
    qis 5.31.0, and the alpha profilers say the same of their constructors since 7.8.1.dev1;
  - the solver descriptions: risk budgeting (CCD, or ADMM with a `quadprog` projection;
    `weights_0` is not a start), maximum Sharpe (SLSQP whenever the exposure is a range; not
    invariant to a risk-free rate; only the exposure, box and group rows are rescaled), the
    target-return and target-volatility solvers (the utility form ignores `target_vol`), the
    CARA mixture (expected utility; the fallback order) and the tactical solvers;
  - `compute_benchmark_beta_loadings_from_covar` needs benchmark weights that sum to one, and
    the unsmoothing copy uses the qis default AR(2) filter.
- The ROSAA example in `papers/robust_optimisation_jpm_2026` uses
  `LassoModelType.HIERARCHICAL_CLUSTER_GROUP_LASSO` (the old member no longer exists), passes the
  documented `factor_covar_span=36` (the default is 52) and writes its factsheet to the
  configured output directory instead of a hard-coded path; its README follows.
- A risk-budgeting test uses the anonymised sleeve names of the matching example.

## [7.8.0] - 2026-09-23

- Yield-target optimisation retains its configured turnover penalty when no hard
  turnover caps are supplied. Explicit hard-cap paths retain their existing behaviour.
  Rolling yield-target weights expose per-date solve/fallback status in DataFrame attrs.

- Added optional `fixed_weight_assets` to inverse risk-budget inference. Named
  positive-weight assets are held at their input target weights throughout the
  full-covariance fit and receive zero reported budget, independently of the
  automatic non-positive-contribution rule.
- A failed inverse fit now probes free overweight assets at their minimum
  positive budgets, even when the inverse search stops above that boundary.
  It pins one at its central weight only when the complete refit meets both
  existing weight tolerances; otherwise it raises with rejected trial diagnostics.

- Inverse risk-budget inference now defaults to the simple average of rolling
  portfolio weights (`ewma_span=None`); an explicit span retains EWMA fitting.
- Central-weight assets with non-positive average risk contributions are
  held at their original weights in each full-covariance solve and receive zero
  reported budget. Other budgets are fitted without redistributing target weights.
- The changed default and fixed-sleeve treatment alter inferred budgets by design.

- Removed the unreleased legacy residual-covariance object, estimator,
  migration methods, diagnostic fallback and obsolete getter span/scale arguments.
  Prepared residual correlation is the only empirical state; rebuild old
  development snapshots from source data. No compatibility shims are retained.
- Current MATF variance/correlation assembly, orthogonal defaults and alpha
  are unchanged. Equity verification reconstructs correlation from saved
  returns and betas, with no legacy checkpoint deserialization.

- Revised the opt-in empirical residual risk model to preserve current MATF
  residual variances and apply common-period EWMA correlations. The orthogonal
  default and native annual alpha are unchanged; no factor–residual cross term.
- Added `residual_corr_weight` in [0, 1], separate from the multiplier on all
  residual risk. Hold correlation between completed periods, updating marginal
  variances at every fit. No annual covariance scaling is needed at retrieval.
- Empirical preparation uses FactorLasso 0.19.0 correlation support;
  orthogonal callers retain compatibility with older supported dependencies.

- `FactorCovarEstimator` and `estimate_lasso_factor_covar_data` accept
  `residual_type="empirical"`, `residual_covar_freq` and `residual_covar_span`.
  Native frequency/span/unit metadata prepare a full annual residual covariance
  in FactorLasso on complete common log-return periods. Monthly/quarterly inputs
  default to QE; no span or scale is required at covariance retrieval.
- Empirical current fits truncate inputs at the estimation date. Rolling fits
  retain the last available residual covariance between completed common periods.
  Native annual alpha and the default orthogonal covariance remain unchanged.
- Empirical preparation requires the FactorLasso 0.19.0 API. Older supported
  FactorLasso releases retain the default path and raise an upgrade error for
  this opt-in.

## [7.7.0] - 2026-09-18

Behaviour change: `solve_for_risk_budgets_from_given_weights` now fits the budgets to an
exponentially weighted average of the rolling weight path (default `ewma_span=12`
rebalances, alpha = 2 / (span + 1)) instead of the simple mean over the whole path. On a
time-varying covariance the returned budgets differ from 7.6.x; pass `ewma_span=None` to
reproduce the previous fit.

### Added

- `average_rolling_weights(weights, ewma_span)`: the averaging of a rebalance-date weight
  path used by the inverse fit (the causal `qis.compute_ewm` recursion, `InitType.X0`),
  exported so callers report the same average they fitted.
- `INVERSE_EWMA_SPAN = 12`, the default span.
- Before the inverse fit starts, the marginal risk contributions of the target weights are
  checked on every covariance date. A targeted asset whose averaged contribution is not
  positive raises `ValueError` naming it: no non-negative budget can hold an asset that
  hedges the target portfolio. An asset negative on at least half the dates only warns.
  The `RuntimeError` of a failed fit now ends with the same per-asset table (target
  weight, averaged contribution, share of dates with a negative contribution).

### Changed

- `solve_for_risk_budgets_from_given_weights` gains `ewma_span`. The seed, the fixed-point
  iteration and the SLSQP check all average with it, so a target that is only reachable in
  the recent covariance regime (a hedging asset whose marginal risk contribution changed
  sign) can be fitted; the simple mean could not steer such a path to its target.

## [7.6.1] - 2026-09-14

### Changed

- Expanded and standardized methodology, package-comparison, software-design and
  API documentation; completed the landing-page Markdown migration.
- Clarified alpha, covariance-estimation and constraint docstrings without changing
  executable portfolio calculations.
- Published the six reviewed analytical previews with their integrity manifest
  and added a documentation analytics gallery.
- Added complete source-documentation, preview-integrity and offline analytics
  checks to documentation CI; aligned Read the Docs with the reviewed lockfile.

## [7.6.0] - 2026-09-14

### Removed

- Removed `covar_reporting.plot_clusters` and its legacy renderer. Covariance
  reports now call `qis.plot_clusters` directly; callers importing the former
  OP utility must use QIS instead. Cluster ordering and estimation are unchanged.

### Changed

- Require QIS 5.26 or later for the migrated cluster renderer.

## [7.5.0] - 2026-09-12

### Added

- `factor_clustering_freqs` restricts optional factor references to named response
  cadences. With `include_factors_in_clustering=True, factor_clustering_freqs=['ME']`,
  monthly clustering uses factor references while quarterly estimation retains its
  existing partition and regression path. The default None retains all-cadence behaviour.

## [7.4.0] - 2026-09-12

### Added

- `FactorCovarEstimator(include_factors_in_clustering=True)` discovers HCGL/FCGL clusters
  on the joint asset and selected factor return panel at each estimation frequency. Factors
  remain regressors and are excluded from response fitting, pooled sign derivation, penalty
  group sizes and asset outputs. The option defaults to False and supports causal cluster
  smoothing; explicitly supplied precomputed partitions retain precedence.
- Asset-only reporting dendrograms preserve merge heights from the augmented tree after
  reference leaves are removed. Short-history assets retain FactorLasso's warmup treatment.

## [7.3.0] - 2026-09-10

### Added

- Added explicit stack dependency and optional-import boundary checks, including
  isolated maintainer adapters, plus a fresh Python 3.10 lowest-direct dependency CI lane.

- Added tag-driven PyPI Trusted Publishing with release-identity and distribution
  validation; creating a GitHub Release remains optional.

### Changed

- Apply a `0.001**2` positive-variance floor in the risk-budgeting covariance wrapper,
  including rolling allocations and inverse calibration. This corresponds to 0.1% volatility
  on annualised covariance; off-diagonal covariances and other optimisers are unchanged.

- Aligned package summaries, software citations, README navigation, and documentation
  landing pages with the canonical package identity and Read the Docs documentation.

- Reorganized the README around installation, quickstart, capabilities, and workflows;
  the executable README examples remain covered by the existing checks.

### Fixed

- 2026-09-10: Replaced the constrained risk-budgeting absolute-bound lambda search
  with a homogeneous quadratic/log ADMM formulation. Instrument and group bounds
  now apply jointly to fully invested portfolio weights, including negatively
  correlated hedge cases where the old search had no root. No ranges, risk budgets,
  eligibility filters or fallback solver are changed. Unconstrained reproduction
  remains unchanged within its historical band; allocations with binding constraints
  deliberately change and are checked against an independent volatility/log conic
  formulation. Historical constrained pyrb tables are retained as migration
  comparators, not asserted as solutions to the corrected objective. Both CCD and
  ADMM raise on iteration exhaustion; pinned portfolios still check group feasibility.

- Made the missing-group-bound warning regression test compatible with pytest 7
  by capturing both warnings together and asserting their exact messages and count.
  The constraint implementation and expected constraint count are unchanged.

- Raised the SCS minimum to 3.2.4.post3 after the fresh Python 3.10 CI job reproduced a
  NumPy 2.0 ABI failure in 3.2.4.post1; retained the existing 3.3.0 exclusion.

- Raised the CVXPY runtime floor to 1.5.2 after reproducing import failures in the
  earlier allowed versions with the required NumPy 2.0 and supported SciPy versions.

## [7.2.0] - 2026-09-06

### Added

- Added a portable rolling factor-covariance example and Sphinx guide that fetch Yahoo proxies,
  persist the native QIS factor and FX containers to CSV, reload them without private-package
  access, estimate HCGL covariance, verify the decomposition independently, and adapt it to
  `qis.RiskModel`.
- Added an auditable 2026 update pipeline for the 2023 *Risk* cryptocurrency-allocation article,
  including immutable Bloomberg snapshot validation, implementation-parity checks, offline tests,
  and the manuscript source. Licensed observations and generated reports remain gitignored.

### Changed

- Reorganized the cryptocurrency-allocation replication code under its paper-owned
  `replication/` package and updated documentation and example-CI classification for the new
  factor-covariance workflow.

## [7.1.0] - 2026-09-06

### Changed

- Tightened the CCD and ADMM squared convergence thresholds from `1e-10` to `1e-12` so the
  constrained risk-budgeting inner solve presents a stable weight path to the outer budget root.

### Fixed

- Reconciled freeze-induced group-bound mismatches down to a `1e-8` solver cushion while retaining
  a separate one-basis-point reporting threshold. Sub-material corrections no longer make exact
  CVXPY constraints infeasible and remain outside compliance summaries unless an explicit policy
  or total-exposure limit is breached.
- Added a banded inverse-risk-budget round trip that verifies inferred budgets reproduce target
  weights under binding individual and group allocation limits.

## [7.0.0] - 2026-09-05

### Changed

- Made push and pull-request CI deterministic from `uv.lock`, including the installed-wheel job,
  while retaining the full live-dependency matrix as a clearly named daily compatibility run.
- Unified covariance-universe filtering in `filter_covar_and_vectors_for_nans()`. Non-positive
  and NaN variances are always removed; smaller positive variances are raised only when the caller
  explicitly supplies `variance_floor`.

### Removed

- Removed the duplicate public `filter_covar_and_vectors()` function. Callers should pass a
  labelled covariance DataFrame to `filter_covar_and_vectors_for_nans()`.

### Fixed

- Made ADMM risk budgeting raise an explicit failure with residual diagnostics when it exhausts
  its iteration limit instead of returning an unfinished iterate.

## [6.22.0] - 2026-08-31

### Added

- Added package-owned pure constraint analytics and backend capability contracts, with canonical
  residual objects available from both `optimization.constraints` and the established package
  roots.

### Changed

- Replaced the root constraint facade plus five `_constraint_*` implementation files with the
  cohesive `optimization/constraints/` package. Established imports, dataclass layouts, method
  signatures, logger names, and benchmark-beta aliases remain compatible.
- Hard total and group tracking-error limits are now additive, matching total and group turnover
  controls. Under utility enforcement, sector and style deviation limits remain hard mandate rows;
  only tracking-error and turnover controls are softened.
- The fail-first numerical references quantify those policy changes. With identity covariance and
  loose per-name group limits, the former group-only compiler allowed total tracking error
  `0.707107` against a `0.10` cap; both quadratic and factorized paths now close at or below `0.10`.
  In the utility-mandate regression, previously omitted rows allowed sector/style deviations
  `0.666667` and `1.0` against `0.05`; both are now at or below `0.05`.

### Removed

- Removed the private, test-only `_reindex_optional_series` helper and the unused private
  `_STATUS_HARD_FAIL` status set.

### Fixed

- Aligned benchmark-beta loadings to every filtered/reordered solver universe in the production
  `update_with_valid_tickers()` path.
- Kept distinct near-equal exposure limits as a band during post-solve validation, matching the
  compiler's literal equality rule, and made SciPy acceptance audit the group rows it compiled.
  The exposure regression now accepts a candidate summing to `1.0` inside the literal
  `[1.0, 1.000005]` band at `1e-8` tolerance; the SciPy regression now rejects and falls back from
  a `0.9` group exposure against a `0.5` cap instead of accepting it.
- Validated hard and utility group tracking-error/turnover Series independently when both are
  supplied, so an incomplete utility configuration is no longer hidden by a complete hard one.
- Excluded SCS 3.3.0 after its wheels terminated CVXPY constraint solves on Linux and crashed them
  on Windows. SCS 3.2.11 remains the latest compatible release until upstream ships a corrected
  solver build.

### Repository

- Moved constraint-owned pytest modules and the manual constraint runner beside their package
  owners, removed duplicate benchmark-beta parity coverage, and retained cross-solver diagnostics
  under `optimization/tests/`.
- Verified the numerical slice against 66 offline paper tests (14 CMA snapshot, 17 MATF manuscript
  parity, and 35 FAJ replication tests). The robust-optimisation paper workflow has no offline
  pytest suite and requires live `yfinance` data, so it remains a documented manual precondition.

## [6.21.6] - 2026-08-30

### Added

- Added an offline comparison of the two hierarchical risk parity linkage conventions: the
  Lopez de Prado square-input/profile-distance construction and the direct correlation-distance
  construction used by FactorLasso and PyPortfolioOpt. The example holds the OptimalPortfolios
  allocation routine fixed so that only the clustering geometry changes.

### Changed

- Factor covariance fitting now resolves optional per-frequency FactorLasso
  ``cluster_correlation_span_freq_dict`` values independently from beta-estimation spans and
  passes the resolved clustering span through both direct and rolling cluster fits. Models that
  omit the new map retain the historical effective-beta-span fallback.
- Raised the minimum FactorLasso version from 0.16.0 to 0.17.0 for independent clustering spans,
  and the minimum QIS version from 5.11.1 to 5.20.0.

### Repository

- Added regression coverage for independent clustering-span selection and propagation through
  current and rolling covariance estimation, and updated the derived example-lane documentation
  for 25 unattended examples: 7 offline and 18 network-bound.

## [6.21.5] - 2026-08-24

### Added

- Added public benchmark-beta utilities for factor-model and joint-covariance loadings, rolling
  loading panels, and ex-ante beta on a portfolio-weight date grid. The covariance identity stays
  parity-tested against the canonical `qis.RiskModel` implementation, and invalid non-finite
  variances or loadings fail before they can understate reported beta.

### Changed

- Split the 1,915-line `optimization/constraints.py` implementation into focused private modules
  for alignment, backend translation, benchmark constraints, CVXPY expressions and group
  constraints. The 578-line facade preserves established imports, signatures, dataclass layouts,
  logger names and numerical behaviour.
- Moved the pure benchmark-beta loading helpers from the private constraint implementation to
  `utils/benchmark_beta.py`; the original `optimization.constraints` imports remain identity
  aliases for compatibility.

### Removed

- Retired the contributor-only `dev` extra. Test dependencies now live in the PEP 735 `test`
  dependency group and are installed with `uv sync --group test`.

### Repository

- Added API-compatibility and backend-translation contracts for the constraint split, aligned the
  CI and contributor guidance with the shared stack contract, and made the public paper
  replication checks portable with repaired snapshot hashes.

## [6.21.4] - 2026-08-22

### Documentation

- Consolidated the alpha, optimization, examples, and overlay guides under the canonical root
  `docs/` tree and added all four to the Read the Docs navigation. Updated repository links and
  removed the source-adjacent copies from built distributions.

### Repository

- Removed the empty `__init__.py` package markers from checkout-only `run_local/` directories.
  The development runners remain importable as namespace packages and remain excluded from built
  distributions.

## [6.21.3] - 2026-08-22

### Added

- `tests/paper_claims_test.py` pins the JOSS manuscript's quantified drift-policy claim on the
  shipped fixture: under a hard 3% per-rebalance turnover budget, `use_drifted_weights_0=False`
  reports compliance while executed trades breach the budget at 71% of rebalances (peak 2.4x);
  the default policy never exceeds it. Executed turnover is verified by two independent routes
  (the `qis` simulator and an inline drifted-L1 recomputation).

### Repository

- 2026-08-21: separated automated pytest modules from source-adjacent development runners.
  Package tests use `_test.py` and contain no executable runners; component development tools use
  the nearest `run_local/<subject>_run.py` with a `Locals` enum and `run_local(local=...)` entry
  point. Package discovery excludes runners from built distributions, while `examples/` remains
  reserved for larger analytical workflows. Layout and wheel checks enforce the boundary.
- JOSS paper: cvxportfolio added to the state of the field with the design-center boundary;
  statement of need quantified from the shipped fixture (numbers pinned by
  `paper_claims_test.py`); research impact statement carries the 2026 external-contribution
  counts; bibliography gains Boyd et al. (2017) and the cvxportfolio software entry;
  `sepp2026matf` carries `type = {Working paper}` so the rendered entry is marked; title
  lowercased to `optimalportfolios:`; spelling unified to American.
- `docs/package_comparison.rst`: cvxportfolio added to the version snapshot, a dedicated
  design-center section, and the methodology note.
- README: CI badge fixed to point at `ci.yml` (was `test.yml`, which does not exist); the
  software citation block uses the JOSS paper title and the key `sepp2026optimalportfolios`.
- `CITATION.cff`: title aligned with the JOSS paper title.

## [6.21.2] - 2026-08-21

### Added

- `score_within_clusters` accepts the optional `stability_pooling_type` and
  `stability_weights` arguments for FactorLasso 0.16 cluster-stability pooling. The default
  `None` path retains the existing implementation exactly and does not import the opt-in API.

### Changed

- Raised the FactorLasso dependency floor from 0.14.0 to 0.16.0, the first published version
  providing the stability-pooling API used by the new opt-in scoring path.

### Fixed

- Enforced group turnover limits and the whole-portfolio turnover limit as independent hard
  controls when both are configured; previously the presence of group limits silently disabled
  the aggregate limit.
- Preserved both turnover controls on the soft tracking-error fallback in
  `cvx_maximise_alpha_with_target_return` instead of dropping the group constraint.

### Repository

- Stopped tracking `papers/matf_cma_jpm_2026/` and added one root-anchored ignore rule while
  preserving the local manuscript workspace.

## [6.21.1] - 2026-08-18

### Changed

- Consolidated covariance-implied Euler risk attribution in QIS. OptimalPortfolios now consumes
  `qis.compute_portfolio_risk_contributions`, the normalized asset-ratio API, and the grouped-ratio
  API. The duplicate `op.compute_risk_contributions` and
  `op.compute_group_risk_contributions` functions were removed, and cluster-lineage replication
  uses the grouped QIS function directly.
- Removed the `optimization.general.risk_budgeting` and
  `optimization.general.risk_budgeting_solver` compatibility modules. Risk budgeting is available
  from the package root and its canonical `optimization.risk_allocation` namespace.
- Raised the minimum QIS version from 5.7.0 to 5.11.1, which provides the canonical asset and
  grouped covariance-implied risk-contribution APIs consumed by this release.

## [6.21.0] - 2026-08-17

This release adds cluster-aware risk allocation, point-in-time risk budgets, canonical
hierarchical risk parity, and safer inverse risk-budget calibration while preserving the former
direct risk-budgeting import paths.

**Coverage floor raised to 100% (2026-08-14):** `fail_under` rises from `99` to `100`; measured
coverage was 100.00% on the then-current 1336-test suite, up from 99.09% on 1277. It is no longer a
ratchet — at 100% an uncovered line is always something the change under review introduced, the same
argument the 100% `interrogate` bar rests on. Eight lines carry `# pragma: no cover`, each with a
comment at the site: two defensive raises in `optimization/risk_allocation/risk_budgeting_solver.py`
that only a pinned solver pathology would reach; three branches that are dead as written; and three
that are reachable only from an environment the measuring cell is not — `__init__.py`'s
`PackageNotFoundError` fallback wants an uninstalled source tree, and the two in `conftest.py` want
an installed wheel with no checkout around it. `AGENTS.md` carries the site-by-site account.

Getting there needed `[tool.coverage.report] precision = 2`, because the intermediate floors were
fractional and unreachable without it: coverage.py rounds the measured total to `precision` places
*before* comparing it against `fail_under`, so at the default precision of 0 a real 99.18% rounded
to 99 and failed a floor of 99.1 that it actually cleared. A second rounding trap sits on the other
side — pytest-cov compares the *unrounded* total — so a floor of 99.8 rejected a run displaying
99.80% whose true figure was 99.7962%. Neither trap applies at a floor of 100, and coverage.py does
not round a total up to 100% while lines are missing (checked at both precisions), so `precision`
is now kept only to report the true figure when the gate fails.

### Added

- Added the ``optimization.risk_allocation`` namespace. It provides point-in-time group risk
  budgets, date-varying budgets in ``rolling_risk_budgeting``, canonical HRP allocation from an
  externally supplied linkage, and group-level Euler risk contributions.
- Tests for the LASSO sign-constraint layer reported as `derived_signs`, which had none. The path
  collects `LassoModel.derived_signs_` per frequency, concatenates and reindexes onto the target
  asset universe, and its central invariant lived only in a comment: the reindex must not fill NaN,
  because NaN means "no sign requirement on this cell" while `0.0` means "beta forced to zero".
  Adding `.fillna(0.0)` there imposes a hard constraint on an asset the model never saw, and every
  downstream covariance still assembles cleanly — nothing reported it. Six tests now pin the frame's
  alignment to `y_betas`, that the reported signs match the betas actually fitted, the NaN-versus-zero
  distinction for an unfitted asset, the explicit `factors_beta_loading_signs` entry point, and the
  `_CFCD_SUPPORTS_DERIVED_SIGNS` compatibility shim.
- Tests taking line coverage to 100.00%, from 50 uncovered lines to 0. `FactorCovarEstimator`'s two
  shared-interface entry points, `fit_current_covar` and `fit_rolling_covars`, had no coverage at
  all — the existing suites call the factor-specific variants — so every caller that treats a factor
  model as a plain `CovarEstimator` was untested; `residual_var_weight` is now pinned to scale only
  the idiosyncratic diagonal, and verified a second way — the fitted decomposition is extracted and
  the assembled matrix checked entry by entry against `β Σ_x β' + w·D`, summed over factor pairs
  explicitly rather than through `@`, at a weight that is neither 0 nor 1. Comparing two assembled
  matrices with each other cannot see an error made the same way in both: a 2% error in the factor
  block, and a `w²` mis-scaling of the residual diagonal, both pass the off-diagonal comparison and
  both fail the reference. Added with them: the config guards that refuse a cadence with no
  configured span, partially supplied precomputed clusters, an external cluster map missing an asset,
  a rolling window starting before the model's warmup, and an unparseable recluster frequency; the
  EWMA estimator's vol-normalised variant on both entry points, its open-ended `time_period`, and its
  empty-schedule guard; the utility fallbacks for a filtered companion vector, a defaulted risk
  budget, a zero-variance portfolio and an unsliceable `prev_date`; the diversification solve without
  its total-to-good ratio; the long-short target-return solve; the factorisation's reconstruction
  guard; a period whose factor vector is incompletely observed; and the reset of the drift anchor
  after an infeasible first rebalance. Two of the five `pragma` exclusions were found to be dead code
  rather than merely hard to reach: `risk_budgeting.py` seeds `x0` behind `is_use_avg_rc`, which is
  assigned the literal `True` and never reassigned, and `factor_covar_estimator.py` guards against an
  estimation date missing from a schedule that `include_end_date=True` already guarantees. Both are
  left in place with the reason recorded at the site, since removing either is a numerical decision
  rather than a cleanup.
- Made the shipped `conftest.py`'s backend selection testable, by extracting it from a module-level
  `if` into `configure_matplotlib_backend`. As inline code it only ran when `MPLBACKEND` happened to
  be unset, so its coverage depended on where the suite ran — covered locally, uncovered on a runner
  where `ci.yml` sets the variable itself, which failed the 100% gate on CI while passing everywhere
  else. It also meant CI never executed the mechanism the file exists to provide for
  `pytest --pyargs optimalportfolios` users. Both outcomes are now asserted against a synthetic
  mapping, including an empty `MPLBACKEND=` counting as unset rather than as a backend named `''`.

### Changed

- Moved the canonical risk-budgeting implementation from `optimization.general` to
  `optimization.risk_allocation`; thin compatibility modules preserve the former direct imports.
- Extended `rolling_risk_budgeting` and its generic dispatcher route to accept a date-by-asset
  risk-budget panel in addition to one static asset-indexed Series.

### Fixed

- Replaced inverse risk-budget calibration's failed-SLSQP zero-vector fallback with bounded
  fixed-point calibration followed by a verified SLSQP refinement. Invalid targets and candidates
  that do not reproduce the requested average weights now fail explicitly instead of returning a
  plausible-looking unusable budget.

## [6.20.0] - 2026-08-15

This release separates classic fixed-window momentum from the existing risk-adjusted EWMA
momentum signal without changing any existing signal defaults or numerical paths.

### Added

- Added `compute_classic_momentum_alpha` and `compute_classic_momentum_cluster_alpha` for an
  exact fixed-window return sum with an explicit hard skip, including fixed-group, rolling-cluster,
  and mixed-cadence scoring.
- Added `compute_classic_momentum_from_returns` for callers that already hold a cadence-aligned
  return panel and must preserve its missing-history mask exactly.
- Added classic momentum to the alpha dispatcher and profiling layer as `ClassicMomentum` and
  `profile_classic_momentum`, with public exports and offline regression coverage.

## [6.19.0] - 2026-08-15

This release improves documentation, discovery, and first-use onboarding. It does not change the
public API, optimisation logic, covariance estimation, or rolling-backtest mechanics.

### Added

- Added seven practitioner guides covering rolling backtests, minimum tracking error, risk
  budgeting, turnover and transaction costs, mixed-frequency data, incomplete histories, and
  covariance estimators, with expanded generated API navigation.
- Added a dated, source-backed package comparison and workflow choice guide covering
  `optimalportfolios`, PyPortfolioOpt, Riskfolio-Lib, and skfolio.
- Added one authoritative, wheel-data-backed production quickstart that runs a constrained rolling
  backtest entirely offline; README and Sphinx now point to the same executable script.
- Added a thin Colab entry point that installs the latest PyPI release and mirrors the production
  quickstart, plus a cross-platform CI check for source drift, saved outputs, and required links.

### Changed

- Aligned the PyPI summary, README, and documentation identity around production multi-asset
  portfolio construction and rolling backtesting, replacing the generic implementation summary.

## [6.18.0] - 2026-08-14

**Coverage floor raised (2026-08-13):** `fail_under` rises from `95` to `99`; measured coverage
over the scope narrowed in 6.17.0 is 99.09%, on a suite grown from 1145 to 1277 tests. The
floor rises whenever measured coverage rises, and lowering it requires a dated note here.

### Added

- A `wheel` job in `ci.yml`, the only check that runs against the built artifact rather than the
  editable installation. A subpackage or data file missing from the packaging declarations can
  still escape tests that execute against the `src/` tree. The job builds the wheel, asserts it carries
  its test modules and the offline fixture, installs it with no extras plus pytest, and runs
  `pytest --pyargs optimalportfolios` from outside the checkout — the post-install check AGENTS.md
  documents for users, which nothing had been running. It is what makes shipping the tests inside
  the wheel load-bearing.
- Tests for the three signal-backtest factsheet builders in `alphas/backtest_alphas.py`,
  including a sweep assertion on the recorded target weights rather than on the leg labels,
  which are derived from the sweep values and would look correct even if the span never
  reached `compute_signal_scores`.
- Validation coverage across all three `minimum_tracking_error` entry points, and both
  `max_sharpe` solver paths with an assertion on which solver actually ran — the
  Charnes-Cooper transform and the SciPy SLSQP fallback return the same outcome type, so a
  mis-routed problem is otherwise indistinguishable from a solved one.
- Tests for `residual_reversal`'s four dispatch branches, pinning the raw signal as the exact
  negation of `compute_residual_momentum_alpha`. A dropped negation leaves a signal that still
  scores and still backtests, while buying momentum winners under a module named reversal.
- Tests for the target-yield solver's soft-tracking-error branch, the risk-budgeting solver's
  input validation and box-infeasibility guards, and the mixed-cadence-with-groups path shared
  by `carry`, `low_beta`, `momentum` and `residual_momentum` — the one path that partitions the
  universe twice and merges the cells back, where a dropped or duplicated ticker still yields a
  full-looking score panel.

### Changed

- Adopted the standard `src/` layout proposed in issue #60, moving the import package to
  `src/optimalportfolios/` while preserving the `optimalportfolios` import name and public API.
  Packaging, tests, linting, coverage, documentation and CI now resolve the new source root; the
  clean-wheel job continues to verify the actual distribution independently of the editable install.
- Declared `permissions: {contents: read}` in all four workflows. They previously carried no
  `permissions:` block at all, so every job inherited the repository's default `GITHUB_TOKEN`
  scope — up to write access on contents, issues and packages — across sixteen jobs that only check
  out a tree and run a tool. No step in any workflow uses the token: there is no `gh` call, no
  artifact upload, no PR comment and no push, and the network lane's report is a `$GITHUB_STEP_SUMMARY`
  file write, which needs no permission. Declared at workflow level so a new job inherits the
  restriction rather than the default.
- Moved the repository-only worked examples from `optimalportfolios/examples/` to root-level
  `examples/`, making them visible beside the package while keeping them out of wheels and sdists.
  Example and local-diagnostic imports, documentation links, the workflow runner, and packaging,
  lint, and coverage exclusions now follow the new location.
- Replaced `constraints.txt` with a committed `uv.lock`. The release step that regenerated the
  constraints file is now `uv lock`. The ubuntu/3.12 coverage cell syncs `--locked`, which also
  fails when the lock has drifted from `pyproject.toml`; the remaining matrix cells sync
  `--upgrade` and keep floating.
- Moved `ruff` and `interrogate` out of the `dev` extra into a `lint` dependency-group. They were
  previously declared twice, as open floors in `pyproject.toml` (`ruff>=0.4`) and as the real pins
  in the workflow (`ruff~=0.16.0`), so a contributor's ruff and CI's ruff could disagree about the
  same file. CI now takes its versions from the group. The group is not an extra and is not synced
  by default, so it reaches neither a user install nor the test matrix.
- Split CI into four workflows by what each check depends on: `static.yml` (ruff, interrogate) on
  every pull request and repository branch push, `audit.yml` on a daily schedule and dependency
  changes, `examples.yml` for unattended examples, and `ci.yml` for the test matrix. Moved the
  installer onto uv, dropping `actions/setup-python`.
- Removed the inline public-import-surface step from `ci.yml`. It imported five public names and
  asserted that one of the nine factorlasso re-exports was its source object;
  `src/optimalportfolios/tests/public_api_test.py` checks every public name and all nine re-exports on
  every matrix cell, so the inline check was strictly weaker in a job the suite already covers.

- Added `examples.yml`, which executes the example scripts — the one part of the tree nothing else
  runs, since `examples/` is excluded from wheels, dropped by `[tool.coverage.run] omit` and never
  collected by pytest. Two lanes, classified by `.github/scripts/run_examples.py` walking each
  example's import closure rather than from a hand-kept list: 5 offline examples gate pull
  requests on all three runners against a *core* install, and 18 that download from Yahoo Finance
  run daily, advisory-only. Three local-data or Bloomberg diagnostics were renamed `*_local.py`
  and are excluded from both lanes, leaving 23 unattended examples.
- Removed the `core-install` job and the `multiasset_saa.py` smoke test from `ci.yml`.
  `core-install` existed to show the suite passes with no optional extras, which mattered while
  `[dev]` pulled in `optimalportfolios[data]`; now that `[dev]` is pytest and pytest-cov over the
  core tree, all twelve cells of `test` establish that directly. The Python 3.12 cell on each
  operating system also asserts that all seven banned optional modules are absent, retaining the
  platform-specific dependency guarantee without running the complete suite twice. `audit.yml`
  complements that installed-environment check with scheduled fresh core and `[dev]` resolutions,
  which can detect dependency drift without a repository event. The example smoke test moved to
  `examples.yml`, which runs it and four others on three runners rather than on one cell.

### Removed

- Removed the `jupyter` extra (`jupyter`, `notebook`, `jupyterlab`) and dropped it from `[all]`,
  which is now `[data,reports]`. Nothing in this package imports any of the three and the
  repository contains no notebook, so the extra declared notebook tooling rather than a runtime
  integration. It also pulled the unused notebook stack into the daily `--all-extras` audit.
  Users who want a notebook should install one alongside the package. The remaining runtime
  integration extras, `data` and `reports`, correspond to features that import their dependencies;
  `dev` and `docs` remain contributor toolchains.

### Fixed

- Kept a missing manager return local to that manager in the rolling regression-alpha signal,
  instead of deleting the same date from every manager in its reporting-cadence bucket. The old
  row-wide guard shortened all histories to the latest common starting date and could silently
  suppress otherwise valid optimiser alpha observations.
- Rewrote the extras section of `docs/installation.rst`, which documented two extras that do not
- Rewrote the extras section of `docs/installation.rst`, which documented two extras that do not
  exist. It described a `clustering` extra and told users to install it "when using the `mcf`
  cluster matcher" — but that matcher's NetworkX backend was replaced by a SciPy bipartite
  assignment in 6.13.0 and the analytics moved to `factorlasso`, so `mcf` has run on a core
  install ever since; the advice sent users after a package that no longer exists to enable
  something already working. It also claimed `[dev]` bundles `data` and `clustering` plus the lint
  and docstring tools, none of which has been true since `[dev]` was narrowed to pytest and
  pytest-cov and the lint tools moved to the `lint` dependency-group. The page now lists the five
  real extras and states why `jupyter` and `clustering` are absent.

- Added an opt-in strict mode to the shared rolling-solver NaN filter, and enabled it for objective
  vectors in the quadratic, maximum-Sharpe and alpha optimisers. Non-finite expected returns or
  alphas now exclude their asset before reaching CVXPY, while constraint validators and callers
  with an explicit zero-fill contract retain their prior behaviour. This repairs the live
  optimiser and target-return examples while preserving their full histories.
- Fixed `LassoModelType.GROUP_LASSO_CLUSTERS`, which no longer exists — it is
  `HIERARCHICAL_CLUSTER_GROUP_LASSO`. The stale name appeared in two examples, a docstring in
  shipped code (`covar_estimation/factor_covar_estimator.py`), `covar_estimation/README.md`,
  `docs/alphas_module_readme.md` and a `_local.py` dispatcher. Nothing caught it: no test executes
  `examples/`, and to a linter an enum member that was renamed upstream is a valid attribute
  access. `papers/` is left as-is per AGENTS.md.
- Rewrote `examples/alphas/profile_alpha_signals.py` for the current `alpha_scores` mapping API;
  it now computes carry, low-beta and momentum through their canonical signal functions before
  passing the three named panels to the joint profiler.
- Renamed the tracking-error decomposition, S&P 500 span sweep and S&P 500 universe builder to
  `*_local.py`, because each requires persisted local CSV data or a Bloomberg terminal and cannot
  run unattended. The S&P 500 resource path now uses `pathlib` instead of doubled separators.
- Pinned the three gating tools exactly instead of to a series: `ruff==0.16.2`,
  `interrogate==1.7.0` and `pip-audit==2.10.1`, the last moved out of a `uvx --from` range in
  `audit.yml` into a new `audit` dependency-group. `~=0.16.0` admits any patch release, and a ruff
  patch may add or fix a rule, so unchanged source could change verdict with nothing in this
  repository having moved — the reproducibility the comments claimed was not what the specifiers
  delivered. `pip-audit` additionally ran through `uvx`, which resolves fresh and bypasses
  `uv.lock` entirely; it now runs `uv run --locked --only-group audit`.
- Removed the job-level fork guard from `static.yml` and made `pull_request` unconditional. The
  guard skipped the job for same-repository PRs, and GitHub reports a conditionally skipped job as
  **successful** — so the required PR check could go green without ruff or interrogate having run.
  A same-repo PR branch is now checked on both push and pull_request; the duplicate is a
  seconds-long job with no install, which is the correct thing to pay for a sound gate.
- Retried `uv sync` in the CI matrix, which has failed a cell outright on transient DNS resolution
  errors against `files.pythonhosted.org`. uv's own per-request retries do not cover a resolver
  that gives up mid-flight, so the retry wraps the command: three attempts with 15s and 45s
  backoff.
- Preserved the three-OS optional-dependency guarantee after removing the duplicate core suite:
  the Python 3.12 test cells now check all seven `banned-module-level-imports` names in the actual
  Linux, Windows and macOS environments, while the daily audit independently resolves fresh trees.
- Reduced the `dev` extra to `pytest` and `pytest-cov`. It also carried `networkx` and
  `optimalportfolios[data]`; neither enabled a single test, with collection at 1277 either way.
  The `data` extra was there for the examples rather than the suite — no test imports yfinance,
  and the eleven files that do live under root-level `examples/`, which is excluded from
  wheels and never collected — so every cell of the test matrix was installing yfinance for
  nothing, and could not have established that an optional package was absent. `networkx` was
  orphaned in 6.16.0 when the risk-lineage analytics moved to FactorLasso and has no reference
  left in the repository. Run the examples with `[dev,data]` or `[all]`.
- Added a second `pip-audit` pass over `uv export --locked --all-extras`, and narrowed the stated
  contract of the first. `uv pip compile --all-extras --python-version 3.12` audits one
  resolution — the newest tree resolvable on Linux/CPython 3.12 — not every version the
  open-ended floors permit. The lock was a path trigger whose content no step read; it is now
  audited directly, which is the tree a pin can strand on a vulnerable version.
- Widened `pip-audit` from the core tree to every extra. A bare `pip-audit .` audits only the core
  dependencies and silently omits the optional ones, leaving user-facing integrations and
  contributor toolchains ungated. The audit continues to cover every remaining extra after the
  unused `jupyter` convenience extra was removed.
- Widened the optional-module absence check from three of the seven names ruff bans at module
  level to all of them, and derived the list from `banned-module-level-imports` rather than
  restating it. It runs against the three installed 3.12 environments in `ci.yml` and fresh daily
  core and `[dev]` resolutions in `audit.yml`.

- Made soft tracking error ignore a populated hard tracking-error budget during both the solve
  and post-solve validation, instead of rejecting an optimal soft solution and silently falling
  back to benchmark weights. Reported by @tschm in issue #49.

## [6.17.0] - 2026-08-12

**Coverage scope change (2026-08-12):** `[tool.coverage.run] omit` now drops `reports/`
alongside `tests/`, `examples/` and `papers/`. The reporting layer renders factsheets through
`qis` and `pybloqs` and is reviewed by eye rather than by assertion; measured at 3.9% it
contributed 223 of the 597 missed lines and did nothing but dilute the ratchet. Anything with
a numerical contract belongs outside `reports/`, where it is still measured. The floor rises
from `fail_under = 88` to `95`: measured coverage over the narrowed scope is 96.18%, up from
92.99% at the moment of the scope change, on a suite grown from 1077 to 1145 tests.

### Added

- Added the governed 2026-Q2 custom eleven-factor MATF-CMA snapshot and its
  release-pinned replication inputs.
- Exposed `optimalportfolios.__version__` from installed distribution metadata and added
  per-object Sphinx API pages with full signatures and rendered argument documentation.
- Tests for five previously unexercised modules: the rank-based alpha profiler
  (`alphas/profile/core.py`, `alphas/profile/signal_profilers.py`), the alpha container
  (`alphas/alpha_data.py`), the HCGL covariance report (`covar_estimation/covar_reporting.py`),
  the CVXPY covariance stabiliser (`optimization/covar_factorization.py`), and the
  settings-path accessors (`local_path.py`).

### Fixed

- Made the shipped `pytest --pyargs optimalportfolios` harness select `Agg` even when package
  discovery imports Matplotlib before pytest loads `conftest.py`, and made its path assertions
  honour the documented installed-package fallback.
- Made resource and output paths platform-neutral with `pathlib`; a missing or placeholder
  `settings.yaml` now selects a writable checkout-aware default instead of a literal Windows
  separator, and the offline multi-asset example now imports its shipped fixture. The defect
  was reported by @tschm in issue #43.
- Reconstructed factorlasso's flat, persisted cluster/linkage/cutoff fields by cadence before
  plotting, so `plot_current_covar_data` and `run_rolling_covar_report(is_plot=True)` render
  multi-asset universes again. The defect was discovered by @tschm in PR #44.

### Changed

- Repinned the MATF-CMA replication harness and rebuilt its committed exhibits and manuscript
  numbers; package optimisation and backtest behaviour are unchanged.
- Clarified the public reproduction boundary and recorded known environment versions for every
  paper folder in `papers/README.md`; the package classifier now matches the documented
  Production/Stable maturity.

## [6.16.0] - 2026-08-12

**Risk-label tie disclosure:** the new deterministic matcher preserves the maximum matched
weight and aggregate lineage churn on both roadmap panels. On mac_apac, one exact legacy tie
changes identity assignment: 2014-06-30 `ME:12` links to 2014-07-31 `ME:3` instead of `ME:4`;
both candidate edges have integer-scaled weight 20,000. S&P 500 relabel and lineage frames are
byte-identical to the former backend.

**Packaging behaviour change (issue #39, reported by @tschm):** wheels no longer ship the
examples tree; the complete test suite now ships with its offline fixture and supports
`pytest --pyargs optimalportfolios` as a post-install check. The ubuntu/Python 3.12 coverage
gate installs from the release-refreshed `constraints.txt`; the remaining matrix and audit
resolutions continue to float. Removing the examples package marker also removes the accidental
`optimalportfolios.examples` root-module binding that full-suite collection formerly created;
the clean-import public API is unchanged. The shipped pytest configuration defaults Matplotlib
to the non-interactive `Agg` backend while respecting an explicitly selected backend.

### Changed

- Replaced the default `mcf` risk-lineage matcher's NetworkX min-cost-flow backend with a
  deterministic sparse SciPy maximum-weight bipartite assignment using ordered tie
  perturbations and free unmatched vertices. Plain `optimalportfolios` installs now run the
  default matcher.
- Moved canonical cluster-lineage analytics to `factorlasso.cluster_lineage` and raised the
  factorlasso floor to 0.14.0. The former
  `optimalportfolios.covar_estimation.risk_labelling` path remains as a thin compatibility shim,
  re-exports identical objects, and emits one `DeprecationWarning` naming the new package path.
- Added an independent brute-force oracle over 120 seeded sparse panels, a NetworkX development
  cross-check, and cached 60-date S&P 500 / 284-date mac_apac golden and runtime validation.

### Removed

- Removed the `clustering` optional extra. NetworkX is retained only by the `dev` extra as an
  independent test oracle and is no longer imported by production code.

## [6.15.0] - 2026-08-11

non-USD CMA runs using USD-anchored precomputed clusters change numerical results — they previously ran a row-grouped GROUP_LASSO objective and now run the spec's FCGL cluster-factor objective, making USD and non-USD CMA runs consistent for the first time.

### Added

- Added declarative causal cluster smoothing configuration to the rosaa covariance spec and
  two-pass rolling execution for HOLD, partition-bonus, and similarity-EWMA variants.

### Changed

- Precomputed cluster partitions now retain the configured FCGL or HCGL penalty semantics through
  factorlasso's external-cluster fit path instead of changing the estimator to GROUP_LASSO.
- Raised the factorlasso dependency floor to 0.13.0 for external cluster partitions and causal
  rolling smoothing.
- CI test jobs now run on ubuntu-latest, windows-latest and macos-latest across Python
  3.10–3.13, adopted from PR #40 by @tschm; the coverage gate remains ubuntu + Python 3.12.

## [6.14.0] - 2026-08-11

**Risk-label behaviour change:** the default full-panel lineage matcher now enforces the lower
overlap gate and uses the calibrated `(0.15, 0.60)` overlap band, `0.015` factor-spread-vol cut,
six-date bridge window and `0.5` bridge decay. On the 284-month mac_apac sweep, derived lineages
fell from 184 to 131 and distinct tracks per asset from 18.5 to 14.5; total track-id churn was
effectively flat at 1.709 versus 1.713 moves per asset-year, while matcher-attributable churn
fell from 0.508 to 0.476. These labels remain offline, full-panel reporting diagnostics and are
not point-in-time backtest signals.

### Changed

- Corrected five risk-lineage edge cases: zero-overlap clusters no longer link on beta proximity
  alone; Hungarian bridging selects the highest-affinity dormant track; zero-beta clusters use
  the `Idio` sentinel; NaN equity beta labels fall back safely; and single-factor models no
  longer assume a secondary factor. `bridge_decay` is now retained in report provenance.
- Refreshed the README architecture, analytics inventory, installation extras, constraint
  semantics, solver workflow and release-history descriptions to match the current package.

### Removed

- Removed `Constraints.min_target_portfolio_vol_an`. Its quadratic volatility lower bound was
  non-convex and every supported CVXPY solver rejected it with `DCPError`; no successful solve
  could use the field. The supported `max_target_portfolio_vol_an` constraint is unchanged.

## [6.13.0] - 2026-08-11

**Example behaviour fix:** `examples/solvers/risk_budgeting.py` now passes its constructed
10%–30% asset-class constraints into the demonstrated solve, in PR #36 by @tschm. On the
committed 19-asset fixture, Cash falls from 44.7552286661% to the 30% cap; all 19 weights
change, with 0.295104561020 L1 weight difference (14.7552280510% one-way turnover).

### Changed
- Added the Read the Docs site and excluded local-only trees from root docstring scans.
- CI now gates the `F` (pyflakes) family alongside the three stack invariants, all green on the
  package. The ~380 `E501` line-length findings remain ungated and untouched. Ruff configuration
  stays in `[tool.ruff]` in `pyproject.toml`, which remains the stack's single configuration home.
- `F401` and `F403` are ignored for `"__init__.py"` in `[tool.ruff.lint.per-file-ignores]`, since
  an import there is a re-export. No `__all__` is introduced: adding a name to a subpackage's
  public API stays a single edit, with no second list to maintain beside the import. The public
  surface is unchanged — the 125 names `optimalportfolios` exposes, and every name reachable
  through `from optimalportfolios.<sub> import *`.
- Modernized packaging licence metadata to the PEP 639 SPDX form (`license = "MIT"` and
  `license-files = ["LICENSE.txt"]`), with no change to the legal licence or package behavior;
  originally proposed in PR #9 by @tschm.
- `examples/data/test_data.py` is renamed to `examples/data/etf_prices_local.py`. It matched
  pytest's `test_*.py` pattern, so it was imported at collection while contributing no tests —
  the mechanism behind two past CI failures from module-level optional-extra imports. The
  `load_test_data` and `update_test_prices` functions are unchanged; only the module path moves,
  and the six `*_local.py` diagnostics that import it are updated. Every file matching either of
  pytest's default patterns now collects at least one test.
- Ported three content improvements from PR #38 by @tschm into the retained Sphinx pages: the
  6.12.0 optional-extras truth, the quickstart's "What to change first" guidance, and the
  landing-page overview and publication links.

## [6.12.0] - 2026-08-10

**Behaviour change:** Dispatching `AlphaSignal.RESIDUAL_MOMENTUM` and
`RESIDUAL_MOM_AND_BETA` through `compute_signal_scores` previously raised
`TypeError: compute_residual_momentum_alpha() got an unexpected keyword argument
'momentum_span'`. PR #23 by @tschm makes both routes run and honour the requested
`momentum_span`. At span 4 versus the receiver default 12, every overlapping score changed;
the measured mean absolute differences were 0.381535895168 score units for residual momentum
and 0.269786618740 for the composite signal.

### Added
- Added a module-scope root-package import-cycle regression guard, adapted from PR #22 by
  @tschm, while retaining function- and method-local import support.
- Restored 37 lineage-event tests under a non-colliding name and expanded the dev suite to
  1,111 tests in PR #23 by @tschm. Fresh line coverage is 89.696766627576%, and the ratchet
  floor is 88 (`floor(measured) - 1`).
- Added a pinned `pip-audit` CI gate over the dependency tree resolved from `pyproject.toml`
  in PR #31 by @tschm.
- ROSAA model execution supports an inert-by-default desk-instruction correction dead-band.
  Current Min/Max and explicit minimum, maximum or fixed-target breaches inside the configured
  tolerance are retained and audited without weakening product or lifecycle constraints.

### Fixed
- Three-or-more-dimensional covariance arrays are labelled as DataFrames before
  `qis.covar_to_corr`, preserving asset labels, in PR #23 by @tschm.
- `plot_mixure2` now unpacks the Matplotlib figure and axes correctly in PR #23 by @tschm.

### Changed
- The S&P 500 span comparison example now uses the project-local output-path helper instead of
  the undeclared private `quant_strats` package, resolving issue #27.
- The Bloomberg S&P 500 universe example now raises an actionable, exception-chained installation
  message when `bbg-fetch` is unavailable, resolving issue #27.
- Renamed the signal-diagnostics test to the repository's `*_test.py` convention in PR #26 by
  @tschm.
- Extended the CI test matrix through Python 3.13 in PR #30 by @tschm; Python 3.12 remains the
  single coverage-gated matrix entry.
- Covariance factorization is now owned exclusively by each low-level CVXPY solver. Wrappers pass
  only `factorize_covar`; solver APIs no longer accept a precomputed factorization, and
  `resolve_covariance_factorization` has been removed. Each enabled solve calls
  `factorize_covariance` directly once and reuses the result internally.
- Factorization-capable single-date optimiser wrappers now have one fixed return contract:
  `(weights, outcome)`. The optional outcome and detailed-output branches were removed; callers
  compute presentation-specific risk-contribution tables separately.
- `validate_solution` now always returns `OptimizationOutcome`. Its legacy tuple return and
  `return_outcome` switch were removed; validated weights and acceptance state are available as
  `outcome.weights` and `outcome.accepted`.

### Removed
- Removed the unused `plotly` dependency and `visualization` extra because no shipped package code
  imports Plotly, resolving issue #27.
- Removed `pandas-datareader` from the `data` extra because no shipped package code imports it,
  resolving issue #27.
- Removed the direct `jinja2` declaration because `pybloqs` already installs it transitively,
  resolving issue #27.
- Removed the orphaned `uv.lock` in PR #32 by @tschm; project dependencies remain declared in
  `pyproject.toml`.

## [6.11.0] - 2026-08-09

**Behaviour change:** risk-cluster matching now has a dedicated `clustering` extra. The default
`mcf` matcher raises a guarded `ImportError` that names `optimalportfolios[clustering]` and the
dependency-free `hungarian` alternative when NetworkX is absent, instead of leaking a raw
`ModuleNotFoundError`.

`estimate_rolling_mixture` now defaults to `n_components=2` (the previous default of three
raised `IndexError` in its two-regime extraction), raises an explicit `ValueError` for other
component counts, and documents and tests its ascending-by-mean output order.

### Added
- The `clustering` extra installs NetworkX for minimum-cost-flow risk-cluster matching.
- Risk-labelling tests compare both matchers with SciPy and brute-force independent references;
  package coverage is now ratcheted at 61% after measuring 62.97%.
- A Sphinx documentation build provides installation guidance, an offline quickstart, and an
  autosummary inventory of every package-root public name; Read the Docs builds it on Python 3.11.

### Changed
- Numerical module headers now state units, conventions, entry points, and package boundaries.
  Docstring coverage remains 100%, with an AST gate enforcing the package-wide Google style.
- CI action revisions and the Ruff minor series are pinned. CI gates stack import invariants,
  docstring coverage, the coverage floor, the full Python 3.10–3.12 suite, and a core install.
- Package-internal root imports were replaced by direct module imports, breaking avoidable import
  cycles without changing the public API.
- Fifteen local plotting and diagnostic scripts no longer use pytest's `*_test.py` naming.
- MIT licensing and package metadata were audited for JOSS and PEP 639 alignment. The existing
  OSI-approved MIT file and consistent `license = {text = "MIT"}` metadata are retained by explicit
  maintainer decision; this release does not change the licence.

## [6.10.0] - 2026-08-09

**No numerical behaviour changes to existing entry points.** The delegated results are pinned
against pre-change characterisation goldens and independent covariance identities at
`rtol=1e-12`.

### Added
- `build_risk_model` adapts rolling factor covariance data, dated current factor snapshots, and
  covariance-only dictionaries to the canonical `qis.RiskModel` computation layer.
- Minimum-tracking-error optimisation now provides paired single-date and rolling entry points;
  the rolling pipeline supports static or time-varying benchmarks, prior-weight drift, and
  point-in-time asset inclusion indicators.
- `compute_eligible_rebalancing_bounds` derives auditable current-to-model implementation
  corridors and rebalancing indicators from instrument-level limits.

### Changed
- `PortfolioOptimisationResult` delegates tracking error, factor/residual tracking-error
  decomposition, and factor exposures to `qis.RiskModel`; output values, labels, and shapes are
  unchanged and characterisation-tested.
- The minimum `qis` version is now 5.7.0, which provides `qis.RiskModel` and `qis.WEIGHT_TOL`.

## [6.9.0] - 2026-08-03

### Added
- `CovarianceFactorization`, `factorize_covariance` and
  `resolve_covariance_factorization` provide one reusable covariance eigendecomposition per
  optimisation solve. The result contains the symmetric positive-semidefinite covariance and its
  square-root factor, together with the raw and stabilised minimum eigenvalues, condition numbers,
  eigenvalue floor and maximum adjustment for audit reporting.
- Structured solver diagnostics through `ConstraintResidual`, `OptimizationOutcome` and
  `evaluate_constraint_residuals`. Callers can request the complete optimisation outcome while
  existing callers continue to receive the original weight output by default.
- `RunDiagnostics` aggregates rejected solver attempts, relaxed group constraints, covariance and
  input-contract diagnostics, zero-loading groups and deduplicated Python warnings for production
  reporting.
- Focused covariance-factorisation tests cover positive-definite, singular and slightly indefinite
  covariance inputs, factor reuse, and equivalence with the legacy quadratic-form geometry.

### Changed
- `OptimiserConfig.factorize_covar` defaults to `True`. Supported CVXPY optimisers now factorise
  the covariance once and reuse that exact factor in their objective, risk constraints and
  post-solve validation: quadratic utility, maximum Sharpe, maximum return at target volatility,
  minimum variance at target return, maximum alpha at target yield, and maximum alpha over
  tracking error. Set the flag to `False` to retain legacy `quad_form` construction.
- Covariance-based constraints accept an optional precomputed factorisation. Volatility, tracking
  error and group tracking-error limits use second-order-cone norms when it is supplied; utility
  tracking-error penalties use the same factorised sum-of-squares representation.
- Input validation reports both the raw covariance condition and the matrix actually supplied to
  the optimiser. Run logging is idempotent, writes UTF-8 output and summarises repeated warnings.

### Fixed
- Singular and numerically indefinite covariance matrices are stabilised with a controlled
  eigenvalue floor before CVXPY canonicalisation. This keeps optimisation and compliance checks on
  identical risk geometry and avoids discrepancies caused by independently refactorising the same
  covariance matrix.
- Solver failure messages now identify the rejected solver attempts and exact residuals instead of
  losing the useful diagnostics behind a generic validation error.

## [6.8.0] - 2026-08-02

**No number moves for any existing caller.** Every span parameter still accepts the scalar it
took before and applies it unchanged at every reporting cadence; the per-cadence mapping is
opt-in and additive.

### Added
- Signal spans accept a per-cadence mapping. `long_span`, `short_span`, `vol_span` and
  `beta_span` on `compute_momentum_alpha`, `compute_low_beta_alpha`,
  `compute_residual_momentum_alpha`, `compute_residual_reversal_alpha`,
  `compute_ra_carry_alpha` and their `*_cluster_alpha` siblings now take either an `int` or a
  `Mapping[str, int]` keyed by reporting cadence. A span is a number of PERIODS and every one
  of these signals estimates one frequency bucket at a time
  (`_compute_raw_*_mixed_freq` loops `qis.get_group_dict`), so a single scalar meant different
  calendar time in each bucket: `long_span=12` is one year of monthly returns and three years
  of quarterly ones, with nothing in the signature saying the unit changed between calls.
  A mapping such as `{'ME': 12, 'QE': 4}` gives every cadence the same calendar horizon.
  Resolution happens at each site that has a scalar cadence in scope and is about to call a
  `_compute_raw_*_single_freq`: inside the mixed-frequency bucket loop, and on the
  single-frequency branch of each entry point. Those raw functions keep an `int` signature and
  never see a mapping. The cross-sectional score is unaffected - it is still computed across the
  whole universe after the buckets are merged.
- `resolve_span(span, freq, name)` in `optimalportfolios.alphas.signals.utils`, the one place
  that decides. `None` passes through, so an optional span stays disableable; a cadence absent
  from the mapping raises rather than inheriting another cadence's entry, which is the scalar
  behaviour being removed.
- `optimalportfolios/alphas/signals/tests/per_cadence_spans_test.py`: 50 checks. Two of them
  are the contract - a scalar is bit-identical to a flat mapping, and a mapping whose `'ME'`
  entry equals the old scalar leaves every monthly column bit-identical while moving the
  quarterly ones. Both are asserted across all five signals and across BOTH dispatch branches:
  `compute_*_alpha` reaches `_compute_*_alpha_mixed_freq`, while `compute_*_cluster_alpha` is
  the only caller of `_compute_raw_*_mixed_freq`, so the cluster entry points are the only
  coverage its bucket loop has. `warmup_period` is derived from the span inside each signal, so
  a per-cadence span carries a per-cadence warmup with it and no second table is needed.
- `optimalportfolios/tests/concat_sort_convention_test.py`: an `axis=1` `pd.concat` in library
  code without an explicit `sort=` fails the suite. What the union of two DatetimeIndexes does
  when the argument is absent has changed twice in two major pandas versions, and the difference
  is a scrambled time axis rather than an error.

### Fixed
- Every `axis=1` `pd.concat` in library code states `sort=` explicitly - 40 call sites in 14
  modules. `sort=True` where the joined index is dates - navs, signal scores, residuals -
  and `sort=False` where it is assets, groups or mixture clusters. pandas 2.2 sorted the union
  of two DatetimeIndexes whatever the argument said; pandas 3.0 honours an explicit
  `sort=False` and leaves the union in appearance order, and pandas 4 drops the implicit sort
  too. Two sites join date indexes that differ by construction - the per-frequency residual
  blocks in `estimate_lasso_factor_covar_data` and the per-frequency excess returns in
  `managers_alpha` - and would have handed an unsorted panel downstream with nothing raising.
  No number moves: the suite is unchanged.

## [6.7.0] - 2026-07-31

### Added
- `align_rolling_clusters(rolling_clusters)` in `optimalportfolios.alphas.signals.utils`, exported
  from the package. `compute_clusters_from_corr_matrix` returns `scipy.cluster.hierarchy.fcluster`
  labels, whose numbering follows the dendrogram traversal and is re-derived independently at
  every estimation date — so `'QE:4'` at one date and `'QE:4'` at the next are unrelated, and a
  time series of the raw labels shows migrations that never happened. This walks the dates forward
  and relabels each partition to the previous one by maximum overlap
  (`scipy.optimize.linear_sum_assignment` on the contingency matrix), returning the aligned
  assignments plus a per-date count of instruments whose cluster genuinely changed. Alignment runs
  within each frequency prefix, because the estimator partitions each frequency bucket separately.
  Measured on the MAC universe (185 responses, 283 monthly estimation dates): the raw labels imply
  140.5 moves per date, the aligned ones 20.5 — 85% of the apparent churn is renumbering.

### Changed

- `optimalportfolios/alphas/profile/profile_alpha_signals.py` moved to
  `optimalportfolios/examples/alphas/profile_alpha_signals.py`. It was an example — its own
  docstring said so — living inside a library package directory, with a module-level `yfinance`
  import in a tree that must import on a core install. Nothing imported it, so no public name
  changes; `optimalportfolios.alphas.profile_alpha_signals` now unambiguously resolves to the
  exported function rather than being shadowed by a same-named module.
- Ruff now enforces three stack invariants that were previously prose: `TID251` bans an import of
  a subject package, `TID253` bans a module-level import of an optional extra, and `ICN` pins the
  `numpy`/`pandas` aliases. Green on the repository as it stands; see `AGENTS.md`.

## [6.6.0] - 2026-07-28

**`estimate_rolling_ewma_covar` is now `qis.estimate_rolling_ewma_covar`.** This package carried
its own implementation of a function `qis` already exports and documents in its core API, with a
near-identical signature — two same-named estimators, in two packages, one depending on the other,
free to drift apart with nothing failing. The local copy is deleted and the name is re-exported
from `qis`, so `from optimalportfolios import estimate_rolling_ewma_covar` keeps working and now
resolves to one implementation instead of two.

Measured before the swap, on the committed `multiasset` fixture over 2007-02 to 2026-05, 77
rebalancing dates:

| configuration | max abs difference |
|---|---|
| `returns_freq='ME'`, `rebalancing_freq='QE'`, `span=24` | **0.0** — bit-identical |
| `returns_freq='ME'`, `rebalancing_freq='YE'`, `span=36` | **0.0** — bit-identical |
| as above with `demean=False` | **0.0** — bit-identical |
| as above with `is_apply_vol_normalised_returns=True` | 5.1e-05 (3.1e-04 relative) |

The one difference is an EWM warm-up artefact and its cause is known: this package's
`compute_returns_from_prices` drops one extra leading row, because after demeaning the first row
is structurally zero, while `qis` keeps it. The demeaned series are bit-identical over their
common tail. The plain covariance path has forgotten the extra observation long before the first
rebalancing date, which is why three of the four configurations agree exactly; the vol-normalised
path divides by a rolling volatility that carries the warm-up in a ratio, so a residual survives.

**A result computed with `is_apply_vol_normalised_returns=True` will move in the fourth decimal.**
Nothing in this package took that path: every internal call site passes the default `False`, and
`EwmaCovarEstimator` and `FactorCovarEstimator` have their own vol-normalisation code that this
change does not touch. Two examples pass `True` and are diagnostic scripts.

Two smaller behaviour changes come with the swap. The local version accepted `**kwargs` and
silently ignored unknown keywords; the `qis` function does not, so a misspelled argument now
raises instead of being dropped. The local version raised `ValueError` when the rebalancing
schedule came out empty; `qis` returns an empty dict instead, so a caller relying on that message
gets a quieter failure.

### Removed
- `optimalportfolios.covar_estimation.ewma_covar_estimator.estimate_rolling_ewma_covar`, the
  local implementation. The name still resolves — it is `qis`'s function now.

### Changed
- `optimalportfolios/tests/public_api_test.py` drops its `estimate_rolling_ewma_covar` entry from
  `QIS_COLLISION_ALLOWLIST`. That test is what found the duplicate, and its staleness check is
  what forced the entry out once the two names became one object.

## [6.5.0] - 2026-07-28

**6.3.0 and 6.4.0 were written up below but never published.** No tag and no
PyPI release was cut for either, so the last version installable from PyPI is
6.2.0 (2026-07-17) and everything documented under 6.3.0 and 6.4.0 — the
`DistanceTransform`, `DependenceMeasure`, `compute_dependence_matrix` and
`compute_gerber_matrix` re-exports from factorlasso — first reaches users here.
**No library behaviour changes in 6.5.0 itself**: the solver, covariance and
backtest paths are unchanged from the 6.4.0 tree.

### Fixed
- `alphas/tests/test_signal_diagnostics.py` imported `plot_signal_diagnostics`
  and `plot_signal_diagnostics_per_component`, which 6.3.0 removed from
  `alphas/signal_diagnostics.py` when the compute-and-plot wrappers moved to
  qis. The module has raised `ImportError` on collection since then; nothing
  reported it because `testpaths` pointed at a directory that is not in the
  repository and CI ran six files by hand. The nine tests covering the moved
  wrappers are dropped — they belong to qis now — and the seventeen covering the
  `AlphasData` adapter, the per-component sweep and the comparison aggregation
  are collected again.
- `yfinance` is no longer imported at module scope in
  `examples/data/test_data.py` and `universe/tests/universe_data_local.py`. Both
  imports are function-local and raise `ImportError` naming the `[data]` extra,
  so a core install collects the suite instead of erroring. `yfinance` remains a
  test-and-example dependency; no library module imports it.
- `[tool.ruff] exclude`, `[tool.coverage.run] omit` and
  `[tool.setuptools.packages.find] exclude` still named `paper_code`, which
  6.2.0 renamed to `papers`. ruff was linting the replication code the
  configuration intends to skip.
- The 6.4.0 entry below recorded the factorlasso floor as `>=0.10.0,<0.11` and
  the 6.3.0 entry as `>=0.9.0,<0.10`. Neither bound was ever in
  `pyproject.toml`, which went from `>=0.8.0,<0.9` to `>=0.10.1` in one step.
  Both lines are corrected in place. The floor is and remains `>=0.10.1`, which
  is where `compute_clusters_from_corr_matrix` stopped raising when
  `n_clusters` exceeds the universe size — the failure mode of a rolling
  factor-covariance fit over a growing universe. No upper bound is declared,
  matching the `qis` floor, whose `<6` cap was dropped in 6.2.0.

### Added
- `optimalportfolios/tests/version_metadata_test.py`: `pyproject.toml`,
  `CITATION.cff` and the `@software` BibTeX entry in `README.md` must carry the
  same version, and `date-released` must be an ISO date. At 6.4.0 the three read
  6.3.0, 6.2.0 and versionless.
- `CITATION.cff` carries the author ORCID iD 0000-0002-7038-1748; the
  `@software` entry in `README.md` carries `version` and a current year.

### Changed
- `[tool.pytest.ini_options] testpaths` is `["optimalportfolios"]`, replacing a
  pointer at a top-level `tests/` directory that is not in the repository. A
  bare `pytest` at the repository root collects 180 tests across seven modules
  and passes on a core install with no data, network or terminal access. The
  other sixteen `*_test.py` files are `run_local_test` diagnostic scripts and
  contribute no collected tests; they are imported during collection and must
  stay importable without the optional extras.
- CI runs `pytest` instead of six hand-picked `python <file>.py` invocations.
  The import-verification and factorlasso re-export checks stay as separate
  steps, and the suite runs on a core install as well as on `[dev]`.
- ruff no longer selects `I`. Import order in this stack groups the scientific
  stack before project packages, which isort's ordering contradicts; the rule
  was selected here and in no other repository of the stack.

## [6.4.0] - 2026-07-24

### Added
- `DependenceMeasure`, `compute_dependence_matrix` and
  `compute_gerber_matrix` re-exported from factorlasso (>= 0.10.0):
  the dependence measure that builds the clustering correlation matrix
  (`pearson` default, `spearman`, `gerber`). No behavioural change —
  the `LassoModel` fields `dependence_measure`, `gerber_threshold` and
  `n_clusters` flow through `FactorCovarEstimator` and `LassoModel.copy`
  generically, and the defaults reproduce the pre-0.10.0 clustering
  exactly.

### Changed
- factorlasso dependency floor raised to `>=0.10.1` (was `>=0.8.0,<0.9`) to
  admit the dependence-measure parameters. Corrected in 6.5.0: this line read
  `>=0.10.0,<0.11` (was `>=0.9.0,<0.10`), a bound `pyproject.toml` never
  carried.

## [6.3.0] - 2026-07-22

### Added
- `DistanceTransform` re-exported from factorlasso (>= 0.9.0) alongside
  `LassoModel` / `LassoModelType`: the correlation-to-distance transform
  for the clustering step of the factor covariance estimation
  (`one_minus_rho` default, `chord`, `arccos`). No behavioural change:
  the `LassoModel.distance_transform` field flows through
  `FactorCovarEstimator` and `LassoModel.copy` generically, and the
  default reproduces the pre-0.9.0 clustering exactly.

### Changed
- `distance_transform` requires factorlasso >= 0.9.0. Corrected in 6.5.0: this
  line read "floor raised to `>=0.9.0,<0.10` (was `>=0.8.0,<0.9`)", but
  `pyproject.toml` still declared `>=0.8.0,<0.9` at this point and moved
  straight to `>=0.10.1` in 6.4.0.

## [6.2.0] - 2026-07-17

### Added
- `rolling_quadratic_optimisation` gains `expected_returns` and
  `wrapper_quadratic_optimisation` gains `means` (both keyword, default `None`):
  the expected-return panel / vector for `PortfolioObjective.QUADRATIC_UTILITY`,
  filtered alongside the covariance for NaN / excluded assets. Both are additive
  keyword arguments; existing callers are unaffected.
- Repo-root `tests/` headless suite (69 tests) collected by bare `pytest`,
  covering the public API surface, general / SAA / TAA solvers against
  closed-form optima, the rolling dispatcher contract, EWMA and factor
  covariance estimation, and the utility layer.
  **Correction, 2026-07-28: this suite was never committed.**
  `git log --all --diff-filter=A -- "tests/*"` returns nothing — no `tests/`
  directory has existed at any point in this repository's history, and the
  `[tool.pytest.ini_options] testpaths = ["tests"]` that 6.5.0 replaced was
  pointing at it. The fixture and loader described in the bullet below did land
  and are in the wheel. The five areas named here are genuinely uncovered: at
  6.5.0 they hold 1,443 statements at 31% line coverage. They are being rebuilt
  in the package's own `<subpackage>/tests/` directories rather than at the
  repository root; this entry is left in place rather than rewritten, because a
  published release note that quietly changes is worth less than one that
  carries its own correction.
- Offline multi-asset universe fixture `examples/data/multiasset_returns.csv`
  (19 instruments across Fixed Income / Equity / Alternatives / Liquidity,
  monthly, with Asset Class and Sub Asset Class metadata) and loader
  `examples.data.multiasset.load_multiasset_data` returning a frozen
  `MultiAssetData(returns, prices, group_data, sub_group_data)`. No network
  access, unlike the yfinance-based loaders. The `examples.data` package data
  now ships in the wheel (`*.csv`), which also fixes the previously unshipped
  `dow30_prices.csv`.

### Changed
- `opt_risk_budgeting` backend switched from the vendored `pyrb` fork to an
  internal solver, `optimization.general.risk_budgeting_solver`
  (`solve_constrained_risk_budgeting`): a pure-NumPy CCD / ADMM-CCD
  implementation of the log-barrier formulation of Richard & Roncalli (2019).
  Weights match `pyrb` to within ADMM tolerance (~5e-5 in weight space); parity
  against frozen `pyrb` baselines and the paper's published tables is pinned in
  `optimization/tests/risk_budgeting_solver_test.py`. `set_pyrb_constraints`
  keeps its name and `(bounds, C, d)` contract; `validate_pyrb_solution` is
  renamed `validate_rb_solution` (internal) and adds a group-inequality-row
  check at the ADMM primal-residual scale.
- `compute_rolling_optimal_weights` estimates rolling EWMA means for
  `QUADRATIC_UTILITY` as it already does for `MAXIMUM_SHARPE_RATIO`.

### Fixed
- `QUADRATIC_UTILITY` through the rolling dispatcher raised `ValueError` at the
  first rebalance because `means` were never forwarded to the solver.
- `rolling_risk_budgeting(risk_budget=None)` crashed on the single-asset guard
  (`len(None)`) and on the covariance-to-budget reindex; the equal-budget
  default now works for any universe size.
- `EwmaCovarEstimator.fit_rolling_covars` and `estimate_rolling_ewma_covar`
  ignored `time_period.end`, running the schedule to the end of the price panel;
  both bounds now apply (`end=None` is unbounded). No change when `end` equals
  the last price date.
- `solve_constrained_risk_budgeting` validated inputs after normalising budgets
  and slicing bounds, so a zero-sum budget emitted a NumPy `RuntimeWarning` and
  malformed bounds raised `IndexError` instead of `ValueError`; validation now
  runs on raw inputs, so every invalid input raises `ValueError` (the caller's
  fallback contract) cleanly.

### Removed
- The vendored `pyrb` package (`optimalportfolios/pyrb/`) and its `numba`
  dependency. `quadprog` is retained for the ADMM Euclidean-projection QP. The
  `examples/comparisons/pyrb_vs_scipy.py` demo is renamed
  `risk_budgeting_ccd_vs_scipy.py`.

## [5.4.3] - 2026-06-28

### Added
- `optimalportfolios.optimization.solver_diagnostics` — new module providing
  post-solve feasibility validation and pre-solve conditioning / input checks
  for the CVXPY, scipy and pyrb optimisers. `validate_solution` inspects
  `problem.status` and tests the returned `w.value` against the constraint set,
  rejecting a populated-but-grossly-infeasible iterate (e.g. weights summing to
  ~1.5e6) that the previous `if optimal_weights is None` check accepted;
  `validate_scipy_solution` (SLSQP) and `validate_pyrb_solution` cover the
  non-CVXPY solvers. `check_covar_conditioning` adds a pre-solve
  covariance-conditioning warning, `diagnose_infeasibility` runs an elastic
  minimum-violation LP reporting which box / group bounds must relax (and by how
  much) to make a rejected rebalance solvable while holding full investment and
  long-only fixed, and `validate_solver_inputs` is a pre-solve input contract.
  Run-level logging aggregators (`SolverRejectionSummary`, `RelaxationSummary`,
  `InputContractSummary`) plus `configure_run_logging` / `log_environment` keep
  per-rebalance noise out of the console.
- `OptimiserConfig` fields `diagnose_infeasibility` (default True — on a rejected
  solve run the cheap second analysis; one extra LP per *rejected* rebalance
  only), `validate_inputs` (default True — pre-solve input contract), and
  `max_constraint_relaxation` (escalate a frozen-overhang group-bound relaxation
  to an ERROR log when a single relaxation exceeds the given magnitude; None
  applies no bound).
- `constraints.RelaxationRecord` — frozen dataclass capturing a frozen-overhang
  group-bound relaxation (total / max relaxation and per-group
  `(group, kind, old, new)` items, `kind` in {`group_max`, `group_min`}),
  attached to log records under `extra={"relaxation": ...}` so a handler can roll
  per-rebalance relaxations into one run-level tally instead of flooding the
  console.

### Changed
- Every solver wrapper (`max_sharpe`, `quadratic`, `max_diversification`,
  `carra_mixture`, `risk_budgeting`, both SAA solvers, both TAA tracking-error
  solvers, `maximise_alpha_with_target_yield`) now routes its output through the
  relevant `validate_*_solution` and, when enabled, runs `validate_solver_inputs`
  pre-solve and `diagnose_solver_failure` on rejection. The scipy path derives
  `status` from `res.success` instead of only null-checking the result.
- Raised dependency floors: `qis>=4.3.2` (was 4.2.7) and `factorlasso>=0.7.2`
  (was 0.5.4).
- Top-level `README.md` slimmed (~1,240 to ~120 lines), with the detailed
  optimiser documentation consolidated out of the package tree.

### Fixed
- GROWM (tre=100, turnover=0.2) blow-up. A near-collinear private-asset block
  (two proxies at corr 1.00) made the covariance rank-deficient (cond ~5e12);
  CLARABEL returned a non-optimal iterate summing to ~1.5e6; the `is None` check
  accepted it and one 2021 quarter poisoned every second-moment backtest
  statistic downstream. Because `cvx.psd_wrap` asserts PSD to CVXPY (suppressing
  the DCP convexity check) and modern CLARABEL stays feasible even at cond ~6e14,
  neither a convexity check nor provoking the solver catches it — the fix
  validates the output unconditionally on every solve.

### Removed
- `optimalportfolios/optimization/README.md` (folded into the top-level README).

## [5.4.2] - 2026-06-14

Tags the same commit as 5.4.0 (`41c1fd2`); no source changes.

## [5.4.0] - 2026-06-14

Refactor of the alpha / signal modules to consolidate cluster-aware logic, with
improved API consistency and backward compatibility.

### Added
- New `residual_reversal` signal and a `covar_estimation/risk_labelling` module.
- Cluster scoring via `score_within_clusters`; `extract_rolling_clusters`
  re-exported from `utils` for backward compatibility.
- `optimalportfolios.alphas` and `optimalportfolios.alphas.signals` now export
  the new cluster-aware symbols and helpers.

### Changed
- Folded the cluster-specific modules into their parents: `momentum`,
  `low_beta` and `residual_momentum` now expose both standard and cluster-aware
  entry points (`compute_*_alpha` and `compute_*_cluster_alpha`). Package-level
  imports are preserved.
- Added shared raw-signal helpers and mixed-frequency support across momentum,
  low-beta and residual-momentum to remove duplication and handle per-frequency
  processing.
- `managers_alpha`: rolling-regression excess-return computation now uses an
  as-of (lagged) beta lookup, matches factor returns to asset return periods,
  handles mixed-frequency groups, and avoids KeyErrors when a block produces no
  data. Annualisation is applied conditionally.

### Removed
- The separate `*_cluster.py` modules. Code importing them by file path must
  update; package-level imports are unaffected.

---

Versions prior to 5.4.0 have not been backfilled. Run `git log --tags --oneline`
for release-by-release commit history.
