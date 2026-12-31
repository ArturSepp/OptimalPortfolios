---
myst:
  html_meta:
    description: >-
      Exact, Ranked and Kernel Execution: runnable synthetic examples, shared lifecycle
      inputs, hard trade rules and the audited Exact-primary production policy.
---

# Execution integration

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-05](https://github.com/ArturSepp/OptimalPortfolios/commit/13ae5d43aa4d44f61787adfa59b18f4204e851ac)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

## Scope

The public engines use descriptive names and the same declared execution domain:

| Module | Contract |
|---|---|
| `optimalportfolios.execution.ranked_execution` | Ranked Execution: bounded support search with joint sizing. |
| `optimalportfolios.execution.exact_execution` | Exact Execution: the matched mixed-integer formulation; a time-limited result need not be optimal. |
| `optimalportfolios.execution.kernel_execution` | Kernel Execution: one pass of restricted mixed-integer problems guided by fractional ticket occupancy. |
| `optimalportfolios.execution.policy` | Exact primary with independently audited Ranked fallback. |

Shared lifecycle, preparation, domain, sizing and audit modules sit outside either
engine. Native solver imports remain optional. Preparation can itself need a
mixed-integer backend, so fallback does not protect against every backend outage.
[Replication bundle for Execution-Constrained Portfolio Rebalancing: Trading Costs and Coordinated Trades](https://doi.org/10.5281/zenodo.24354159) (18 November 2026)
preserves the method comparisons and the software versions used for the experiments.
The local paper workspace is excluded from the repository.
The [prepared-input reference](execution_v2.md) gives the numerical contract.

## Run the execution examples

The [execution tutorial](https://github.com/ArturSepp/OptimalPortfolios/tree/main/examples/execution) starts with a two-asset
switch and shows every input needed to construct a trade list. Run
[`trade_list.py`](../examples/execution/trade_list.py) to follow labelled holdings through
`build_execution_target` and `solve_execution_portfolio`. If you already have prepared
bounds and a funded base, start with [`portfolio_problem.py`](../examples/execution/portfolio_problem.py).
The [examples guide](execution_examples.md) explains how to compare the three methods.

<a id="documentation-and-method-ownership"></a>
<a id="resolved-inputs"></a>

## Consumer inputs

The consumer supplies current and raw target weights, covariance, calendar eligibility,
settlement cash, explicit instruction intervals, instrument bounds and original
fractional group exposures. Workbook reading, group-membership reconciliation,
asset taxonomy, dates and output formatting remain consumer responsibilities.
Missing group membership is not a zero-exposure declaration. Never synthesize it
from an asset-class label or silently discard an active row.

`MandatoryTrades`, `merge_mandatory_trades` and `build_execution_target` implement
shared lifecycle and instruction mechanics. `ExecutionPolicyConfig` is the common
lifecycle configuration; `ExecutionLifecycleConfig` adds `constraint_set`.
Use `RankedExecutionPolicyConfig` or `MatchedExecutionPolicyConfig` for execution.
`ExecutionRankingConfig`, `score_execution_trades` and
`resolve_effective_max_trades` retain diagnostic score and ticket-count conventions;
the modern engines select from executable states, not the diagnostic selected flag.
`compute_group_bound_bridges` reports signed interval feasibility.

Model support uses `MODEL_WEIGHT_ZERO_TOLERANCE` = 1e-6 NAV (0.01 bp), without
changing raw model weights in the risk objective. Actual movement uses a separate
1e-8 zero threshold. The original-unit feasibility audit remains 1e-7 NAV.
A descriptive objective comparison is not permission to weaken a hard row.

<a id="ranking-and-sizing-contract"></a>

## Implementation in optimalportfolios

`resolve_production_problem` compiles the resolved lifecycle table into an
`ExecutionProblem` and its original execution constraints. `prepare_common_execution`
reserves compulsory repairs and supplies a common audited base. Both engines use
this same preparation, objective and audit.

```python
import numpy as np
from optimalportfolios.execution import (
    ExecutionProblem, ExecutionRules, RankedConfig, audit_execution,
    wrapper_ranked_execution,
)

problem = ExecutionProblem(
    names=("Asset", "Cash"), cash=1,
    current=np.array([0.4, 0.6]), base=np.array([0.4, 0.6]),
    target=np.array([0.5, 0.5]), lower=np.array([0.4, 0.0]),
    upper=np.array([0.5, 1.0]), full_lower=np.zeros(2), full_upper=np.ones(2),
    mandatory=np.array([False, False]), categories=("", ""),
    eligible=np.array([True, True]), frozen=np.array([False, False]),
    groups=np.zeros((0, 2)), group_lower=np.zeros(0), group_upper=np.zeros(0),
    rules=ExecutionRules(minimum_ticket=0.01, holding_floor=0.01, ticket_cap=1),
    covariance=np.diag([0.04, 0.0]),
)
solved = wrapper_ranked_execution(problem, RankedConfig(qp_solver="CLARABEL"))
assert audit_execution(problem, solved.weights)["passed"]
```

`wrapper_ranked_execution` returns a candidate and `audit_execution` checks it
against the original inputs. `wrapper_exact_execution` uses the same prepared problem with an explicit
`CORRIDOR` or `FULL` domain. These are different economic domains; Full results
are not matched algorithm comparisons against Corridor results.
`compile_states` constructs executable intervals. `compute_perspective_lower_bound`
provides relaxation guidance. `ExecutionResult` carries weights, status and diagnostics.
`ResolvedExecutionProblem` and `from_resolved_problem` provide an explicit adapter
for resolved numerical tables plus separately supplied, qualified preparation.
They do not reconstruct lifecycle history or silently repair the inputs.

### Investment bounds for Exact and Ranked

`ExecutionProblem.investment` and `minimum_investment` control the sum of the
executed holdings, including settlement cash. Weights are fractions of equity NAV.

| `minimum_investment` | `investment` | Required total weight |
|---|---|---|
| `None` (default) | `1.0` (default) | Exactly 1.0× NAV. A different positive `investment` sets a different fixed total. |
| `1.0` | `2.0` | Any value from 1.0× to 2.0× NAV, inclusive. |

For example, holdings of 0.15 in a locked asset, 1.50 in a fund and 0.05 in
settlement cash total 1.70× NAV. That satisfies the second budget with settlement
cash held at 0.05. The amount financed is 0.70× NAV. A 10% cap on the locked
asset as a share of invested holdings permits up to 0.17× NAV at that total.

When building the lifecycle table for a variable budget, pass
`variable_investment=True` to `build_execution_target` so settlement cash can
stay within its own bounds as total investment changes. `resolve_production_problem`
uses `Constraints.max_exposure` as `investment`. Equal exposure bounds select
fixed investment. For a long-only mandate with unequal bounds, the adapter takes
`minimum_investment` from `Constraints.min_exposure` and requires a
[`LinearConstraints` block with `relative_to_invested=True`](constraints.md#named-signed-linear-rows).
A supplied floor must be finite, positive and strictly below the cap.

### Kernel Execution

`wrapper_kernel_execution(problem, KernelConfig())` accepts the same prepared
`ExecutionProblem` and returns an audited `ExecutionResult`. It requires the
optional MOSEK backend and its licence. The production policy remains Exact
primary with independently audited Ranked fallback. Kernel is an explicit,
separate engine and is not selected by that policy.

`KernelConfig.time_limit_s` defaults to 60 seconds and includes the Clarabel
perspective relaxation and model construction. `minimum_kernel` defaults to 24
and `kernel_per_ticket` to 2. With discretionary budget `B`, the initial kernel
has `min(candidates, max(minimum_kernel, kernel_per_ticket * B))` names. Fractional
trade occupancy determines their order, with name ties. Failed guidance falls
back to name order. The remaining names form equally sized buckets, visited
once. Excluded optional names are pinned to their prepared base weights.

Each bucket stage requires at least one bucket trade. Stages share the remaining
allowance equally, use one native thread and a relative gap target of 1e-4, and
retain candidates only after original-domain and restricted-domain audits.
Incumbents and stage cutoffs use the full scored objective `F`, including costs,
with the cutoff `F <= F(incumbent) + 1e-12`. The best audited trades of each stage
expand the kernel. An in-flight call can overrun the allowance. Diagnostics record
all stages and identify bounds as applying to restricted subproblems only.

This is a convex-quadratic adaptation of the Kernel Search framework of
[Guastaroba and Speranza (2012)](https://doi.org/10.1016/j.ejor.2011.09.004) and
their [general scheme (2014)](https://doi.org/10.1016/j.ejor.2014.04.007).
It uses fractional ticket occupancy rather than LP reduced costs and does not
claim to implement their published index-tracking MILP.

### Optional position cap

`ExecutionRules.position_cap` limits the number of noncash names whose delivered
weight exceeds `zero_tolerance`. The default `None` imposes no limit and leaves
every graph, audit verdict and delivery unchanged. `audit_execution` always
reports the count as `holdings`; with a cap it adds the violation `position_cap`.
A holding floor is not required.

Production sets the cap through `ExecutionPolicyConfig.position_cap`. Preparation
never sees it: `prepare_common_execution` rejects a problem that carries a cap.
`solve_execution_portfolio` and `solve_ranked_execution_portfolio` prepare the
uncapped problem, then call `apply_position_cap(prepared, cap)`. A prepared base
above the cap is admissible input.

A declared cap changes the domain even when it does not bind, because entries
become optional and exits become admissible. `build_execution_target` leaves a new
model entry out of the base and gives it no compulsory category, so it remains an
ordinary candidate. Model exits, cutoff exits, product repairs and instructions are
unchanged. `apply_position_cap` opens the point zero for each optional, eligible,
unfrozen name that the prepared base holds and whose hard lower bound is zero.
Its admissible set becomes its corridor and zero. Sales strictly between zero and
the lower end of the corridor stay excluded. The encoding sets the corridor lower
bound to zero and raises the name's holding floor to the lower end of its corridor.
`provenance["position_cap"]` records the encoding and the opened names. Mandatory,
frozen and ineligible names keep their intervals.

The model adds one row: the held labels of the selected states sum to at most the
cap. A state is held when its upper endpoint exceeds `zero_tolerance`, and a name
with one state contributes a constant. The row enters the integer model, the
continuous relaxation and the fixed-state QP. Under a cap the state compiler gives
every noncash interval that contains zero and positive weights, which occurs where
the holding floor is zero, the point zero as a separate state with the interval's
ticket label. The interval stays, and the two states share the endpoint zero. The
count is therefore exact at zero: a name sold to zero selects the zero state and
leaves the count, so the slot it frees is available to an entry. The model never
counts fewer holdings than the audit. Without a cap the compiled states are
unchanged.

Let `n` be the holdings of the prepared base, `P` the cap, `B` the optional tickets
available (`None` when unlimited), and `X_m` and `X_o` the numbers of mandatory and
of optional held names with a state at zero. A mandatory exit uses its reserved
ticket, so when `n - P > X_m + min(B, X_o)` both production functions raise before
any solve; with unlimited tickets the bound is `X_m + X_o`. The error and
`diagnostics["position_cap"]` carry the five numbers, and `zero_states` is their
sum `X_m + X_o`. Excess holdings are never compulsory repairs. Otherwise Exact
Execution runs first, then Ranked Execution, then the common audit; a call without
an audited delivery fails as before, with the same record.

A group minimum that only a new model entry can carry still forces that entry
under a cap: the lifecycle table lists it as optional, common preparation repairs
the group breach of the base through it, and if the cap or the ticket allowance
excludes it, the call fails as any infeasible problem does.

Exact and Kernel Execution carry the cap through the shared model. Ranked
Execution is not extended: its search does not look for exits, although its
existing rescue search can find some. Its sizing graph contains the row, and the
common audit rejects any delivery above the cap. The cap is qualified for the
`CORRIDOR` domain only; `FULL` with a cap is rejected.

The [position-cap example](../examples/execution/position_cap.py) solves one book
without a cap and under tighter caps, and its
[guide](execution_examples.md#compare-position-caps) explains the results.

### Optional execution scores and search deadline

The prepared problem accepts `weight_score` and `trade_cost`, both aligned to
`names` and expressed in annual variance per unit of portfolio weight. The former
is signed; the latter is nonnegative and must be zero for cash. Given original
holdings `c`, target `m`, annual covariance `Sigma`, weight score `s` and cost `t`,
both matched engines minimise `F = (w-m)'Sigma(w-m) - 2s'(w-c) + 2t'abs(w-c)`.
`None` and all-zero vectors retain the pure tracking-variance objective. Preparation
is score-independent; the caller supplies any economic conversion into these units.

Costs are affine within each compiled state relative to original holdings. A
crossing interval is split at that holding, preserving its endpoints and ticket
classification. This can add states and selectors without changing the feasible
portfolio set. Current compulsory-input guards already exclude the original
holding from mandatory intervals. Selection and joint sizing compare the complete
objective, including cost changes on removals and reversals. Perspective relaxations
change only the quadratic component. Signed weight scores can make `F` negative;
native stopping criteria retain the objective constant and their existing tolerances.

Result diagnostics keep `variance` and annual tracking error as pure risk measures.
`weight_score_value`, `trade_cost_value` and `scored_objective` separately report
`s'(w-c)`, `t'abs(w-c)` and `F`. Native integer solves report both relative and
absolute gaps, with absolute gaps in objective units.

`RankedConfig(time_limit_s=60.)` limits search elapsed time; its default `None`
keeps the unlimited phase schedule. Checkpoints cover candidate generation,
branches, restarts, sizing, guidance and numerical retries. On expiry the method
returns its best independently audited incumbent, including progress from an
unfinished restart, with `status="time_limit"`, `time_limit_reached=True` and
`truncated_phase` diagnostics. An in-flight solve or compilation may overrun the
allowance. If no audited incumbent exists, returned weights remain absent.

<a id="acceptance-and-operational-use"></a>

## Production policy and failures

`solve_ranked_execution_portfolio` resolves, prepares and runs Ranked Execution.
It has no V1 callback or V1 escape. An absent audited result raises with the dated
trade table and diagnostics. It must not become an executable display-model fallback.

`wrapper_execution_policy` attempts Exact first on one immutable prepared problem.
Primary acceptance requires an audited native or boundary-refinement candidate.
A reported bound inconsistent with the delivery disqualifies it. Callback failure, native unavailability, absent witnesses,
invalid weights or inconsistent bounds trigger lazy Ranked fallback on that same
domain. Invalid fallback raises. The policy does not run both engines to pick the
better objective. Native time-limited incumbents remain eligible when all gates pass.
`solve_execution_portfolio` adds lifecycle compilation and common preparation.

`ExecutionOptimizationResult` contains weights, a trade table and an
`OptimizationOutcome`; both `accepted` and `compliant` must pass.
`ExecutionSolverInfeasibility` retains structural diagnostics where applicable.
Modern audit metadata is stored at `trade_table.attrs["execution"]`.
Engine labels are `exact_execution`, `ranked_execution` and
`ranked_audited_fallback`. Numerical trade-table column values are preserved.

To extract orders, start with an accepted, compliant result. Use every noncash row whose
absolute `executed_trade` exceeds the problem's `zero_tolerance`. Split these orders with
`mandatory_trade`. Filtering only on `selected_trade` omits compulsory orders. Compare
`original_base_weight` and `base_weight` to identify the effect of preparation. Check the
signed orders against the cash change and both ticket subtotals against the audit.

<a id="opt-in-scoring-and-support-search"></a>
<a id="guarded-proposals-and-compression"></a>
<a id="compression-of-independent-ranking-branches"></a>
<a id="bounded-support-swaps"></a>
<a id="reusing-identical-resolved-projections"></a>
<a id="reusing-compatible-projection-programs"></a>
<a id="delivering-eligible-incumbents-during-search"></a>

## Migration from numbered interfaces

| Previous interface | Current interface |
|---|---|
| `execution.v2.ranked` | `execution.ranked_execution` |
| `execution.v2.exact` | `execution.exact_execution` |
| `execution.v2.primary` | `execution.policy` |
| `V2ExecutionPolicyConfig` | `RankedExecutionPolicyConfig` |
| `solve_v2_execution_portfolio` | `solve_ranked_execution_portfolio` |
| `wrapper_matched_execution` | `wrapper_execution_policy` |
| `solve_matched_execution_portfolio` | `solve_execution_portfolio` |
| `execution.MIQP.solve_exact_execution_portfolio` | None; see [removed operational MIQP](#removed-operational-miqp) |

The V1 projection/search, guarded and branched entry points are retired. The former
`solve_ranked_execution(ResolvedExecutionProblem)` is not silently repurposed.
The `allow_v1_fallback` keyword and `fallback` callback are removed; passing them
to the new policy raises. This is a deliberate breaking policy-interface change.
Shared target resolution, schemas, funding conventions and audit tolerances survive.

Historical experiments and serialized records continue in the retained OP 9.2.0
cohort. Do not rewrite their labels, pickles, hashes or numerical expectations.
Export explicit numerical tables/configuration under their owning runtime before
comparing with this API. A namespace migration is not evidence of solver superiority.

Rosaa workbook aliases can retain `ranked_v2` and `matched_miqp_v2` only with an
explicit migration notice and unchanged routing. Old `exact` and `exact_soft`
selected the [removed operational MIQP](#removed-operational-miqp), never the
matched engine. Retired `ranked`
and `risk_budget_ranked` require an explicit replacement choice.

## Configuration and result fields

The following lists name the complete owned dataclass fields. Economic inputs and
numerical controls retain their existing units and defaults. Shared legacy scoring
fields remain for lifecycle and diagnostic compatibility; the modern policy rejects
controls that would change its full-covariance objective or state search.

`ExecutionProblem`: `names`, `cash`, `current`, `base`, `target`, `lower`, `upper`, `full_lower`, `full_upper`, `groups`, `group_lower`, `group_upper`, `mandatory`, `categories`, `eligible`, `frozen`, `rules`, `covariance`, `factor_loadings`, `factor_covariance`, `residual_variance`, `investment`, `annualisation`, `provenance`, `preparation_seconds`, `weight_score`, `trade_cost`, `minimum_investment`.

`ExecutionRules`: `minimum_ticket`, `holding_floor`, `ticket_cap`, `mandatory_count_in_cap`, `exemption_mask`, `discretionary_allowance`, `zero_tolerance`, `audit_tolerance`, `position_cap`.

`RankedConfig`: `drop`, `exchange`, `compute_bound`, `rescue_trials`, `mandatory_state_trials`, `objective_tolerance`, `qp_solver`, `improvement_passes`, `time_limit_s`.

`ExecutionResult`: `weights`, `status`, `diagnostics`.

`ExecutionRankingConfig`: `tre_weight_by_asset_class`, `max_trades`, `add_mandatory_trades_to_max_trades`, `minimum_trade_score`, `sequential_greedy_selection`.

`ResolvedExecutionProblem`: `target`, `covariance`, `alphas`, `asset_classes`, `constraints`, `ranking_config`, `optimiser_config`, `asset_class_tre_weights`, `partition_groups`, `expand_for_feasibility`, `sign_directed_rescue`, `allow_corridor_relaxation`, `preserve_model_directions`, `context`.

`ExecutionOptimizationResult`: `weights`, `trade_table`, `outcome`.

`ExecutionPolicyConfig`: `small_trade_cutoff`, `small_trade_cutoff_by_asset_class`, `sell_down_dust_threshold`, `material_trade_threshold`, `max_trades`, `expand_for_feasibility`, `minimum_trade_score`, `sequential_greedy_selection`, `sign_directed_rescue`, `allow_corridor_relaxation`, `tre_weight_by_asset_class`, `use_weight_drift`, `mandatory_trades`, `output_by_ticker`, `instruction_correction_tolerance`, `add_mandatory_trades_to_max_trades`, `position_cap`.

`ExecutionLifecycleConfig`: `small_trade_cutoff`, `small_trade_cutoff_by_asset_class`, `sell_down_dust_threshold`, `material_trade_threshold`, `max_trades`, `expand_for_feasibility`, `minimum_trade_score`, `sequential_greedy_selection`, `sign_directed_rescue`, `allow_corridor_relaxation`, `tre_weight_by_asset_class`, `use_weight_drift`, `mandatory_trades`, `output_by_ticker`, `instruction_correction_tolerance`, `add_mandatory_trades_to_max_trades`, `position_cap`, `constraint_set`.

`RankedExecutionPolicyConfig`: `small_trade_cutoff`, `small_trade_cutoff_by_asset_class`, `sell_down_dust_threshold`, `material_trade_threshold`, `max_trades`, `expand_for_feasibility`, `minimum_trade_score`, `sequential_greedy_selection`, `sign_directed_rescue`, `allow_corridor_relaxation`, `tre_weight_by_asset_class`, `use_weight_drift`, `mandatory_trades`, `output_by_ticker`, `instruction_correction_tolerance`, `add_mandatory_trades_to_max_trades`, `position_cap`, `constraint_set`, `ranked_config`, `preparation_time_limit_s`, `preparation_solver`.

`MatchedExecutionPolicyConfig`: `small_trade_cutoff`, `small_trade_cutoff_by_asset_class`, `sell_down_dust_threshold`, `material_trade_threshold`, `max_trades`, `expand_for_feasibility`, `minimum_trade_score`, `sequential_greedy_selection`, `sign_directed_rescue`, `allow_corridor_relaxation`, `tre_weight_by_asset_class`, `use_weight_drift`, `mandatory_trades`, `output_by_ticker`, `instruction_correction_tolerance`, `add_mandatory_trades_to_max_trades`, `position_cap`, `constraint_set`, `ranked_config`, `preparation_time_limit_s`, `preparation_solver`, `primary_time_limit_s`, `primary_threads`, `primary_gap_rel`.

`MandatoryTrades`: `hard_sell`, `hard_buy_min`, `hard_max`, `hard_target`.

<a id="production-preparation-and-operational-exact-controls"></a>
<a id="legacy-operational-model"></a>

## Removed operational MIQP

The operational MIQP is removed: the module `optimalportfolios.execution.legacy_miqp`
with `solve_legacy_miqp_portfolio`, its configuration class `ExactExecutionConfig`,
and the `exact_execution` field of `ExecutionPolicyConfig` and its subclasses.
Release 10.1.0 is the last release that ships them. Passing `exact_execution=`
now raises `TypeError`; there is no alias.

Exact, Ranked and Kernel Execution do not reproduce that model. They have no
alpha term, repair-on-touch rule or soft sub-asset-class penalty, and their
[optional position cap](#optional-position-cap) is not a port of its
`max_positions`. A caller that needs those semantics stays on release 10.1.0 or earlier.

<a id="see-also"></a>

## Verification and references

Run the package execution tests with the repository's prescribed external runtime.
Qualification compares delivered weights, trade selection, mandatory categories,
hard bounds, residuals and fallback acceptance, separately from metadata names.
[QIS](https://github.com/ArturSepp/QuantInvestStrats) owns the surrounding backtest
and risk-reporting calculations. See [constraints](constraints.md),
[prepared execution](execution_v2.md) and the
[execution study](research_papers.md#exact-execution-ranked-execution-and-kernel-search).
