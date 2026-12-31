# From model weights to an audited trade list

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

You hold 50% in one asset and 45% in another. The model wants those weights reversed.
Can you make progress if you may trade just one name? Try the switch below, then use
the second example to see how a compulsory sale changes the decision.

**Current** means what you own immediately before trading. **Model** means what you
would like to own. **Execution** means the feasible portfolio you will hold after
trading. OP chooses trades to reduce the risk of the remaining difference from the model.
Every example uses synthetic data, runs offline and prints its results.

| Start here | What you will learn |
|---|---|
| [1. Fund a switch](#1-try-a-funded-switch) | Why two tickets can do what one cannot |
| [2. Build the order list](#2-which-trades-must-i-make-and-which-can-i-choose) | Mandatory exits, eligibility, cash and discretionary trades |
| [3. Supply inputs](#3-build-your-own-problem) | How to configure the lifecycle or provide prepared arrays |
| [4. Choose a policy](#4-choose-a-policy-and-read-the-audit) | When Exact, Ranked and Kernel run and what the audit proves |
| [5. Compare methods](#5-compare-methods-then-change-one-setting) | How ticket limits and trading costs affect execution |

## 1. Try a funded switch

From the [source repository](https://github.com/ArturSepp/OptimalPortfolios), use a
dedicated environment and run these commands from the repository root. Skip installation
if the matching checkout is already installed. The wheel alone does not ship `examples/`.
See [installation](../../docs/installation.md) for environment setup. On Windows with
OneDrive, keep the environment outside the checkout.

```console
python -m pip install -e .
python -m examples.execution.coordinated_trades
```

One **ticket** is one noncash instrument whose final weight changes. A limit on tickets
allows you to hold many more instruments than you trade. Weights are fractions of net
asset value (NAV), so `0.02` means 2% of the whole portfolio. A sale is negative.

| Instrument | Current | Model | Final with 1 ticket | Final with 2 tickets |
|---|---:|---:|---:|---:|
| Seller | 50% | 45% | 50% | 45% |
| Buyer | 45% | 50% | 45% | 50% |
| Cash | 5% | 5% | 5% | 5% |

Cash must stay between 4.9% and 5.1%. Buying alone can spend only 0.1% of NAV.
Selling alone can raise only 0.1%. Each trade must reach 2%, so a single ticket
goes unused. With two tickets, sell 5% of NAV and buy 5%. Net cash movement is zero.
**Gross noncash turnover** adds the absolute changes, giving 10%. Cash never uses a ticket.

[The full example](coordinated_trades.py) supplies a 94.9–95.1% band on the two assets
together, a 1% floor on positive holdings, 20% annual volatility on each noncash asset,
zero correlation between them and zero cash variance. Run this short version in Python.

```python
from examples.execution.coordinated_trades import pair_problem
from optimalportfolios.execution import audit_execution, wrapper_ranked_execution

for cap in (1, 2):
    problem = pair_problem(ticket_cap=cap)
    solved = wrapper_ranked_execution(problem)
    audit = audit_execution(problem, solved.weights)
    assert audit["passed"], audit["violations"]
    print(cap, audit["tickets"], round(100 * audit["gross_noncash_turnover"], 2))
```

The columns are tickets allowed, tickets used and gross turnover in percent.

```text
1 0 0.0
2 2 10.0
```

## 2. Which trades must I make and which can I choose?

```console
python -m examples.execution.trade_list
```

[trade_list.py](trade_list.py) starts with labelled holdings and instructions.
`build_execution_target` resolves the requirements for this date. Then
`solve_execution_portfolio` prepares a funded starting point, applies the policy
and checks the result. Look for three views in the output.

### Mandatory trades and funding

The **base** is the portfolio after compulsory moves and their cash funding. Here a
holding leaves the model. Selling it puts 4% into cash before any optional purchase.
The previous eligible model equals current holdings in this illustration only.

| Instrument | Current | Raw model | Base | 1 total ticket | 1 discretionary ticket |
|---|---:|---:|---:|---:|---:|
| Exit | 4% | 0% | 0% | 0% | 0% |
| Buy | 30% | 34% | 30% | 30% | 34% |
| Fixed | 20% | 23% | 20% | 20% | 20% |
| Off-cycle | 20% | 16% | 20% | 20% | 20% |
| Small | 21% | 22% | 21% | 21% | 21% |
| Cash | 5% | 5% | 9% | 9% | 5% |

The raw model remains the risk reference. The **effective target** reflects policy
limits and funds the resulting noncash weights with cash. Pinning Fixed at 20% reduces
its target by 3 percentage points, so effective target cash is 8%. The base holds 9%
cash after the sale. The final portfolio can differ from both.

Product minimum and maximum repairs come first. OP then applies model lifecycle rules
and finally explicit instructions within the permitted bounds. A resolved instruction
sets a holding requirement. A pin already satisfied at 20% uses no ticket. A one-sided
instruction can permit further movement beyond the first compliant weight.

| Mandatory category in the prepared problem | Why the holding must change |
|---|---|
| `model_entry`, `model_exit` | The model crosses the effective cutoff into an unheld name or out of a held name. Prior eligible model weights establish the transition. Hard limits and fixed instructions still apply. |
| `small_cutoff` | A held name is excluded by the small-weight rule. Hard minima and group capacity can limit a sell-down. |
| `product_min_buy`, `product_max_sell` | Current holdings breach a product minimum or maximum. |
| `instruction_min_buy`, `instruction_max_sell` | A required buy, reduction or fixed instruction changes the position. Fixed moves are classified by direction. |
| `forced_dust_exit` | A compulsory repair closes a residual position. |
| `compulsory_saa_funding_repair` | Common preparation requires an additional move to restore feasible funding or allocations. It reserves a ticket. |

A row can have several lifecycle reasons but only one final mandatory category.
Compare `original_base_weight` with `base_weight` after preparation. The sample starts
feasible. A real repair can require a separate solver. If preparation fails, stop.

### Eligible trade list

1. Screen ordinary moves toward the model. The model must exceed the applicable
   cutoff. Remove mandatory names, fixed pins, cutoff sell-down rows and settlement
   cash. OP calls this ordinary-move test `rule4_trade`.
2. Apply the date's trading permission and materiality test to the desired change.
   `trade_candidate` records this screen. **Off-cycle** cannot rebalance on this date.
3. Inspect the permitted final weights. OP resolves ordinary bounds using the rule
   and calendar flags. `compile_states` then shows whether any trade of legal size fits
   the bounds and holding floor. **Small** is eligible in the prepared problem but its
   21–22% range cannot fit the 2% minimum. The example's `optional_move` column
   identifies a noncash, nonmandatory name with a ticket-bearing state.
4. Check feasibility jointly. Even a legal purchase needs cash, group capacity and a
   ticket. **Buy** can trade locally in both runs. Only the second has a ticket left.

Why does **Exit** show `frozen=True` and `eligible=False`? Its final weight is already
fixed at zero. It has no further choice of size, yet getting there from 4% still
requires a compulsory sale. Read the mandatory column before interpreting eligibility.

### Final orders and ticket budgets

Both runs set `max_trades=1`. Only `add_mandatory_trades_to_max_trades` changes.

| Setting | Compulsory order | Discretionary order | Gross turnover | Cash | Annual tracking error |
|---|---|---|---:|---:|---:|
| `False`, total cap 1 | Sell Exit 4% | None | 4% | 9% | 129.61 bp |
| `True`, allowance 1 plus 1 compulsory | Sell Exit 4% | Buy 4% | 8% | 5% | 101.98 bp |

Tracking error measures the annualized risk of the final weights relative to the raw
model. One basis point (bp) is 0.01 percentage points. Both decisions meet the 5–10%
cash and 90–95% noncash bounds. With two compulsory trades and `max_trades=10`,
the total-cap convention leaves eight discretionary slots. The additional convention
allows ten discretionary trades and twelve total. A cap need never be filled.

**To produce the complete order list**, check `accepted` and `compliant`, then
take every noncash `executed_trade` whose absolute size exceeds `zero_tolerance`.
Split by `mandatory_trade`. Filtering on `selected_trade` alone loses the compulsory
exit because that flag covers discretionary orders. The signed orders plus the cash
change must sum to zero. Inspect `trade_table.attrs["execution"]["audit"]` for ticket
counts, exemptions, violations and residuals. Round only for display.

## 3. Build your own problem

Choose the interface that matches your inputs.

| What you have | First step | Solve |
|---|---|---|
| Holdings, model and trading instructions indexed by asset | `build_execution_target` in [trade_list.py](trade_list.py) | `solve_execution_portfolio` performs preparation and applies the matched policy |
| A funded base and explicit trading intervals | `ExecutionProblem` in [portfolio_problem.py](portfolio_problem.py) | `wrapper_execution_policy` or an individual search wrapper, then `audit_execution` |

### Labelled inputs

Use one decision date. Align every Series and both covariance axes to the same unique
asset labels, including cash. Supply weights as decimal NAV fractions. The first three
arguments to `build_execution_target` are required.

| Argument | Input and default | Role in the example |
|---|---|---|
| `current_weights` | Series of pre-trade holdings | Include price drift since the last execution. Exit still weighs 4%. |
| `model_weights` | Series of current raw targets | Exit has a zero target. The raw vector stays available for risk measurement. |
| `config` | Execution policy object | Use `MatchedExecutionPolicyConfig` with explicit neutral class weights. See the settings below. |
| `previous_model_weights` | Optional Series, defaults to current model | Use the model at each instrument's last eligible decision. Omitting it removes entry and exit transition labels. |
| `settlement_cash_asset` | Optional name, inferred if one label contains “cash” | Supply `"Cash"` explicitly. The optimisation requires exactly one settlement account. |
| `rebalancing_allowed` | Optional Boolean Series, all allowed if omitted | False for Off-cycle. An omitted name in a supplied mask is closed. |
| `required_min_weights`, `required_max_weights` | Optional Series, defaults 0 and 1 | Product bounds including 5–10% cash. Pass the same limits to the solver. |
| `mandatory_trades` | Optional `MandatoryTrades`, defaults to the configuration's instructions | `hard_sell` lists full exits. `hard_buy_min`, `hard_max` and `hard_target` map names to minimum, maximum and fixed final weights. Here `hard_target={"Fixed": 0.20}`. |
| `instruction_audit` | Optional DataFrame | Carry `Instruction`, `Comment` and `Source` by asset when provided. |
| `asset_classes` | Optional Series of class labels | Required for custom class cutoffs. Omitted for a uniform floor. |
| `group_loadings`, `group_min`, `group_max` | Optional assets-by-groups DataFrame plus two Series indexed by its columns | Supply the same memberships and bands at both steps. Noncash totals 90–95%. Resolve missing membership before solving. |
| `variable_investment` | Boolean, default `False` | Leave it off for this funded switch. Set it to `True` when total investment can vary and settlement cash follows its own bounds. |

Pass the returned `trade_table`, `base_constraints`, `covariance` and the same `config`
to `solve_execution_portfolio`. An optional `context` string labels the decision.
This example uses long-only `Constraints` with a fixed investment, instrument limits
and `GroupLowerUpperConstraints`. For a variable budget, supply a positive
`min_exposure` below `max_exposure` and a `LinearConstraints` block with
`relative_to_invested=True`. A 10% cap on an asset at 1.5 times NAV allows a
holding of 15% of NAV. Covariance is an annual asset-by-asset DataFrame.
Execution scopes out inherited model turnover and tracking-error controls, related
costs and utility weights. It rejects unsupported hard rows such as target portfolio
volatility, return, beta, style, sector deviation and absolute linear constraints.
See [execution integration](../../docs/execution.md) for the full contract.

### Settings that determine the order list

| Setting | Meaning and default | Walkthrough |
|---|---|---|
| `small_trade_cutoff`, `small_trade_cutoff_by_asset_class` | Scalar model cutoff and nonzero holding floor, 0.0049 by default. Class overrides take precedence when supplied. | 0.01, with overrides set to `None` |
| `material_trade_threshold` | Minimum absolute size of a non-exempt trade, default 0.0020 | 0.02 |
| `max_trades`, `add_mandatory_trades_to_max_trades` | Default unlimited and `False`. Choose a total cap or a discretionary allowance. | 1, with both conventions |
| `position_cap` | Optional cap on noncash holdings after the trade, default `None`. A cap makes new model entries optional and lets held names exit to zero; see [the position cap](../../docs/execution.md#optional-position-cap). | Not set |
| `tre_weight_by_asset_class` | Required nonempty mapping. Matched execution uses full covariance with neutral class weights. | `{"Risk": 1.0}` |
| `instruction_correction_tolerance`, `sell_down_dust_threshold` | Instruction correction dead band (0) and lifecycle dust setting (0.0001). Neither sets the independent audit tolerance. | Defaults |
| `preparation_solver`, `preparation_time_limit_s` | MOSEK and 30 seconds for common preparation when repair is necessary | Funded base passes the initial audit |
| `primary_time_limit_s`, `primary_threads`, `primary_gap_rel` | Exact search budget in seconds, native threads and requested relative optimality gap | Defaults 10, 1 and 0.0001 |
| `ranked_config` | `RankedConfig` controls support search and joint sizing, with CLARABEL for the continuous problem | Defaults, including three improvement passes |

Keep `expand_for_feasibility` set to `True` for common preparation. Matched execution rejects
legacy `exact_execution`, a `minimum_trade_score`, sequential greedy selection,
sign-directed rescue, corridor relaxation and non-neutral class weights.
A solver's stopping gap controls time spent searching for a better objective.
It never authorizes a larger constraint residual.

<details>
<summary>Advanced policy and search inputs</summary>

The example supplies drifted holdings and trading limits. In a larger pipeline,
`use_weight_drift` (default `True`) and `output_by_ticker` (default `False`)
describe upstream holdings and downstream labels. `constraint_set` defaults to
`Min / Max` and can identify `Min_execution / Max_execution` inputs. These settings do
not read files or transform supplied holdings in the one-date example. Leave
`exact_execution` and `minimum_trade_score` at `None`, and `sequential_greedy_selection`,
`sign_directed_rescue` and `allow_corridor_relaxation` at `False`.

| Search input | How to read it |
|---|---|
| Ranked `qp_solver`, `time_limit_s` | CLARABEL sizes the trades. A default time limit of `None` lets the bounded search finish its scheduled passes. |
| Ranked `drop`, `exchange`, `improvement_passes` | By default try removing and replacing names, with three improvement passes. |
| Ranked `rescue_trials`, `mandatory_state_trials` | Default search budgets of 24 rescue trials and 32 mandatory-state trials. |
| Ranked `objective_tolerance`, `compute_bound` | 1e-12 tests objective improvements. The optional bound calculation is off by default. |
| Direct Exact `problem`, `formulation`, `perspective`, `mip_start` | Supply a prepared problem and `CORRIDOR` or `FULL`. Default perspective strengthening is off and there is no extra starting portfolio. |
| Direct Exact `solver`, `time_limit_s`, `threads`, `gap_rel` | Direct defaults are MOSEK, 600 seconds, 4 threads and 1e-4. The comparison explicitly requests 10 seconds and 1 thread. The matched policy has its own primary settings above. |
| Kernel `minimum_kernel`, `kernel_per_ticket`, `time_limit_s` | Start with the larger of 24 names or 2 per discretionary ticket, capped by available candidates. Default budget is 60 seconds. The teaching run uses 2 names minimum, 1 per ticket and 10 seconds. |

</details>

### Prepared inputs, field by field

```console
python -m examples.execution.portfolio_problem
```

[portfolio_problem.py](portfolio_problem.py) prints the seven assets, bounds,
group memberships, legal final-weight intervals and starting audit. Import the
builder with `from examples.execution.portfolio_problem import portfolio_problem`.
Set `ticket_cap` and `cost` on this builder when constructing your own comparison.
This snippet prints the actual method and the number of orders. The method depends
on your backend. The default case uses two tickets.

```python
from examples.execution.portfolio_problem import portfolio_problem
from optimalportfolios.execution import MatchedExecutionPolicyConfig, wrapper_execution_policy

problem = portfolio_problem(ticket_cap=3, cost=0.0)
config = MatchedExecutionPolicyConfig(tre_weight_by_asset_class={"Risk": 1.0})
result = wrapper_execution_policy(problem, config)
print(result.diagnostics["engine"], result.diagnostics["audit"]["tickets"])
```

The six noncash names are three equities, two bonds and a diversifier. Cash is last.
Equities must total 42–55%, bonds 28–40% and equities plus the diversifier 55–70%.
The same asset can count in several groups. Here the funded base equals current holdings.
For ordinary names the corridor spans current to model. Cash retains its 4.9–5.1% band.

Let `n` include cash, `g` count group rows and `k` count risk factors. Supply the
first six rows of this table and one complete risk representation. Every asset vector
has length `n` and uses the same order. OP expects prepared bounds explicitly.

| `ExecutionProblem` fields | Type, units and purpose |
|---|---|
| `names`, `cash` | Ordered tuple of unique names and zero-based cash index, here 6. |
| `current`, `base`, `target` | Pre-trade weights, funded post-compulsory weights and raw model weights. In this case Equity_A starts at 0.22 and targets 0.16. |
| `lower`, `upper` | Permitted final-weight intervals for CORRIDOR. Equity_A can finish between 0.16 and 0.22. |
| `full_lower`, `full_upper` | Containing eligible hard limits for FULL. Equity_A has 0–0.30. Retain all mandatory restrictions and pins. |
| `groups`, `group_lower`, `group_upper` | A `g × n` exposure matrix and two length-`g` allocation limits. This orientation is the transpose of labelled loadings. Fractional exposure is valid. With no groups supply a `0 × n` matrix and empty limits. |
| `mandatory`, `categories`, `eligible`, `frozen` | Three Boolean masks and a tuple of reason strings in asset order. Here all assets are eligible, none mandatory or frozen, and categories are empty strings. |
| `rules` | Optional `ExecutionRules`. The builder supplies explicit teaching settings below. |
| `covariance` | Annual positive semidefinite `n × n` matrix. The builder squares annual volatilities 20%, 18%, 16%, 6%, 8%, 12%, 0% on the diagonal. |
| `factor_loadings`, `factor_covariance`, `residual_variance` | Alternative complete risk inputs, `n × k` exposures, `k × k` annual factor covariance and `n` nonnegative annual residual variances. Both representations must agree if supplied together. |
| `investment`, `minimum_investment` | With the default floor of `None`, holdings including cash must sum to `investment` (default 1.0). A positive floor below that cap allows any total in the inclusive range. |
| `annualisation` | Covariance convention `"annual"`. |
| `weight_score`, `trade_cost` | Optional signed benefit and nonnegative trading penalty per asset in annual variance per unit of weight. Default zero. Cash cost must be zero. |
| `provenance`, `preparation_seconds` | Optional metadata mapping and elapsed preparation time, default empty and 0. |

A compulsory noncash move is exactly a change from `current` to `base` larger than
the zero tolerance in absolute value. Its interval must exclude the current weight and
be identical under both formulations. Pin any frozen or ineligible optional name to
its base in both domains. Flags alone cannot enforce a holding.

| `ExecutionRules` field | Library default | Meaning in the prepared example |
|---|---|---|
| `minimum_ticket` | 0.0025 | 0.02 minimum change from current for a non-exempt trade |
| `holding_floor` | 0 | 0.01 minimum final positive noncash weight, scalar or per name. Exiting to zero is allowed when the bounds permit it. |
| `ticket_cap` | `None` | At most three distinct noncash trades |
| `mandatory_count_in_cap` | `True`, required | Every compulsory name consumes a ticket |
| `exemption_mask` | `False` | Only mandatory noncash trades may be exempt from minimum size. They still count and must respect the floor. The lifecycle adapter declares exemptions explicitly. |
| `discretionary_allowance` | `None` | When supplied, total capacity must equal the compulsory count plus this allowance. |
| `zero_tolerance` | 1e-8 | Movement threshold for ticket counting |
| `audit_tolerance` | 1e-7 | Feasibility residual limit for the independent audit |
| `position_cap` | `None` | Not set. A cap on noncash holdings is applied to a prepared problem with `apply_position_cap`, never before preparation. |

The lifecycle separately treats absolute model weights up to 1e-6 as zero for
eligibility. The raw model stays intact. Keep all three conventions distinct.

## 4. Choose a policy and read the audit

```console
python -m examples.execution.policy
```

[policy.py](policy.py) recommends **Exact primary with audited Ranked fallback** for
this prepared problem. `wrapper_execution_policy` uses the rules and limits in the
problem. The configuration supplies search controls. Inspect the printed engine,
fallback reason, orders and model gaps.

- **Exact** solves a mixed-integer model over the complete supplied corridor. A
  time-limited candidate can pass when there is audited native or boundary-refinement
  evidence, the independent checks pass and no reported bound contradicts the result.
- **Ranked** searches combinations of trades and sizes them together. The policy runs
  it on the same problem if the primary backend is unavailable, fails, reports
  callback errors, lacks qualifying evidence or fails the audit or bound check.
  If Ranked also fails the audit, the policy raises. It never chooses between two
  simultaneous recommendations.
- **Kernel** uses a relaxation to guide a series of smaller mixed-integer searches.
  It is a comparison method here. Its restricted bounds cannot certify the global result.

**CORRIDOR** and **FULL** specify what trades are permitted. CORRIDOR uses the
supplied narrower intervals. FULL allows the broader hard bounds while retaining
compulsory restrictions and pins. Switching formulations can change the answer
even for the same search method. The examples compare methods on CORRIDOR.

The independent audit checks original bounds, group exposures, investment, positive
holding floors, minimum trade sizes and ticket counts. A passing audit establishes
feasibility. A claim of optimality also needs appropriate solver evidence.

## 5. Compare methods, then change one setting

[compare_methods.py](compare_methods.py) runs Ranked with core OP and labels the two
native methods **NOT RUN**. Start with the default, lower only the ticket cap, then
restore it and raise only the cost.

```console
python -m examples.execution.compare_methods
python -m examples.execution.compare_methods --tickets 2
python -m examples.execution.compare_methods --cost 0.0005
```

The default cap of three allows a two-ticket switch. A cap of two leaves that
switch available. With the cost coefficient set to 0.0005, gross turnover drops
from about 12.00% to 9.23% and annual tracking error rises from about 56.57 to
67.70 bp. At zero cost the switch sells about 6% of NAV in Equity_A and buys 6% in Equity_B.
At the higher cost it sells about 4.66%, buys 4.56% and leaves 5.10% in cash.

**Objective** equals annual tracking variance minus twice the signed weight-score
contribution plus twice the cost of absolute trades from current holdings.
`--cost` supplies a common annual variance penalty per unit of traded NAV on
noncash assets. Do not enter a quoted spread in basis points here. The example
has no weight scores. Lower objective is better within the same specification.
Tracking error excludes the cost term.

### Optional comparison with a licensed backend

For Exact and Kernel use the `exact` extra, the qualified CVXPY adapter and a valid
MOSEK licence. In the same source environment run the following.

```console
python -m pip install -e ".[exact]" "cvxpy==1.9.4"
python -m examples.execution.compare_methods --native --seconds 10
python -m examples.execution.compare_methods --native --tickets 2
python -m examples.execution.compare_methods --native --cost 0.0005
```

All searches receive the same prepared problem and requested time allowance with
no cross-method warm starts. For this small example Kernel uses `minimum_kernel=2`
and `kernel_per_ticket=1` to demonstrate multiple stages. Library defaults are 24
and 2. The comparison requires direct native candidate evidence for native runs.
It flags failures even if the starting portfolio is feasible. Check the native
statuses and bucket counts alongside the audit. A later Kernel bucket can report
`unknown` while the method retains an earlier audited candidate. This gives no
certificate for that bucket. Elapsed times are illustrative.

## 6. Cap the number of holdings

[position_cap.py](position_cap.py) solves one book without a cap and under tighter
caps on the number of noncash holdings. The book holds seven names and the model adds
an eighth, Infrastructure. Each cap is applied to the same prepared problem with
`apply_position_cap`. The default runs Ranked with core OP; `--native` adds Exact and
Kernel with a licensed backend.

```console
python -m examples.execution.position_cap
python -m examples.execution.position_cap --native
python -m examples.execution.position_cap --caps 7 6
```

| Cap | Holdings | Entry | Exit | Annual TE (bp) |
|---|---|---|---|---|
| None | 8 | Infrastructure | none | 30.29 |
| 8 | 8 | Infrastructure | none | 30.29 |
| 7 | 7 | Infrastructure | Small_Cap | 33.58 |
| 6 | 6 | none | Small_Cap | 85.66 |
| 5 | no delivery | | | |
| 3 | not solved, fails the capacity check | | | |

A cap of eight does not bind. Seven makes room for the entry by selling Small_Cap to
zero. Only the cap opens that exit: Small_Cap's corridor runs from 2% to 5%. Six
forces the exit without the entry. Cash rises to 9% instead of buying Infrastructure,
so tracking error more than doubles. Five passes the capacity check,
n − P = 2 ≤ X_m + min(B, X_o) = 3, yet no funded portfolio exists. Any two exits free
at least 13% of NAV, while the remaining ticket and the cash band absorb at most 5%.
Every engine reports no delivery, and a production call would fail closed. Three fails
the check, 4 > 3, so the production functions raise before any solve and the example
skips it. With `--native`, Exact and Kernel deliver the same portfolios as Ranked.

In production set `position_cap` on the policy configuration rather than calling
`apply_position_cap` yourself. `build_execution_target` then also leaves a new model
entry optional instead of adding it to the base. See
[the position cap](../../docs/execution.md#optional-position-cap).

For the next step see the [package guide](../../docs/execution_examples.md),
[prepared problem reference](../../docs/execution_v2.md) and
[Replication bundle for Execution-Constrained Portfolio Rebalancing: Trading Costs and Coordinated Trades](https://doi.org/10.5281/zenodo.24354159) (18 November 2026).
These small worked examples are separate from the paper's benchmark.
