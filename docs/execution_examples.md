---
myst:
  html_meta:
    description: >-
      Run synthetic execution examples: Exact primary with audited Ranked fallback,
      coordinated trades, matched Exact, Ranked and Kernel comparisons with costs,
      and a comparison of position caps.
---

# Execution examples: Exact, Ranked and Kernel

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Software citation: [CITATION.cff](https://github.com/ArturSepp/OptimalPortfolios/blob/main/CITATION.cff).

The [execution tutorial](https://github.com/ArturSepp/OptimalPortfolios/tree/main/examples/execution)
starts with a sale and a purchase. It then follows a compulsory exit from the original
holdings to the final order list. Use it for the complete input dictionary, printed results
and runnable Python. This page connects each example to the OP API and explains how to
interpret comparisons. All six examples run on synthetic data.

These are teaching examples of the methods in
[Replication bundle for Execution-Constrained Portfolio Rebalancing: Trading Costs and Coordinated Trades](https://doi.org/10.5281/zenodo.24354159) (18 November 2026).
The public manuscript and replication bundle preserve the study's original experiments and
software identities. Running these small examples does not reproduce the paper's tables or
establish a performance ranking.

## Setup and commands

Use the repository root as the working directory and follow the
[installation guide](installation.md) for a matching OP environment. The example
scripts live in the source checkout, outside the wheel. Run the six commands in order.

| Example | Question it answers |
|---|---|
| [`coordinated_trades.py`](../examples/execution/coordinated_trades.py) | Why do two trades fit when either one by itself would breach the cash band? |
| [`trade_list.py`](../examples/execution/trade_list.py) | Which orders are compulsory, eligible, blocked or selected? |
| [`portfolio_problem.py`](../examples/execution/portfolio_problem.py) | Which final weights, group exposures and ticket sizes can the solver consider? |
| [`policy.py`](../examples/execution/policy.py) | Did Exact pass its acceptance checks or did Ranked take over? |
| [`compare_methods.py`](../examples/execution/compare_methods.py) | How do searches compare with the same inputs, objective and constraints? |
| [`position_cap.py`](../examples/execution/position_cap.py) | What does a cap on the number of holdings cost, and when can no engine meet it? |

```console
python -m examples.execution.coordinated_trades
python -m examples.execution.trade_list
python -m examples.execution.portfolio_problem
python -m examples.execution.policy
python -m examples.execution.compare_methods
python -m examples.execution.position_cap
```

These commands print tables and write no files. The default comparison runs Ranked
and labels Exact and Kernel **NOT RUN**. The matched policy can use Exact when the
native solver is available. For the three-method comparison, install the `exact` extra
and supply a valid MOSEK licence. The [prepared-input reference](execution_v2.md)
describes the qualified CVXPY adapter.

```console
python -m pip install "optimalportfolios[exact]" "cvxpy==1.9.4"
python -m examples.execution.compare_methods --native
python -m examples.execution.compare_methods --native --tickets 2
python -m examples.execution.compare_methods --native --cost 0.0005
```

The comparison requires direct evidence of an audited native candidate. It reports an
incomplete run if a backend fails or this evidence is absent, even if the initial portfolio
remains feasible. The matched policy also accepts evidence from audited boundary refinement
and can fall back to Ranked.

## From holdings to a complete order list

Use `build_execution_target` with labelled weights, a previous model at each asset's
last eligible rebalance, its calendar permission, product bounds and any hard instructions.
Pass the resulting table, constraints, annual covariance and matched configuration to
`solve_execution_portfolio`. It resolves bounds, prepares one funded problem and applies
the policy. Check both `accepted` and `compliant` before reading orders.

The example holds 4% in an asset leaving the model. Selling it takes cash from 5% to 9%.
A fixed holding, a closed trading date and a requested 1% move below the 2% trade minimum
leave only one discretionary purchase available.

| `max_trades=1` | Sale | Purchase | Final cash | Gross noncash turnover |
|---|---:|---:|---:|---:|
| Total cap | 4% | 0% | 9% | 4% |
| `add_mandatory_trades_to_max_trades=True` | 4% | 4% | 5% | 8% |

Read `trade_candidate` as the lifecycle screen. `compile_states` shows whether a name has
a legal nonzero move within the prepared bounds. Joint cash, group and ticket constraints
can still prevent a purchase. `selected_trade` covers discretionary orders only. Extract
all noncash movements from `executed_trade` using the problem's zero tolerance. Reconcile
them to `mandatory_trade`, the audit counts and the cash leg. The
[integration guide](execution.md#production-policy-and-failures) explains failure handling.

## Supplied inputs and unchanged rules

The seven-name example has six noncash assets and settlement cash. The common starting
portfolio is feasible, so `base` equals `current`; there are no compulsory trades. Prepared
noncash corridors run from current to target, while cash retains its funding band. The containing
hard bounds are supplied separately for the FULL domain; no wrapper infers these corridors. All weights,
hard instrument limits, overlapping group exposures and group bands are supplied explicitly.
The covariance is a synthetic diagonal **annual** covariance. Current weights are the holdings
at execution time, not the previous rebalance's unadjusted targets.

| Rule | Teaching setting |
|---|---|
| Cash bounds | 4.9% to 5.1% NAV |
| Minimum noncash ticket | 2% NAV |
| Nonzero holding floor | 1% NAV |
| Total noncash ticket cap | 3 by default; `--tickets` changes only this cap |
| Mandatory trades and exemptions | None |
| Investment | 100% NAV, long-only |
| Movement and audit tolerance | Unmodified `ExecutionRules` defaults: `1e-8` and `1e-7` |

The independent `audit_execution` checks each delivered portfolio. Cash balances funding and
does not consume a ticket. The ticket cap counts trades, not portfolio holdings; zero movement
does not count as a trade. Printing rounded weights does not round the weights used by the
solver or audit.

The seven-name example starts with a prepared domain. Its builder now lives in
`examples.execution.portfolio_problem`. The trade-list example starts earlier with labelled
holdings. Both have a feasible funded base. If a real base fails the initial audit,
common preparation may require a mixed-integer solver before the fallback policy can run.

## What the methods share and what differs

| Method | Search | How to interpret its result |
|---|---|---|
| Exact | Matched mixed-integer optimisation on the complete CORRIDOR domain | An audited time-limited incumbent need not be optimal; inspect native status and bound consistency |
| Ranked | Bounded trade-support search with joint continuous sizing | Audited heuristic result; no global optimality certificate |
| Kernel | Relaxation-guided, restricted mixed-integer subproblems | Audited heuristic result; subproblem bounds are not full-domain certificates |
| Exact-primary policy | Attempts Exact, then runs Ranked only when primary acceptance fails | An operational fallback policy, not a best-of-two tournament |

All compared methods receive the **same immutable problem**: current/base/target, covariance,
cost coefficients, hard bounds, group rows, ticket cap, floor and audit rules. The comparison
uses CORRIDOR for every method and supplies no cross-method warm starts. Comparing FULL Exact
with CORRIDOR Ranked would also change the policy domain; it would not isolate search quality.

Each method receives the same requested search allowance. Exact uses one native thread and
relative gap `1e-4`; Kernel uses its implemented one-thread/gap policy. For this small teaching
universe, Kernel uses `minimum_kernel=2` and `kernel_per_ticket=1` to expose bucket stages.
Those are explicit example settings, not the library defaults of 24 and 2. The tables print
completed buckets. Preparation and in-progress work can exceed nominal allowances, and timings
from this short sequential run are descriptive, not a controlled speed benchmark.

## Read the comparison

The summary reports the **scored objective**, pure annual tracking error in basis points,
the proportional-cost term, noncash ticket count, gross noncash turnover as a percentage of
NAV, audit outcome and elapsed seconds. Per-asset tables show current, target and execution
weights and signed trades. Risk and objective metrics come from OP's result diagnostics;
the example does not reimplement portfolio risk analytics.

`--cost` supplies the same nonnegative coefficient for every noncash asset, with zero cash
cost. Its units are **annual variance per unit of traded NAV**. The objective is tracking
variance minus twice the weight-score contribution plus twice the proportional-cost
contribution. Here weight scores are absent. Compare objectives within each cost setting.

For the supplied portfolio, a cap of three permits a two-ticket switch. Reducing the cap
to two leaves it available. Return to three tickets and raise the cost coefficient to
0.0005. In the worked run, gross turnover fell from about 12.00% to 9.23% while annual
tracking error rose from 56.57 to 67.70 bp. Each search traded less and accepted a larger
model gap. The cap limits how many names trade. The cost also affects how much to trade.

> **Pitfall.** An audited no-trade portfolio is not evidence of a successful native solve.
> Both native wrappers can retain the valid common starting portfolio. The comparison prints
> native status and candidate evidence separately and fails an incomplete native comparison.
> A passing audit establishes feasibility, not optimality.

In the coordinated-trades example, either one-sided minimum trade would exceed available cash
room. With one ticket, holding is the only feasible action. With two, the sale funds the purchase.
The script checks this funding argument independently and asserts the delivered trade counts
and weights. This illustrates why ticket-by-ticket greedy reasoning can miss feasible switches;
it does not claim that Ranked finds every combination.

## Compare position caps

`position_cap.py` applies `apply_position_cap` to one prepared book for each cap, as
the production functions do after common preparation. It reports holdings, the names
entered and exited, tickets and annual tracking error for each cap and engine, then
the final weights side by side. Seven holdings and a model entry give these results.

| Cap | Holdings | Entry | Exit | Annual TE (bp) |
|---|---|---|---|---|
| None | 8 | Infrastructure | none | 30.29 |
| 8 | 8 | Infrastructure | none | 30.29 |
| 7 | 7 | Infrastructure | Small_Cap | 33.58 |
| 6 | 6 | none | Small_Cap | 85.66 |
| 5 | no delivery | | | |
| 3 | not solved, fails the capacity check | | | |

Before each solve the example restates the production capacity check: with `n`
holdings, cap `P`, `B` optional tickets and `X_m` and `X_o` held names with a zero
state, a cap is unreachable when `n - P > X_m + min(B, X_o)`. The check is necessary,
not sufficient. Cap five passes it, but funding excludes every portfolio, so each
engine reports no delivery. A run with `--native` requires native evidence for each
Exact and Kernel result. A native solve that ran and found nothing counts as complete,
and a backend failure does not.

## Further reading

- [Execution integration](execution.md): production policy, preparation and consumer inputs.
- [Prepared-input numerical reference](execution_v2.md): domain, objective and native backend.
- [Examples and recipes](examples_readme.md): all example tasks and execution lanes.
- [Replication bundle for Execution-Constrained Portfolio Rebalancing: Trading Costs and Coordinated Trades](https://doi.org/10.5281/zenodo.24354159) (18 November 2026).
