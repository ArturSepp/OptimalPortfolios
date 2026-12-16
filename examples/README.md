# Learn portfolio construction with OptimalPortfolios

Start with a question. **If I cap each fund at 35%, can I still end up with more
than 60% in bonds?** The first walkthrough answers it with six assets. You can
then change the objective, compare trading costs and turn a target into orders.

## Run the first example

Use a checkout of [OptimalPortfolios](https://github.com/ArturSepp/OptimalPortfolios).
Run the commands from the repository root, one level above this folder. The wheel
contains the package and sample data. This repository contains the example scripts.
Follow the [installation guide](../docs/installation.md) to select your interpreter.

```console
python -m pip install -e .
python -m examples.getting_started.core_analytics
```

After installation, this lesson runs offline, prints four sections and
leaves no reports on disk. Start with [the walkthrough](getting_started/core_analytics.py)
to follow each decision. For the shortest working program, see the
[quickstart](getting_started/production_quickstart.py) or its
[notebook](getting_started/production_quickstart.ipynb).

## 1. Read a decision from inputs to risk

The walkthrough uses the same fixed monthly test data as the quickstart. Its
original source attribution is incomplete. Treat the numbers as a teaching example.

| Input | What to supply | What the example does |
|---|---|---|
| Prices | Dates in ascending order, one column per asset | Uses six monthly price series from January 2010. History before March 2015 warms up the risk estimates. |
| Risk | A square covariance matrix with matching row and column labels | Estimates annual covariance each quarter with an exponentially weighted moving average (EWMA) spanning 24 monthly observations. |
| Groups | One asset-class label per position | Adds the three fixed-income weights before applying the 60% limit. |
| Limits | Decimal portfolio weights, so `0.35` means 35% | Invests 100%, disallows shorts and caps each asset at 35%. |
| Benchmark | A weight for every asset | Assigns one sixth to each asset. Tracking error is the estimated annual volatility of returns relative to this portfolio. |
| Signal | One score per asset, known on the decision date | Ranks 12 months of log returns after skipping the latest month. Scores measure relative strength and have no percentage units. |

Read the columns side by side for **30 September 2022**. The figures below are
rounded. Risk is estimated at the decision date.

| Portfolio | Fixed income | Annual volatility | Annual tracking error |
|---|---:|---:|---:|
| Equal weights | 50.00% | 8.87% | 0.00% |
| Min risk | 65.00% | 3.95% | 6.40% |
| Capped | 60.00% | 4.13% | 5.48% |
| Momentum | 34.65% | 9.01% | 2.00% |

**Read Min risk and Capped first.** Global Bonds at 30% and US Treasuries at 35%
both meet the individual limit. Together they reach 65%. With the group cap, the
optimiser transfers five percentage points from Global Bonds to commodities.
Estimated volatility rises slightly while tracking error falls.

**Then read Momentum.** This changes the objective and adds a 2% tracking-error
limit. Commodities have the strongest score and receive 26.93%. A portfolio can
stay close to its benchmark in active risk and still have high total volatility.

**Try one change.** In `allocation_limits`, replace `.60` with `.65` and rerun.
The original minimum-variance solution now fits the group cap. Compare the two
columns before looking at the new cost table.

## 2. Follow targets into a backtest

Only the **Capped** minimum-variance strategy is run through time. The script sends
the same 31 quarterly targets to [QIS](https://github.com/ArturSepp/QuantInvestStrats)
twice. QIS holds units between trades, so weights can drift. A lag of one means the
next price observation, one month here. Ten basis points (bp) costs 0.10% of the
value traded.

Starting from a net asset value (NAV) of 100, the two paths end at **106.6602**
without costs and **106.3752** with costs on 31 December 2022. The difference is
0.2850 NAV units. It includes the effect of the fees on subsequent portfolio value.

```console
python -m examples.backtests.minimal_backtest --sample
python -m examples.solvers.long_short --sample
```

Both use daily synthetic prices, 52 weekly observations as the EWMA span, quarterly
decisions and a one-observation lag. Here that lag is one business day. The
[long-only example](backtests/minimal_backtest.py) maximises diversification with
a 50% cap. The [long-short example](solvers/long_short.py) maximises Sharpe with
individual weights between −25% and +25%. Net exposure sums the signed weights and
can range from −100% to +100%. Gross exposure sums their absolute sizes. Both the
objective and the constraints change, so these two runs illustrate mechanics.

## 3. Choose an objective for one date

```console
python -m examples.solvers.one_date
python -m examples.solvers.minimum_tracking_error --sample
```

[Inspect the inputs](solvers/one_date.py) first. Ten synthetic assets start at
10% each. Three equities, three bonds, two commodities and two alternatives give
group weights of 30%, 30%, 20% and 20%. The second command caps US equity at
3%. Where do the seven percentage points go?

The solution adds European and emerging-market equities, trims Treasuries
and reallocates across other assets. The optimiser uses all the covariances to
minimise tracking error. Gross turnover adds absolute buys and sells, so selling
7% and reinvesting it would already consume 14%. The sample uses about **20.69%**
of portfolio value against a 25% limit, with **0.59%** annual tracking error.

Use `python -m examples.solvers.NAME --sample` with a name below. The first seven
compare final weights against equal weights. The last one shows income and invested
capital. Each script keeps its own constraints. For a comparison that holds the
individual caps fixed, run `python -m examples.backtests.multiasset_saa`.

| Name | What does the solver try to do? | What to inspect |
|---|---|---|
| [`min_variance`](solvers/min_variance.py) | Minimise total variance | Which weights reach 20%? Each group must hold 10–30%. |
| [`minimum_tracking_error`](solvers/minimum_tracking_error.py) | Stay close to the benchmark after a mandatory underweight | Compare the first sale, group totals and gross turnover. |
| [`tracking_error`](solvers/tracking_error.py) | Maximise a momentum score with a 6% tracking-error limit | Compare the 260-business-day signal with the change in each weight. |
| [`max_diversification`](solvers/max_diversification.py) | Maximise weighted standalone volatility divided by portfolio volatility | Compare the starting and final diversification ratios. |
| [`risk_budgeting`](solvers/risk_budgeting.py) | Aim for equal risk contributions | Compare target and achieved risk shares under the group limits. Requires `riskbudget`. |
| [`max_sharpe`](solvers/max_sharpe.py) | Reward estimated return per unit of risk | The inputs are annualised means of weekly log returns with a zero cash rate. |
| [`carra_mixture`](solvers/carra_mixture.py) | Maximise expected utility across three fitted Gaussian components | Inspect probabilities and within-group choices. The model uses monthly log returns. |
| [`target_return`](solvers/target_return.py) | Favour momentum subject to an income floor | Illustrative yields of 2.5–5.5% feed a 4% floor. Inspect yield, invested capital and the 6.5% volatility limit. |

In the Sharpe and mixture samples, four groups each have a 25% ceiling. Full
investment forces each to exactly 25%. The freedom is in the assets within groups.
Where the solver returns an outcome, check acceptance, compliance and the reported
fallback before interpreting the weights.

## 4. Go from capital weights to risk budgets

```console
python -m pip install -e ".[riskbudget]"
python -m examples.backtests.multiasset_saa
python -m examples.backtests.balanced_risk_budgets --sample
```

[Strategic allocation](backtests/multiasset_saa.py) compares three objectives on
the same annual decision dates with a 25% cap per asset. Read the asset-class totals.
[Inverse risk budgeting](backtests/balanced_risk_budgets.py) asks the reverse
question. In the synthetic example, roughly 96% of the risk budget goes to equities
to reproduce an average **55% equity, 35% Treasury, 10% gold** capital mix. The
fit uses the whole sample. The last quarter can differ from the average.

## 5. Turn a target into trades

```console
python -m examples.execution.coordinated_trades
python -m examples.execution.trade_list
```

These [execution examples](execution/README.md) use a separate small portfolio
with explicit current holdings, target weights and trading instructions. See why
a sale and purchase need two tickets, distinguish mandatory from eligible trades,
and compare Exact, Ranked and Kernel. The default examples run offline. The native
comparison requires the `exact` extra and a valid MOSEK licence.

## 6. Follow one ETF from the signal to the executed portfolio

Open [run_local.py](oss_portfolio_pipeline/run_local.py) in PyCharm or run the
module below. The [pipeline guide](oss_portfolio_pipeline/README.md) gives the
FactorModels, FactorLasso and QIS setup. The first run uses synthetic prices and
CLARABEL. It needs no downloads, licence or files on disk beyond the installed code.

```console
python -m examples.oss_portfolio_pipeline.run_local
```

Set `INSPECT_DATE = "2020-02-29"`. Follow EEM from its momentum score to its
benchmark weight, pretrade holdings, target and actual weight. The calendar label
falls on a Saturday. The decision uses Friday's close. Try a one-observation lag
to see the fill move to Monday. The same runner can stop after inputs, fit the
risk model, run a public baseline or generate the full set of reports.

## Find the next example

| Question | Where to go |
|---|---|
| How do I use my own inputs and inspect a solver result? | [Supplied alphas and covariance](docs/completed_output.py) and [solver outcomes](docs/solver_numerics_and_outcomes.py) |
| How do I test my signal or covariance? | [Signal diagnostics](docs/signal_diagnostics_and_profiling.py), [covariance estimators](docs/covariance_estimators.py) and [incomplete histories](docs/incomplete_histories.py) |
| What drives risk and trading costs? | [Risk analytics](docs/portfolio_risk_analytics.py), [constraints](docs/constraints.py) and [turnover](docs/turnover_and_transaction_costs.py) |
| How do I try a larger application? | [Strategic allocation](docs/app_cma_strategic_allocation.py), [multi-asset allocation](docs/app_rosaa_multi_asset_allocation.py) and the [ETF pipeline](oss_portfolio_pipeline/README.md) |
| What else can I run? | [Complete catalogue, dependencies and output paths](../docs/examples_readme.md) |

**Before using live data**, install the `data` extra. The eight one-date scripts
accept `--one-step` for downloaded data. With no flag they run the longer rolling
examples, which can use different signals and limits. The three `--sample` workflows
in sections 2 and 4 also switch to downloaded data without the flag. Live examples
can open charts or write reports, including files under `examples/figures/`.
Use a separate source copy for report generation. The catalogue identifies the
workflows that also need FactorModels, FactorLasso or local inputs.

[Artur Sepp](https://github.com/ArturSepp) · [OptimalPortfolios](../README.md) ·
[Software citation](../CITATION.cff)
