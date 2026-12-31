## Python environment (mandatory)

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\OptimalPortfolios312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\OptimalPortfolios312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\OptimalPortfolios312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\OptimalPortfolios312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\OptimalPortfolios312\Scripts\python.exe`.
- Run standard portfolio tasks through
  `& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify`.
  Use `-Task check` or `-Task test` for a narrower run. The launcher selects this repository's
  external interpreter and routes generated state to C:.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\OptimalPortfolios312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\OptimalPortfoliosCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

# AGENTS.md

## Stage-5 supplied-input boundary (2026-10-18)

The authorised clean migration supersedes older factor-dependency statements below.
OP depends on QIS; it must not import FM or FL in library code, including lazy
imports. Factor aliases and the risk-labelling shim are removed. Results consume
optional QIS RiskModel/covariance and prepared tables. Opportunity solvers consume
prepared arrays; statistical inference and cluster extraction/pooling belong to FM/FL.
The upstream distribution/import is `factormodels` (FactorModels, FM); its existing
private GitHub repository is `ArturSepp/FactorModels`; its verification access configuration retains its names.
The existing external OP environment remains a frozen historical cohort: do not
upgrade it. Build source exports and clean base/composed environments outside OneDrive.
Composed tests use the `factor_integration` marker and import upstream packages inside
test bodies, so the full base wheel suite collects without either package. Run the
separate composed wheel suite without skips. No OP factor extra or compatibility API.

## L3 optional risk-budgeting backend (2026-10-19)

The unreleased 8.0.0 development series installs quadprog only through `[riskbudget]`.
Keep it guarded inside the projection function: ordinary imports and base optimisation
must work without it, and missing-backend errors must propagate through public wrappers.
Do not replace the algorithm or change numerical tolerances. Mark only tests that execute
the backend with `riskbudget`; validation and missing-extra tests remain base tests.
`OP_REQUIRE_RISKBUDGET=1` makes a missing extra fail the dedicated source/wheel lane.
The primary coverage gate combines base and installed-extra runs at the existing 100% floor.
Base CI now includes Windows/Python 3.14; the optional backend is checked separately on 3.12.
Use fresh external source/installed environments and preserve the historical owning cohort.

Guidance for AI coding agents working in the **OptimalPortfolios** repository.

## Project overview

`optimalportfolios` implements the production pipeline for multi-asset portfolio construction and backtesting: alpha signals -> covariance estimation (EWMA or the HCGL factor model from `factorlasso`) -> constrained optimisation (risk budgeting, maximum diversification, maximum Sharpe, alpha over tracking error, and others) -> rolling backtest and reporting through `qis`.

It is the reference implementation of the ROSAA framework published in *The Journal of Portfolio Management* (Sepp, Ossa and Kastenholz, 2026). Distribution and import name `optimalportfolios`. Licensed MIT (`LICENSE.txt`).

## Ecosystem position

This package is one of ten public Python libraries maintained at
[github.com/ArturSepp](https://github.com/ArturSepp). Check the owning package before
adding a capability or copying code between repositories.

| Package | Repository | Purpose |
|---|---|---|
| `qis` | QuantInvestStrats | performance analytics, backtesting, and factsheet reporting |
| `optimalportfolios` | OptimalPortfolios | portfolio construction and rolling backtesting |
| `factorlasso` | FactorLasso | sparse factor-model estimation |
| `bbg-fetch` | BloombergFetch | Bloomberg data in pandas DataFrames |
| `stochvolmodels` | StochVolModels | stochastic-volatility pricing and calibration |
| `trendfollowing` | TrendFollowingSystems | closed-form trend-following analytics |
| `privateassets` | PrivateAssets | multi-factor PME for private assets |
| `goal-based-allocation` | GoalBasedAllocation | goal-based allocation under regime-switching jump-diffusions |
| `vanilla-option-pricers` | VanillaOptionPricers | Numba-vectorised BSM and Bachelier pricing |
| `option-chain-analytics` | OptionChainAnalytics | point-in-time option-chain data and queries |

Core dependency edges: `optimalportfolios` consumes `qis` and `factorlasso`;
`trendfollowing` and `privateassets` consume `qis`; `stochvolmodels` consumes
`vanilla-option-pricers`; `option-chain-analytics` consumes `qis` and
`vanilla-option-pricers`. The remaining packages have no core stack dependencies.

Optional edges: PrivateAssets' `factors` extra adds `factorlasso`; StochVolModels'
`research` extra adds `qis` and `option-chain-analytics`; OCA's `bloomberg` and `all`
extras add `bbg-fetch`. Core imports must work without optional dependencies.
OCA never imports StochVolModels or the private SigmaStrats consumer. Exact
maintainer-tool exceptions are recorded in `.github/stack-policy.json`; they do
not authorise adding those dependencies to core or importing them at package root.

## Repository layout

```
src/optimalportfolios/
  alphas/            alpha signal construction
  covar_estimation/  covariance estimators (EWMA, factor/HCGL via factorlasso)
  optimization/      optimisers, constraints, solvers
  universe/          instrument universes
  reports/           reporting built on qis
  tests/             cross-cutting tests and their offline data fixtures
  utils/, docs/, config.py, local_path.py, settings.yaml
examples/            repository-only examples (excluded from distributions)
projects/            untracked working papers and research projects; never staged
papers/              manuscripts with a venue and their replication code (excluded from ruff)
```

`src/optimalportfolios/covar_estimation/risk_labelling.py` is a deprecated compatibility shim for
the canonical `factorlasso.diagnostics` module; keep rosaa imports working, but add lineage
features and tests in FactorLasso.

Tests live inside the source package as `src/optimalportfolios/<subpackage>/tests/*_test.py`; there is no top-level `tests/` directory. The wheel includes these test packages and their fixture under `optimalportfolios/tests/data/`, so `pytest --pyargs optimalportfolios` is the supported post-install check — and is enforced by the `wheel` job in `ci.yml` on every pull request, so it cannot rot into a claim the artifact no longer supports. That job is also the justification for the nested layout: it is what turns shipped tests into a check that the built wheel is complete. The shipped `conftest.py` defaults `MPLBACKEND` to the non-interactive `Agg` backend while preserving an explicitly selected backend. Component development runners live beside their owning code in `src/optimalportfolios/**/run_local/*_run.py`. Each exposes `Locals` and `run_local(local=...)`; pytest ignores them and package discovery excludes them from built distributions. Shared development-only data helpers live in `optimalportfolios.run_local.data`. The `examples/` tree remains repository-only and is reserved for larger analytical workflows; its three `*_local.py` files are broader examples with local-data preconditions, not component runners.

Every package pytest module ends in `_test.py`, collects at least one test, and has no executable `__main__` runner; `test_module_layout_test.py` enforces that contract. Pytest also retains `test_*.py` discovery for the explicitly invoked, out-of-scope paper replication suites, but that leading form is not allowed below `src/optimalportfolios`. The only non-test Python modules below a package `tests/` directory are the two exact shared fixture helpers. Keep the three execution contracts separate: automated package checks use the nearest `tests/<subject>_test.py`; component development uses the nearest `run_local/<subject>_run.py`; broader user workflows belong in `examples/`. Never import `run_local` from production modules or public `__init__.py` files. The wheel archive check rejects development runners, and the examples classifier excludes its local-data examples from both unattended lanes.

## Commands

```bash
uv sync --locked --group test                            # editable install, versions from uv.lock
uv run --no-sync pytest                                  # run the test suite (1493 tests, ~5 min)
uv run --no-sync pytest src/optimalportfolios/optimization/constraints/tests/constraints_test.py -v
uv run --only-group lint ruff check src/optimalportfolios/  # lint (papers/ is excluded)
uv run --only-group lint interrogate                     # docstring coverage, must stay at 100%
uv run --only-group lint deptry src                      # declared dependencies against imports
```

The test dependencies live in the PEP 735 `test` dependency group. Every push and pull-request CI
cell uses `uv sync --locked --group test`, so a commit is judged against the reviewed lockfile.
The same full matrix runs daily with `uv sync --group test --upgrade` in the explicitly named
dependency-compatibility run, so current compatible releases are still exercised without making
an unrelated commit the apparent cause of upstream drift. The lint tools are deliberately
**not** in the `test` group: they are declared once in the `lint`
dependency-group, which is where the workflow takes its versions from too, so a local `ruff` and
CI's `ruff` cannot disagree about the same file. `--only-group` installs that group alone, without
the project or the compiled scientific stack.

The four tools that decide whether a change may land are pinned **exactly**, not to a series:
`ruff==0.16.2`, `interrogate==1.7.0` and `deptry==0.25.1` in the `lint` group, `pip-audit==2.10.1`
in the `audit` group. A range does not make a verdict reproducible — `ruff~=0.16.0` admits any
0.16.x, and a ruff patch release may add or fix a rule, so unchanged source could pass today and
fail tomorrow with nothing here having moved. Exact pins make a verdict change a reviewed commit
rather than an upstream event; bumping one is a deliberate PR (raise the version, `uv lock`, fix
what the new release reports). Note what this does *not* fix: `pip-audit`'s advisory database is
remote and updates continuously, so the audit's answer is expected to change on its own — that is
the point of running it daily. The pin fixes the scanner, not the verdict.

CVXPY and MOSEK carry a second contract. The native Exact adapter reads CVXPY's canonical MOSEK
interface, so it runs only on the releases in `QUALIFIED_CVXPY` and `QUALIFIED_MOSEK_API` in
`execution/exact_execution.py`; on any other, Exact and Kernel report `solver_error` and the policy
falls back to Ranked. CI has no MOSEK licence, so those tests skip, and the only CI signal is
`.github/scripts/check_native_solver_lock.py` in the Static workflow, which fails a pull request
whose `uv.lock` pins another release. A Dependabot update of either is therefore a qualification:
compare the native MOSEK tasks and inverse maps with a qualified release and run the execution
tests with MOSEK before widening the constants.

*Note: Terminal execution should be compatible with Windows PowerShell within PyCharm.*

Optional extras: `riskbudget`, `exact`, `data`, `reports`, `docs`; contributor tests use the PEP 735 `test` dependency group. The runtime integration extras are `data` and `reports`, while `docs` is a contributor toolchain. A convenience `jupyter` extra was removed because the package imports none of its dependencies; the repository-only Colab quickstart uses the hosted runtime and is mechanically checked against the Python example. The package requires Python 3.11.5 or later. `ci.yml` runs 3.11 – 3.14 with the `test` group, which must be green: no test may need data, network or a Bloomberg terminal. It runs on `ubuntu-latest`, `windows-latest` and `macos-latest`, including Windows/Python 3.14 for the base package, so a fix that only holds on POSIX paths or POSIX line endings fails the matrix. CI installs with `uv`, which supplies the interpreter as well, so there is no `setup-python` step; `.python-version` is gitignored, so every job states its Python version explicitly rather than inheriting one from the tree. Pinning lives in `uv.lock` and nowhere else — `constraints.txt` is gone, and the release step that regenerated it is now `uv lock`. All twelve push and pull-request cells sync `--locked`, which also fails if `uv.lock` has drifted from `pyproject.toml`, so a dependency edit cannot land without a re-lock and an upstream release cannot make an unrelated commit fail. The workflow also runs daily with `--upgrade` on the same matrix; that scheduled run is named `Dependency compatibility (live resolution)` and keeps the matrix honest about what a user installing today actually gets. There is no separate `core-install` job: the `test` group is only pytest and pytest-cov over the core tree, so the twelve test cells already run that suite without optional extras. On Python 3.12, all three operating systems additionally ask the import system to prove that every `banned-module-level-imports` name is absent; this preserves the platform-specific dependency guarantee without running the complete suite twice.

A separate job, `wheel`, is the only thing in the repository that tests the **built artifact** rather than the editable installation from `src/`. The src layout prevents the repository root from directly shadowing an installed package, but an editable install still does not prove that package discovery or package-data declarations produce a complete wheel. The job builds the source distribution and then the wheel from that archive, asserts it still carries its test modules and the offline fixture, installs it into a clean environment with **no extras**, and runs `pytest --pyargs optimalportfolios` from `$RUNNER_TEMP` outside the checkout. Push and pull-request runs export the locked core plus the test group and install the wheel with `--no-deps`; the daily dependency-compatibility run performs a fresh wheel-plus-pytest resolution. This is what makes shipping the tests inside the wheel load-bearing rather than incidental while keeping change validation deterministic. It is the same command the post-install note below documents for users. The job runs on one runner and one interpreter: a `py3-none-any` wheel's contents do not vary by platform, and platform behaviour is already covered twelve ways. Like `static.yml` it carries no job-level `if`, for the same reason — a skipped job reports success. It also catches the module-level-optional-import trap from the consumer's side: such an import breaks collection, which ruff's TID253 gate and the absence assertion both check in the source but neither checks in an installed environment.

Five further workflows gate the repository without installing it as a dependency of the test matrix. `static.yml` holds the source-only gates — the three ruff stack invariants, `interrogate` docstring coverage at 100%, and `deptry`'s check of declared dependencies against imports, configured with a reason per ignore in `[tool.deptry]` — and runs unconditionally on every pull request, plus on pushes to branches in this repository. The fork guard sits on the push trigger, not on the job: GitHub reports a conditionally skipped job as *successful*, so a job-level `if` would let the PR check go green without ruff or interrogate ever running. `audit.yml` runs daily, plus on pushes and PRs touching `pyproject.toml` or `uv.lock`, and holds the checks whose answers depend on the outside world rather than on the source. It runs `pip-audit` over two different trees. First `uv pip compile --all-extras`, rather than a bare `pip-audit .`, because that form covers only the core dependencies and silently omits every extra — including the user-facing `data` and `reports` ones, and the `docs` toolchain. State that contract narrowly: it audits **one** resolution — the newest tree resolvable today, on Linux, for CPython 3.12 — not every version the open-ended floors permit, and not what Windows, macOS or another interpreter would resolve to. Second, `uv export --locked --all-extras`, which audits the exact pinned set `uv sync --locked` installs; a pin can sit on a vulnerable version long after the floor would resolve past it, and that is invisible to the first. This second tree is why `uv.lock` is a path trigger — without it the trigger would name an input no step consumed. The workflow also resolves fresh core and test-group trees and fails if either contains one of the banned optional modules. This complements, rather than replaces, `ci.yml`: scheduled CI executes the full live-resolution matrix, while the audit checks advisories, extras, and dependency leaks without running package tests. `docs.yml` builds the Sphinx site with warnings as errors and checks external links. Run `interrogate` from the repository root — the `papers/` exclusion in `[tool.interrogate]` is resolved against the working directory.

`replication.yml` is the narrow offline exception to the general `papers/` exclusion. It runs the
offline crypto replication suite on one Ubuntu/Python 3.12 cell for every push and
pull request. It verifies synthetic/offline replication contracts. Shared CMA inputs and their
tests are local and ignored. Other paper scripts remain manual because their
data, network, or output preconditions cannot be supplied by an unattended runner.

`examples.yml` executes the example scripts, which nothing else does: `examples/` is excluded from wheels, dropped by `[tool.coverage.run] omit`, and never collected by pytest, so an example can call an API that no longer exists and stay broken indefinitely. Ruff does not close the gap either — the rot these attract is attribute-level, not name-level. The workflow was added after `LassoModelType.GROUP_LASSO_CLUSTERS` was found broken in two examples, a shipped docstring and three documents; an enum member that was renamed upstream is still a valid attribute access to a linter.

It has two lanes, and the split is **derived rather than listed**: `.github/scripts/run_examples.py` walks each unattended example's intra-`examples` import closure and calls it network-bound if `yfinance` is reachable at all. Of 26 unattended examples, 19 are network-bound — 6 import it directly and the other 13 reach it through `examples/data/universe.py`, whose `fetch_benchmark_universe_data()` downloads 15 tickers back to 2003. The **offline** lane runs the other 7 on all three runners and gates pull requests; it syncs the *core* environment, so it shows the examples work for someone who ran a plain `pip install optimalportfolios`. The **network** lane runs the 19 on a daily schedule only, `continue-on-error`, with a step-summary report — gating a PR on dozens of live Yahoo downloads would fail on Yahoo's availability far more often than on the diff. Files named `*_local.py` are excluded from both lanes because their local-data or interactive preconditions cannot be met on a runner. The script fails on an empty lane, so a classification bug cannot report success by running nothing.

That `network` job carries a job-level `if`, which `static.yml` deliberately does not. The distinction matters: a skipped job reports *success*, so a guard is only ever safe on a job that must never gate. That one qualifies twice — excluded from the PR path by the condition, and `continue-on-error` on top. Do not add it to branch protection.

Line coverage is **100.00%** on the 1479-test test-group suite, and the ubuntu/3.12 matrix entry gates
`pytest --cov=optimalportfolios` at `fail_under = 100`. This is no longer a ratchet: at 100% an
uncovered line is always something the change under review introduced, which is the same argument
the 100% `interrogate` bar rests on. Lowering the floor requires a dated `CHANGELOG.md` note.
Eight lines carry `# pragma: no cover`, each with a comment at the site naming why — two defensive
raises in `risk_budgeting_solver.py` that only a pinned solver pathology would reach; three
branches that are dead as written (`risk_budgeting.py` seeds from a literal `True`,
`factor_covar_estimator.py` guards a schedule that `include_end_date=True` already guarantees, and
`alphas/signals/utils.py` filters a group that was already filtered); and three that are reachable
only from an environment this cell is not — `__init__.py`'s `PackageNotFoundError` fallback wants
an uninstalled source tree, and `conftest.py`'s `_find_root` miss and the `root` fixture's skip
want an installed wheel with no checkout around it, which is the `wheel` job's path and measures
no coverage. Adding a ninth is a reviewable decision; it is not the way to make a red run green.
Reconciling that count against the tool needs two facts: the eight pragmas suppress ten *statement*
lines, two of them sitting on multi-line statements, and `coverage json` reports fourteen excluded
lines because it also excludes, with no pragma present, the `...` bodies of the two abstract
methods in `covar_estimation/covar_estimator.py`.
The measured scope is not the whole package: `[tool.coverage.run] omit` drops `reports/` alongside
`tests/`, `examples/` and `papers/`, because the reporting layer renders through `qis` and `pybloqs`
and is reviewed by eye rather than by assertion. Put anything with a numerical contract outside
`reports/`, where it is measured. Measure with `uv sync --locked --group test`.

The `test` group is pytest and pytest-cov, and nothing else. The former `dev` extra also carried `networkx` and
`optimalportfolios[data]`; neither enabled a single test — collection is 1479 either way. The
`data` extra was there for the **examples**, not the suite: no test imports yfinance, and the
eleven files that do all live under root-level `examples/`, which is excluded from distributions
and never collected. `networkx` was orphaned when the risk-lineage analytics moved to FactorLasso
and has no reference left in this repository. To run the examples, install what they need:
`uv sync --group test --extra data`, or install `[all]`.

## Conventions

- Test files are named `*_test.py` and live in a `tests/` directory inside the subpackage under test.
- Line length 100 (`ruff`, rules `E`, `F`, `W`); `papers/` is excluded from linting on purpose. `I` is deliberately not selected anywhere in the stack: imports group the scientific stack before project packages, which isort's ordering contradicts.
- **Ruff is configured in `[tool.ruff]` in `pyproject.toml`**, alongside pytest, coverage and interrogate. `pyproject.toml` is the stack's single configuration home; do not add a `ruff.toml`, which Ruff would read in preference and silently shadow this config.
- **Four rule sets are enforced by ruff rather than written down**: the three stack invariants below and the whole `F` family. All are green on the package, so a finding is always something you just introduced. `E`/`W` stay ungated because of the 216 `E501` line-length findings in the older modules:
  - `TID251` fails an import of `trendfollowing`, `privateassets`, `stochvolmodels`, `goal_based_allocation` or `vanilla_option_pricers`. This package depends on `qis` and `factorlasso` and on nothing else in the stack; subject packages never import each other. `qis` and `factorlasso` are of course not banned — they are declared dependencies, and importing them is the point.
  - `TID253` fails a **module-level** import of an optional extra (`yfinance`, `pandas_datareader`, `pybloqs`, `plotly`, `pyarrow`, `psycopg2`, `sqlalchemy`); the same import inside a function passes, which is the pattern the collection note above requires. `examples/**` and `src/optimalportfolios/reports/portfolio_result_pybloqs.py` are named in `per-file-ignores` — add to that list only for a module `src/optimalportfolios/__init__.py` cannot reach.
  - `ICN` pins `import numpy as np` and `import pandas as pd`. Ruff's default alias map is replaced rather than extended, so `matplotlib` stays free to be both `mpl` and `plt`.
- **Every module, class, method and function carries a docstring.** `interrogate` is configured in `pyproject.toml` with `fail-under = 100` and, like ruff, excludes `papers/`. The bar is 100% rather than a partial target for the same reason the invariants above are lint: at 100% a miss is always something you just introduced. Nested closures and one-line properties count too — a short single line stating what the thing returns is enough; reserve the `Args:`/`Returns:` block for public entry points.
- **README code blocks are executed, so the fences are an interface.** `src/optimalportfolios/tests/readme_test.py` joins every non-skipped ` ```python ` block into one script with an explicit newline between blocks, runs it in a subprocess under a 300s timeout, and diffs stdout against every ` ```result ` block joined the same way. It fails closed on an empty parse: no executable block, or no result block, is an error rather than a vacuous `"" == ""` pass, so renaming or `+SKIP`-ing the fences cannot silently retire the gate. The newline join (rather than `"".join`) keeps a fence body that lacks a trailing newline from splicing onto the next block, and the timeout means a quick-start that hangs fails this test instead of holding the job open to its outer limit. Two consequences: a new ` ```result ` fence anywhere in `README.md` joins that single expected output and will fail the test unless the executed script also prints it, and a new ` ```python ` fence is executed by default — mark an illustrative one `` ```python +SKIP ``, which is what the other twelve blocks carry because they reference names defined nowhere, restate a dataclass, or fetch from the network. Print structural facts (schedule length, long-only, fully-invested), never weights: a solver-backend update moves an allocation by 1e-9 and would make the block flaky across the fourteen matrix cells. The skip that keeps `ci.yml`'s `wheel` job green is at the *checkout* level rather than the file level: `conftest.py`'s `root` fixture finds no `pyproject.toml` outside a checkout — neither it nor the root `README.md` is wheel content — and skips before a README is ever requested. Once a checkout has been found the README must be there, and its absence asserts rather than skips: a checkout carrying a `pyproject.toml` but no `README.md` is a broken documentation contract, not a case this harness has nothing to say about.
- **Docstring `>>>` examples are executed too.** `src/optimalportfolios/tests/doctest_test.py` imports every module under `src/` and runs `doctest.testmod` with `ELLIPSIS | NORMALIZE_WHITESPACE`, so a `>>>` line is a test, not decoration. Before this existed, 10 of the package's 13 examples raised `NameError` on a `prices` panel or `time_period` the prose described but the docstring never built; there are now 70 passing doctests. This gate also fails closed in two ways worth knowing before you touch it: an `ImportError` from any module fails the test unless that module is named in `OPTIONAL_EXTRA_MODULES` with its reason (only `reports/portfolio_result_pybloqs.py` is, for the module-level `pybloqs` import a test-group install cannot satisfy), so a newly broken first-party module cannot drop out of the run behind a warning; and zero discovered doctests is a failure, not a skip. Adding an allowlist entry means accepting that the module's `>>>` examples never run on a core install — prefer a function-level import. Three rules keep the examples themselves honest:
  - **Build what the example uses.** A `>>>` block gets its own synthetic inputs — a closed-form price path (`np.exp(0.0004 * np.arange(260))`), not the offline fixture and never an undefined name. Anything genuinely unrunnable — file I/O, or the ~4s factorlasso HCGL fit in `factor_covar_estimator.py` — is marked `# doctest: +SKIP` **with the reason stated in the docstring**, not left to fail.
  - **Assert structure, not floats.** `.tolist()` and `.columns.tolist()` rather than a bare Series, because a pandas repr change would break the expected block; `float(...)` around any scalar, because NumPy 2 reprs it as `np.float64(1.4)` and NumPy 1 as `1.4`. Prefer shapes, column lists, symmetry and exact decimals over mantissa-length numbers.
  - **Document the contract, not the happy path.** The examples worth writing are the ones a reader would otherwise take on faith: that `round_weights_to_pct` sums to exactly 100, that `apply_drift_to_weights_0` is a true passthrough on every failure gate, that `filter_covar_and_vectors_for_nans` *clamps* a cash-like variance but *drops* a NaN one.
- Optimisation problems are expressed with `cvxpy`; `quadprog` is used where a dedicated QP solver is faster. Do not introduce a third optimisation backend.
- Enums and dataclasses carry configuration (optimiser type, constraint sets, estimation settings) — extend the existing enum rather than passing raw strings.
- Time series are pandas objects with a `DatetimeIndex`; the backtest layer is NaN-aware by design, so preserve NaN handling when refactoring.
- Reporting and plotting go through `qis`; do not add a parallel plotting layer here.

## Implementation Directives

- **Preserve Core Logic:** Maintain the existing optimiser defaults, constraint semantics, and rebalancing conventions, as published results heavily depend on them.
- **Respect Linting Exclusions:** `papers/` stays excluded from blanket lint cleanup. Authorised structural maintenance may move files and update paths/tests, while preserving published algorithms, input bytes, numerical baselines and entry-point behaviour.
- **Ensure Offline Execution:** Ensure all examples run on free data. Never add a hard dependency on Bloomberg data.
- **Maintain Clean Commits:** Exclude backtest outputs, factsheets, and generated figures except the explicitly allowlisted, reviewed documentation previews and approved paper assets described below.

## Documentation and analytical exhibits

- Follow the [shared OSS documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md)
  for common article structure, linked Artur Sepp authorship, evidenced First recorded dates,
  portable Markdown math, citations, and review requirements.
- Follow [the OP supplement](docs/documentation_standard.md) for package-specific analytical
  contracts, figure generation/publication, and validation commands. Methodology articles use
  `Implementation in optimalportfolios`; utility pages use the shared shorter form.
  Retain ordinary project and `CITATION.cff` links in every human-authored page.
- Cite qis and factorlasso where their calculations are used. Preserve ownership: portfolio
  construction here, generic factor estimation in factorlasso, analytics/reporting in qis.
  The public constraints contract remains in `docs/constraints.md`.
- Preserve numerical meaning, units, conventions, examples, source basenames and old anchors.
  Apply the shared math and viewer-review rules to revised articles; `check_docs.py` also
  rejects the inline-math forms that GitHub renders wrongly (see the OP supplement). Write no
  version stamps in pages: the footer of every built page names the versions of its build.
- Register pages and adoption status in `tools/docs_inventory.json`. Run `python tools/check_docs.py`
  with the prescribed interpreter; `--files <paths>` checks a revision batch and `--all` requires
  complete migration. Keep pending legacy pages explicit and API/autosummary sources separate.
  The inventory also assigns every public object (`symbols`, `external_symbols` for re-exports)
  and every field of the mapped configuration dataclasses (`parameters`) to one page, lists
  `planned` pages and the public `papers` ledger; a new export or dataclass field needs an owner
  or the checker fails. `docs/conf.py` generates the API page body from it at build time.
- Build from a C-local source export using the existing setup/launcher. Autosummary writes
  source files, so redirecting only build output is insufficient. No new setup wrapper is needed.
- Generate analytics C-locally. The generated-output exception covers the six registered
  README previews under `examples/figures/` and their shared `analytics_manifest.json`,
  after the implemented registry/publisher validates the complete visually reviewed bundle, and
  the teaching exhibits registered in `tools/docs_analytics/teaching.json` under `docs/images/`
  with their `analytics_manifest.json`, published by `tools.docs_analytics.teaching`.
  Follow the OP supplement's generation, validation, publication, and verification procedure.
  Full factsheets, PDFs, downloads and temporary output remain excluded.
- Preserve executable README and quickstart/notebook contracts, frozen fixtures, seeds,
  public re-exports and numerical behavior. Record validation and pending checks under `agents/`.

## Paper workspaces

Follow `$oss-quant-stack` A7 for the distinction between manuscripts with a venue
and work in `projects/`, and for the boundary between repository and workspace tests.

- Follow [papers/AGENTS.md](papers/AGENTS.md) for the six-section layout, publication
  defaults, approved manuscript files, replication inputs, and checks.
- This OP-specific exception overrides the root-only agent-artifact default in the
  generated shared core below: paper-specific roadmaps and working records belong
  in `papers/<paper_id>/agents/`; repository-wide work stays in root `agents/`.
  Both locations are ignored. Never broaden this exception to other paper folders.
- Whole-workspace exclusions remain in force. This layout migration grants no new
  manuscript, presentation, licensed-data or replication publication permission.
- Before committing, run `python .github/scripts/check_paper_policy.py` against the
  staged index. Use `--worktree` to preview unstaged changes. The check also runs in CI.

## Temporary workspace hygiene

- Do not create `tmp/`, `.pytest*`, `.codex*`, cache, build, analysis, or run directories anywhere
  in this OneDrive checkout. The existing ignored `tmp/` tree is legacy cleanup material, not an
  approved workspace for new tasks.
- Run standard checks through `Invoke-Repo.ps1`. Before any manual Python, pytest, Ruff, mypy,
  coverage, build, or analysis command, dot-source `Enter-AgentRepo.ps1` as required below. The
  helper assigns `$env:AGENT_LOCAL_ROOT` and routes pytest's cache and temporary state to C:.
- Put task-specific scratch below `$env:AGENT_LOCAL_ROOT\tmp\<task-id>` and generated analyses,
  builds, outputs, and runs in the corresponding C-local directories created by the helper. Never
  fall back to a repository-relative path when that environment variable is unavailable; run the
  helper first.
- Copy back only intentional durable deliverables. Agent roadmaps and working records remain in
  the ignored root `agents/` or paper-specific `papers/<paper_id>/agents/` directory under the OP artifact policy.

<!-- ===== SHARED AGENT CORE (consumer variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Centred EW variance from agent core v1.9.
     Last synced 2026-12-30, agent core v1.8; scoped OptimalPortfolios amendment -->

## Domain invariants

Not inferable from any single file, and the source of numerically wrong code that runs clean:

- **EW variances follow one convention.** Centre on the weighted mean at the estimation
  date, normalise the weights by their actual sum and divide the weighted sum of squares
  by `W - Q / W`. The rule covers a variance, a covariance and the residual variance that
  enters a covariance `B F B' + D` built with the same fitted loadings: the loadings
  already carry the noise that the fit absorbed, so a deduction for fitted slopes counts
  it twice. A divisor `W - h` with the weighted hat trace, or an effective-dof divisor,
  estimates the error variance for standard errors and GLS weights only. The centred
  estimate equals `pandas.ewm().var()` and `.cov()`. Subtracting `qis.compute_ewm(x)` from
  `x` and then taking a second moment understates a variance by `(N-1)^2 / (N (N+1))` and
  is not used. Betas and correlations do not depend on the level.
- For demeaned EW estimates in QIS use `qis.compute_ewm_covar_tensor` or
  `qis.compute_ewm_vol` with `mean_adj_type=qis.MeanAdjType.EWMA`, or
  `qis.estimate_rolling_ewma_covar(demean=True)`.
- **No look-ahead, anywhere in a backtest path.** A weight decided at *t* is applied over
  *[t, t+1]*. Estimation is point-in-time: `MeanAdjType.INSAMPLE` subtracts a full-sample mean
  and is therefore forward-looking — correct for a descriptive exhibit, wrong inside a backtest.
- **Return convention is stated, never implied** — `qis.to_returns(..., is_log_returns=...)`.
  Annualisation follows from the frequency; never silently switch convention, frequency, or
  annualisation factor.
- **Sharpe has three explicitly labelled conventions** in `qis`; excess variants need
  `PerfParams.rates_data`. State which one a number uses.
- **`qis.BootstrapType.STATIONARY` wraps circularly from qis 5.1.0.** Any result resampled under
  an earlier version does not reproduce.
- One convention per concept across the stack. If two packages disagree, that is a bug to
  report, not a difference to accommodate.

## Use the stack before you write it

This package consumes `qis` (analytics, backtesting, reporting) and `factorlasso` (factor
covariance). Reimplementing a capability they export is a defect, not a convenience.
Triggers — stop and check the export list before writing: backtest, rebalance, turnover,
drawdown, Sharpe, volatility target, bootstrap, resample, unsmooth, covariance, correlation,
regime, hedge ratio, factsheet, tracking error, realised tracking error, information ratio,
benchmark beta, marginal contribution, risk contribution.

- **The hard stop:** a `for` loop over dates accumulating a position, a weight or a P&L is
  `qis.backtest_model_portfolio`. The hand-rolled version gets drift adjustment wrong — `qis`
  holds *units* between rebalancings, not weights.
- **Never hand-roll `d' Σ d`, a beta ratio, or a TE decomposition.** Ex-ante tracking error,
  factor exposures, benchmark beta and marginal TE come from `qis.RiskModel`, built from
  covariance-estimation output via `optimalportfolios.build_risk_model` (a plain
  `{date: covar}` dict gives a covariance-only model); realised ex-post TE is
  `qis.compute_ewma_realised_tracking_error` (EWMA series), and whole-sample TE/IR scalars are
  `qis.compute_te_ir_errors`.
- **Never invent a symbol.** Set `$py` to the repository’s Python executable.
  This package has no root `__all__`. The command below prints the path to `__init__.py`.
  Follow its re-exports to check a name. If the package adds `__all__`, the command lists it.
  `& $py -c "import optimalportfolios as p; print(getattr(p, '__all__', p.__file__))"`
  For QIS, use `& $py -c "import qis; print(qis.__all__)"`.
  `qis.api.CORE_API` documents the core subset. Check keywords with `help(qis.<symbol>)`.
  Report missing symbols before writing code that depends on them.
- **If you genuinely must reimplement**, name the rejected stack symbol and why, in a comment on
  the line above the definition — that turns a silent divergence into a reviewable decision.
- Never introduce `quantstats`, `pyfolio`, `empyrical`, `ffn`, `bt`, or an ad-hoc statistics
  layer.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean: estimation windows, weight normalisation, annualisation, constraint construction,
  anything resampled. Verify against a reference computed a different way, and say which.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->

The JOSS alignment execution contract is `agents/ROADMAP_JOSS_ALIGNMENT.md`.

## Replication contract

`papers/` reproduces results from the published papers. If a change alters optimiser behaviour, covariance estimation, or backtest mechanics, re-run the relevant scripts in `papers/` and confirm the outputs still match the published tables before proposing the change.

## Release checklist

A release touches three version locations. All three must agree, and `src/optimalportfolios/tests/version_metadata_test.py` fails when they do not:

1. `version` in `pyproject.toml`
2. `version` and `date-released` in `CITATION.cff`
3. the `@software` BibTeX entry in `README.md`

For an authorized publication: commit, tag the exact main-reachable source as `v<version>`,
then build, verify and publish its artifacts. Frequent PyPI updates are supported. A GitHub
Release page is optional and created only when requested. Local builds need no release, and
development versions on main may be ahead of PyPI. Do not publish or bump versions for
unrelated work.

### Read the Docs

The [stable documentation](https://optimalportfolios.readthedocs.io/en/stable/) follows the
newest release tag through
[automatic stable tracking](https://docs.readthedocs.com/platform/stable/versions.html).

**Preserve `codex/docs-10.1.0` across releases and merged-branch cleanup.** It serves the
corrected [v10.1.0 documentation](https://optimalportfolios.readthedocs.io/en/v10.1.0/).
Keep that branch mapped to `v10.1.0` and the unchanged Git tag mapped to the hidden
`v10.1.0-original` archive.

## Known issues

- 3.14 excluded 2026-08-22: quadprog==0.1.13 provides no cp314 Windows wheel.
- The previous `CLAUDE.md` described version 4.1.1 and a black/isort/flake8/mypy toolchain; the project has since moved to `ruff` and this file supersedes it.
- `ruff check src/optimalportfolios/` reports 225 baseline findings: 216 `E501` line-length, 8 `E712` true-false-comparison and 1 `E402` module-import-not-at-top-of-file. CI gates TID251/TID253/ICN **and `F`**, all green; `E`/`W` remain ungated by policy. Fix only the lines your specific change touches; a repository-wide reflow is not wanted. The `W` family is now clean — the 14 `W291`/`W292` findings were auto-fixed in #72 — so `W` findings a run reports are yours.
- **`F401` in an `__init__.py` is a re-export, not an unused import.** `F401` and `F403` are therefore off for `"__init__.py"` in `[tool.ruff.lint.per-file-ignores]`, rather than answered file by file with `# noqa`. That keeps the rule this package has always followed: a subpackage's public surface is the imports in its own `__init__.py`, and adding a name to it is one edit — no `__all__` or other second list to maintain beside the import. Never `ruff --fix` F401 across `__init__.py` with that ignore removed: it would delete the re-exports and break `from optimalportfolios import Constraints` for every consumer.
- **The offline multiasset fixture is live test infrastructure, not an unused artifact.** `src/optimalportfolios/tests/data/multiasset_returns.csv`, loaded by `optimalportfolios.tests.data.multiasset.load_multiasset_data`, feeds three collected suites: `src/optimalportfolios/optimization/tests/rolling_dispatcher_test.py`, `src/optimalportfolios/utils/tests/portfolio_funcs_properties_test.py` and `src/optimalportfolios/covar_estimation/tests/covar_properties_test.py`. Treat the CSV and loader as frozen test data: do not modify, move or delete them without updating those suites, and expect numerical assertions to change if the data changes. (An earlier version of this file wrongly described the fixture as unused.)
