"""One shared sequence for the PyCharm runner, notebooks and the command line."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import os
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import pandas as pd

from examples.oss_portfolio_pipeline.backtest import (
    BacktestConfig, PortfolioBacktest, run_backtest, save_backtest,
)
from examples.oss_portfolio_pipeline.config import PipelineConfig
from examples.oss_portfolio_pipeline.covariance import (
    RollingCovariances, estimate_covariances, save_covariances,
)
from examples.oss_portfolio_pipeline.data import default_cache_directory, external_directory
from examples.oss_portfolio_pipeline.pipeline import (
    PipelineInputs, build_inputs, prepare_inputs, sample_prices, save_inputs,
)
from examples.oss_portfolio_pipeline.rebalance import RebalanceExplanation, explain_rebalance
from examples.oss_portfolio_pipeline.study_output import write_index

if TYPE_CHECKING:
    from examples.oss_portfolio_pipeline.attribution import AttributionStudy
    from examples.oss_portfolio_pipeline.diagnostics import InvestmentDiagnostics
    from examples.oss_portfolio_pipeline.stress import StressStudy


class Stage(Enum):
    """Last core calculation requested, independent of the report options."""

    INPUTS = 'inputs'
    RISK = 'risk'
    BACKTEST = 'backtest'


class Source(Enum):
    """Choose exactly one price source. Only YAHOO may use the network."""

    SAMPLE = 'sample'
    SUPPLIED = 'supplied'
    CACHE = 'cache'
    YAHOO = 'yahoo'


def default_output_root() -> Path:
    """Preserve the CLI's external output root."""
    root = os.environ.get('AGENT_LOCAL_ROOT')
    base = Path(root) if root else default_cache_directory().parent
    return base / 'outputs' / 'oss_portfolio_pipeline'


@dataclass(frozen=True)
class StudySpec:
    """Keep the data, analytical policy and requested work visible before launch."""

    config: PipelineConfig
    settings: BacktestConfig = field(default_factory=BacktestConfig)
    source: Source = Source.SUPPLIED
    stop_after: Stage = Stage.BACKTEST
    cache_dir: Path | None = None
    refresh: bool = False
    output_dir: Path | None = None
    fresh_output: bool = True
    reports: bool = False
    attribution: bool = False
    features: bool = False
    stress: bool = False

    def __post_init__(self) -> None:
        """Reject conflicting options before fetching prices or writing files."""
        if not isinstance(self.source, Source) or not isinstance(self.stop_after, Stage):
            raise ValueError('Use a Source and Stage enum')
        if self.refresh and self.source != Source.YAHOO:
            raise ValueError('Only the Yahoo source can refresh prices')
        if self.features and not self.attribution:
            raise ValueError('Feature comparisons require attribution')
        if self.stress and not self.reports:
            raise ValueError('A stress report requires reports')
        if self.reports and self.output_dir is None:
            raise ValueError('Reports require an external output directory')
        if self.stop_after != Stage.BACKTEST and (self.reports or self.attribution):
            raise ValueError('Reports and attribution require a backtest')

    @property
    def stages(self) -> list[str]:
        """List calculations in execution order, including optional work."""
        stages = ['inputs']
        if self.stop_after == Stage.INPUTS:
            return stages
        stages.append('risk')
        if self.stop_after == Stage.RISK:
            return stages
        stages.append('backtest')
        if self.reports:
            stages.append('performance')
        if self.stress:
            stages.append('stress')
        if self.attribution:
            stages.append('attribution')
        if self.reports:
            stages.extend(['factsheets', 'diagnostics'])
        return stages

    @property
    def profile(self) -> str:
        """Describe the work in a saved folder name, independent of the launcher."""
        if self.stop_after != Stage.BACKTEST:
            return self.stop_after.value
        if self.reports:
            return 'full' if self.attribution else 'reports'
        return 'attribution' if self.attribution else 'baseline'

    def plan(self) -> str:
        """Summarise effective settings without reading prices or running a model."""
        c, s = self.config, self.settings
        paths = (4 if self.features else 1) if self.stop_after == Stage.BACKTEST else 0
        lines = [
            f"{self.source.value} | prices [{c.start}, {c.end}) | factors {c.factor_start} "
            f"| start {c.backtest_start}",
            f"{' -> '.join(self.stages)} | {paths} active path(s) | {s.solver}",
            f"Output: {self.output_dir or 'memory only'}",
        ]
        if self.source in (Source.CACHE, Source.YAHOO):
            lines.append(f"Cache: {self.cache_dir or default_cache_directory()} | "
                         f"refresh {self.refresh}")
        if paths:
            lines.extend([
                f"Benchmark 50/35/10/5 | momentum {s.momentum_span}m | "
                f"volatility {s.volatility_span}m",
                f"Fully invested, long only | "
                f"TE {s.tracking_error:.2%} | ETF cap {s.max_weight:.1%} | "
                f"group band +/-{100*s.group_band:g} pp",
                f"Turnover {s.turnover_limit:.1%} after funding | "
                f"{10000*s.transaction_cost:g} bp per traded notional | "
                f"lag {s.implementation_lag} price observation(s)",
            ])
        return '\n'.join(lines)


@dataclass
class StudyResult:
    """Objects produced by this invocation, available even when persistence is disabled."""

    spec: StudySpec
    inputs: PipelineInputs
    risk: RollingCovariances | None = None
    backtest: PortfolioBacktest | None = None
    attribution: AttributionStudy | None = None
    stress: StressStudy | None = None
    diagnostics: InvestmentDiagnostics | None = None
    output_dir: Path | None = None
    timings: dict[str, float] = field(default_factory=dict)
    artifacts: dict[str, Path] = field(default_factory=dict)

    def explain_rebalance(self, date=None) -> RebalanceExplanation:
        """Inspect a decision date, calendar model label or the last executed target."""
        if self.backtest is None or self.risk is None:
            raise ValueError('A rebalance explanation needs a completed backtest')
        return explain_rebalance(self.inputs, self.risk, self.backtest, date)

    def summary(self) -> str:
        """Display the key dimensions and completed stage outputs."""
        lines = [f"{len(self.inputs.universe)} ETFs | "
                 f"{self.inputs.factor_navs.shape[1]} factors | "
                 f"{len(self.inputs.benchmark_targets)} benchmark dates"]
        if self.risk is not None:
            lines.append(f"{len(self.risk.schedule)} monthly risk estimates")
        if self.backtest is not None:
            bt = self.backtest
            lines.append(f"{len(bt.executed.targets)} accepted decisions | "
                         f"max ex-ante TE {bt.diagnostics.ex_ante_tracking_error.max():.2%}")
            lines.append(bt.navs.iloc[[-1]].round(4).to_string())
        lines.append(' | '.join(f'{k} {v:.2f}s' for k, v in self.timings.items()))
        skipped = [name for name in ('risk', 'backtest', 'attribution', 'stress')
                   if getattr(self, name) is None]
        if not self.spec.reports:
            skipped.append('reports')
        if skipped:
            lines.append("Skipped: " + ', '.join(skipped))
        if self.output_dir:
            lines.append(f"Open {self.output_dir / 'index.md'}")
        return '\n'.join(lines)


def _inputs(spec: StudySpec, prices: pd.DataFrame | None) -> PipelineInputs:
    """Use one validation and construction path for the four sources."""
    if spec.source == Source.SAMPLE:
        return build_inputs(sample_prices(), spec.config)
    if spec.source == Source.SUPPLIED:
        return build_inputs(prices, spec.config)
    return prepare_inputs(spec.config, spec.cache_dir, spec.refresh,
                          cache_only=spec.source == Source.CACHE)


def run_study(spec: StudySpec, *, prices: pd.DataFrame | None = None,
              progress=print) -> StudyResult:
    """Prepare, fit and optimise once, then reuse those objects in requested reports.

    Pass prices only with Source.SUPPLIED. Use progress=None for quiet notebook calls.
    A local output directory receives one new child per invocation. The existing
    command line uses its original exact directory via fresh_output=False.
    """
    if (spec.source == Source.SUPPLIED) != (prices is not None):
        raise ValueError('Provide prices exactly when the supplied source is selected')
    if progress:
        progress(spec.plan())
    output = None
    if spec.output_dir is not None:
        output = external_directory(spec.output_dir)
        if spec.fresh_output:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            day = pd.Timestamp(spec.config.end).date()
            output = output / f'{day}_{spec.source.value}_{spec.profile}_{stamp}'
        output.mkdir(parents=True, exist_ok=not spec.fresh_output)

    timings, artifacts = {}, {}
    result = None
    current = 'inputs'

    @contextmanager
    def stage(name):
        """Time the actual work, including its exports, and retain the failing stage."""
        nonlocal current
        current = name
        if progress:
            progress(f'[{len(timings)+1}/{len(spec.stages)}] {name}')
        started = perf_counter()
        try:
            yield
        finally:
            timings[name] = perf_counter() - started

    def finish():
        """Publish the run index only after every selected step succeeds."""
        nonlocal current
        current = 'index'
        if output:
            write_index(output, spec, timings, artifacts, result)
        return result

    try:
        with stage('inputs'):
            inputs = _inputs(spec, prices)
            result = StudyResult(spec, inputs, output_dir=output, timings=timings,
                                 artifacts=artifacts)
            if output:
                save_inputs(inputs, spec.config, output)
                artifacts['inputs'] = output / 'manifest.json'
        if spec.stop_after == Stage.INPUTS:
            return finish()

        with stage('risk'):
            risk = estimate_covariances(inputs, spec.config, solver=spec.settings.solver)
            result.risk = risk
            if output:
                save_covariances(risk, output)
                artifacts['risk'] = output / 'covariance_manifest.json'
        if spec.stop_after == Stage.RISK:
            return finish()

        with stage('backtest'):
            bt = run_backtest(inputs, risk, spec.config, spec.settings)
            result.backtest = bt
            if output:
                save_backtest(bt, output)
                artifacts['backtest'] = output / 'backtest_manifest.json'

        if spec.reports:
            with stage('performance'):
                from examples.oss_portfolio_pipeline.reporting import save_reports

                pdf = save_reports(inputs, bt, output)
                artifacts['performance'] = pdf
                artifacts['performance_manifest'] = pdf.parent / 'report_manifest.json'

        if spec.stress:
            with stage('stress'):
                from examples.oss_portfolio_pipeline.stress import (
                    build_stress_study, save_stress_report,
                )

                result.stress = build_stress_study(inputs, risk, bt)
                report = save_stress_report(result.stress, output)
                artifacts['stress'] = report.pdf_path
                artifacts['stress_manifest'] = report.manifest_path
                folder = report.manifest_path.parent
                artifacts['stress_pipeline'] = folder / 'pipeline_manifest.json'

        alternatives = None
        if spec.attribution:
            with stage('attribution'):
                from examples.oss_portfolio_pipeline.attribution import (
                    run_attribution, save_attribution,
                )

                result.attribution = run_attribution(inputs, risk, spec.config, bt,
                                                     include_features=spec.features)
                alternatives = [run.full for run in result.attribution.scenarios.values()]
                if output:
                    folder = save_attribution(result.attribution, output, render=spec.reports)
                    artifacts['attribution'] = folder / 'attribution_manifest.json'

        if spec.reports:
            with stage('factsheets'):
                from examples.oss_portfolio_pipeline.factsheets import save_native_factsheets

                pdfs = save_native_factsheets(inputs, bt, output, alternatives)
                artifacts.update(pdfs)
                folder = next(iter(pdfs.values())).parent
                artifacts['factsheets_manifest'] = folder / 'manifest.json'
            with stage('diagnostics'):
                from examples.oss_portfolio_pipeline.diagnostics import (
                    prepare_investment_diagnostics, save_investment_reports,
                )

                result.diagnostics = prepare_investment_diagnostics(inputs, risk, bt, alternatives)
                pdfs = save_investment_reports(result.diagnostics, output)
                artifacts.update(pdfs)
                folder = next(iter(pdfs.values())).parent
                artifacts['diagnostics_manifest'] = folder / 'manifest.json'
        return finish()
    except Exception as exc:
        if output:
            try:
                write_index(output, spec, timings, artifacts, result, failed_stage=current,
                            error=str(exc))
            except Exception as index_error:
                exc.add_note(f'Unable to index partial run: {index_error}')
        raise
