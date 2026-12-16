"""Contracts for the shared notebook, local and command-line study."""

from dataclasses import replace
import hashlib
import json
import socket
import sys

import numpy as np
import pandas as pd
import pytest

from examples.oss_portfolio_pipeline import __main__ as cli
from examples.oss_portfolio_pipeline import study
from examples.oss_portfolio_pipeline.run_local import Locals, local_spec, run_local
from examples.oss_portfolio_pipeline.study import Source, Stage, run_study

pytestmark = pytest.mark.factor_integration


@pytest.fixture(scope='module')
def sample():
    """Run the actual synthetic study once without Yahoo or a commercial backend."""
    def unexpected(*args, **kwargs):
        """Fail on an attempted download."""
        raise AssertionError("sample attempted network access")

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, 'yfinance', None)
        patch.setattr(socket.socket, 'connect', unexpected)
        return run_local(Locals.SAMPLE)


def test_first_run(sample):
    """The introductory path uses real dated estimates and no persistence or reporting."""
    assert sample.spec.source == Source.SAMPLE
    assert 'Skipped: attribution, stress, reports' in sample.summary()
    assert '1 active path' in sample.spec.plan()
    assert sample.spec.settings.solver == 'CLARABEL'
    assert sample.inputs.source_prices.shape == (1416, 40)
    assert sample.inputs.prices.shape[1] == 36 and sample.inputs.factor_navs.shape[1] == 11
    assert sample.output_dir is None and not sample.artifacts
    assert sample.attribution is sample.stress is sample.diagnostics is None
    assert list(sample.timings) == ['inputs', 'risk', 'backtest']
    assert len(sample.risk.schedule) == len(sample.backtest.executed.targets) == 5
    assert sample.backtest.constraint_audit.passed.all()
    assert sample.backtest.diagnostics.accepted.all()


def test_rebalance_links_model_holdings_and_execution(sample):
    """Resolve a weekend label to the observed session and inspect its exact rows."""
    view = sample.explain_rebalance('2020-02-29')
    date = pd.Timestamp('2020-02-28')
    assert view.decision_date == view.execution_date == date
    assert view.model_date == pd.Timestamp('2020-02-29')
    assert view.status == 'scheduled'
    bt = sample.backtest
    pd.testing.assert_frame_equal(view.positions, sample.explain_rebalance(date).positions)
    assert view.positions.index.equals(bt.executed.targets.columns)
    assert view.positions['score']['BIL'] == 0.
    pd.testing.assert_series_equal(view.positions['target'], bt.executed.targets.loc[date],
                                   check_names=False)
    np.testing.assert_allclose(view.positions['change_pp'],
                               (bt.executed.targets.loc[date] -
                                bt.executed.states[2].weights) * 100)
    np.testing.assert_allclose(view.positions['executed'], bt.executed.portfolio.weights.loc[date])
    assert view.decision_turnover == pytest.approx(
        view.positions.change_pp.abs().sum() / 100)
    assert view.cost == pytest.approx(bt.executed.portfolio.realized_costs.loc[date].sum())
    assert view.tracking_error == pytest.approx(bt.diagnostics.loc[date, 'ex_ante_tracking_error'])
    pd.testing.assert_frame_equal(view.audit, bt.constraint_audit.loc[date])
    assert view.binding.passed.all()
    assert sample.explain_rebalance().decision_date == bt.executed.targets.index[-1]
    assert sample.explain_rebalance('2019-12-31').decision_turnover is None
    with pytest.raises(ValueError, match='decision'):
        sample.explain_rebalance('2020-02-27')


def test_supplied_lag_and_saved_index(tmp_path, sample, monkeypatch):
    """Lag changes the execution close. A repeated saved study gets a fresh index."""
    monkeypatch.setitem(sys.modules, 'yfinance', None)
    spec = replace(sample.spec, source=Source.SUPPLIED,
                   settings=replace(sample.spec.settings, implementation_lag=1),
                   output_dir=tmp_path)
    result = run_study(spec, prices=sample.inputs.source_prices)
    view = result.explain_rebalance('2020-02-29')
    assert view.execution_date == pd.Timestamp('2020-03-02')
    portfolio = result.backtest.executed.portfolio
    np.testing.assert_allclose(view.positions.executed, portfolio.weights.loc['2020-03-02'])
    assert view.executed_turnover == pytest.approx(
        portfolio.get_turnover(is_agg=True, roll_period=None).loc['2020-03-02'])
    index = json.loads((result.output_dir / 'study.json').read_text(encoding='utf-8'))
    assert index['source'] == 'supplied' and index['status'] == 'complete'
    assert index['settings']['implementation_lag'] == 1
    assert (result.output_dir / 'index.md').exists()
    for name, digest in index['manifest_sha256'].items():
        assert hashlib.sha256((result.output_dir / name).read_bytes()).hexdigest() == digest
    assert 'backtest_manifest.json' in index['manifest_sha256']
    saved = json.loads((result.output_dir / 'manifest.json').read_text(encoding='utf-8'))
    assert 'Yahoo' not in saved['asset_price_type']
    inputs = run_study(replace(spec, stop_after=Stage.INPUTS), prices=sample.inputs.source_prices)
    assert inputs.output_dir != result.output_dir
    assert inputs.risk is inputs.backtest is None
    with pytest.raises(ValueError, match='backtest'):
        inputs.explain_rebalance()


def test_reject_bad_flags_and_unavailable_inputs(tmp_path, monkeypatch):
    """Fail before a fetch, validate plan-only use, and keep the public solver explicit."""
    monkeypatch.setitem(sys.modules, 'yfinance', None)
    for flags in (['--inputs-only', '--risk-only'], ['--no-reports', '--stress-report'],
                  ['--inputs-only', '--feature-attribution'],
                  ['--no-attribution', '--feature-attribution'],
                  ['--cache-only', '--refresh']):
        with pytest.raises(SystemExit):
            cli.main(flags)
    assert cli.main(['--plan', '--output-dir', str(tmp_path)]) is None
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileNotFoundError, match='cache'):
        run_study(replace(local_spec(Locals.INPUTS), cache_dir=tmp_path, output_dir=None))
    with pytest.raises(ValueError, match='supplied'):
        run_study(replace(local_spec(Locals.SAMPLE), source=Source.SUPPLIED))


@pytest.mark.parametrize('flags,stop,reports,layers,features,stress', [
    ([], Stage.BACKTEST, True, True, False, False),
    (['--inputs-only'], Stage.INPUTS, False, False, False, False),
    (['--risk-only'], Stage.RISK, False, False, False, False),
    (['--no-reports'], Stage.BACKTEST, False, True, False, False),
    (['--no-attribution'], Stage.BACKTEST, True, False, False, False),
    (['--feature-attribution', '--stress-report'], Stage.BACKTEST, True, True, True, True),
])
def test_command_contract(flags, stop, reports, layers, features, stress, tmp_path):
    """Translate the existing command line independently of the local presets."""
    spec = cli.parse_spec(['--end', '2026-10-24', '--output-dir', str(tmp_path), *flags])
    assert spec.settings.solver == 'MOSEK' and spec.config.end == '2026-10-24'
    assert spec.output_dir == tmp_path and not spec.fresh_output
    assert (spec.stop_after, spec.reports, spec.attribution, spec.features, spec.stress) == (
        stop, reports, layers, features, stress)
    assert spec.source == Source.YAHOO


def test_failure_does_not_claim_success(tmp_path, monkeypatch):
    """Keep the source of a failed risk fit visible in the run index."""
    def fail(*args, **kwargs):
        """Inject a controlled failure before any optimisation."""
        raise RuntimeError('fit rejected')

    monkeypatch.setattr(study, 'estimate_covariances', fail)
    with pytest.raises(RuntimeError, match='fit rejected'):
        run_study(replace(local_spec(Locals.SAMPLE), output_dir=tmp_path))
    path, = tmp_path.glob('*/study.json')
    summary = json.loads(path.read_text(encoding='utf-8'))
    assert summary['completed'] == ['inputs']
    assert summary['status'] == 'failed' and summary['failed_stage'] == 'risk'
    assert 'backtest_manifest.json' not in summary['manifest_sha256']


def test_presets_and_early_stop(sample, monkeypatch):
    """All public profiles default to cache-only and incremental work."""
    def unexpected(*args, **kwargs):
        """A risk-only study must not optimise."""
        raise AssertionError('backtest after risk-only stop')

    for local in (Locals.INPUTS, Locals.RISK, Locals.BASELINE, Locals.FULL):
        spec = local_spec(local)
        assert spec.profile == local.value and spec.source == Source.CACHE
        assert spec.settings.solver == 'CLARABEL' and not spec.refresh
        assert spec.reports == spec.attribution == (local == Locals.FULL)
    monkeypatch.setattr(study, 'run_backtest', unexpected)
    result = run_study(replace(sample.spec, stop_after=Stage.RISK), progress=None)
    pd.testing.assert_frame_equal(result.risk.schedule, sample.risk.schedule)
    assert result.backtest is result.attribution is result.diagnostics is None
    assert list(result.timings) == ['inputs', 'risk']


def test_feature_tables_without_reports(sample, tmp_path):
    """One shared risk fit and four full strategies, with no PDFs or repeated baseline."""
    spec = replace(sample.spec, attribution=True, features=True, output_dir=tmp_path)
    assert '4 active path' in spec.plan()
    result = run_study(spec)
    scenarios = result.attribution.scenarios
    assert scenarios[frozenset()].full is result.backtest
    pd.testing.assert_frame_equal(result.backtest.navs, sample.backtest.navs)
    assert [(run.full.settings.momentum_span, run.full.settings.tracking_error)
            for run in scenarios.values()] == [(12, .03), (24, .03), (12, .045), (24, .045)]
    assert not list(result.output_dir.rglob('*.pdf'))
    record = json.loads((result.output_dir / 'study.json').read_text(encoding='utf-8'))
    assert record['requested'] == record['completed'] == spec.stages
    assert len(record['scenarios']) == 4
    assert result.artifacts['attribution'].is_file()
    assert 'synthetic' in json.loads(result.artifacts['inputs'].read_text())['asset_price_type']


def test_date_selection_does_not_invent_trades(sample):
    """An explicitly held date has no trade, and an unavailable fill has no cost."""
    bt = sample.backtest
    events = bt.executed.events.copy()
    last = events.index[-1]
    events.loc[last, ['execution', 'status', 'reason']] = [pd.NaT, 'held', 'no order']
    result = replace(sample, backtest=replace(bt, executed=replace(bt.executed, events=events)))
    held = result.explain_rebalance(last)
    assert held.status == 'held' and held.reason == 'no order'
    assert held.execution_date is held.cost is None and 'target' not in held.positions
    assert result.explain_rebalance().decision_date == events.index[-2]
    events.loc[last, ['execution', 'status', 'reason']] = [pd.NaT, 'scheduled', '']
    pending = result.explain_rebalance(last)
    assert pending.status == 'pending' and pending.cost is pending.executed_turnover is None
    assert pending.positions.executed.isna().all() and 'pending' in str(pending)


def test_cli_controls_and_plan_only(tmp_path, monkeypatch, capsys):
    """Read each unit once and keep a dry run entirely separate from a real study."""
    def unexpected(*args, **kwargs):
        """Planning must not enter the study."""
        raise AssertionError('unexpected study')

    flags = ['--end', '2026-10-24', '--solver', 'CLARABEL', '--cache-only',
             '--cache-dir', str(tmp_path), '--tracking-error', '0.045',
             '--implementation-lag', '1', '--transaction-cost-bps', '8',
             '--feature-attribution', '--output-dir', str(tmp_path)]
    spec = cli.parse_spec(flags)
    assert spec.source == Source.CACHE and spec.cache_dir == tmp_path
    assert spec.settings.tracking_error == .045 and spec.settings.transaction_cost == .0008
    assert spec.settings.implementation_lag == 1 and spec.settings.solver == 'CLARABEL'
    monkeypatch.setattr(study, 'run_study', unexpected)
    cli.main(['--plan', *flags])
    assert '4 active path(s) | CLARABEL' in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_custom_local_paths_and_import(tmp_path, monkeypatch):
    """Resolve user-selected paths without running a fit or creating directories on import."""
    import importlib

    def unexpected(*args, **kwargs):
        """Reject work at module import."""
        raise AssertionError('unexpected import-time study')

    monkeypatch.setattr(study, 'run_study', unexpected)
    from examples.oss_portfolio_pipeline import run_local as runner

    # Execute in a fresh namespace so the test never replaces another user's settings.
    spec = importlib.util.spec_from_file_location('check_runner', runner.__file__)
    local = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(local)
    local.CACHE_DIR = tmp_path / 'prices'
    local.OUTPUT_ROOT = tmp_path / 'runs'
    full = local.local_spec(local.Locals.FULL)
    assert full.cache_dir == local.CACHE_DIR and full.output_dir == local.OUTPUT_ROOT
    assert local.local_spec(local.Locals.BASELINE).output_dir is None
    assert local.local_spec(local.Locals.SAMPLE).cache_dir is None
    assert not list(tmp_path.iterdir())


def test_cli_backtest_matches_local_without_download(sample, monkeypatch, tmp_path):
    """Exercise the CLI and one real risk fit on the same panel as the local runner."""
    from unittest.mock import Mock
    from examples.oss_portfolio_pipeline import pipeline

    prices = Mock(return_value=sample.inputs.source_prices)
    fit = Mock(wraps=study.estimate_covariances)
    monkeypatch.setattr(pipeline, 'download_prices', prices)
    monkeypatch.setattr(study, 'estimate_covariances', fit)
    actual = cli.main(['--end', sample.spec.config.end, '--solver', 'CLARABEL',
                       '--cache-only', '--no-attribution', '--no-reports',
                       '--output-dir', str(tmp_path)])
    assert actual.output_dir == tmp_path and actual.spec.settings == sample.spec.settings
    assert prices.call_count == fit.call_count == 1
    assert prices.call_args.kwargs['cache_only'] and fit.call_args.kwargs['solver'] == 'CLARABEL'
    bt = actual.backtest
    pd.testing.assert_frame_equal(bt.executed.targets, sample.backtest.executed.targets)
    pd.testing.assert_frame_equal(bt.constraint_audit, sample.backtest.constraint_audit)
    pd.testing.assert_frame_equal(bt.navs, sample.backtest.navs)
