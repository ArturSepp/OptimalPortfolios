"""Index only the manifests and reports created by one invocation of the ETF study."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


def write_index(output: Path, spec, timings, artifacts, result, *, failed_stage=None,
                error=None) -> None:
    """Write a human guide and a machine-readable record, including partial failures."""
    relative = {key: path.relative_to(output).as_posix() for key, path in artifacts.items()}
    hashes = {}
    versions = {}
    for key, path in list(artifacts.items()):
        if path.suffix != '.json':
            continue
        raw = path.read_bytes()
        hashes[relative[key]] = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        versions.update(manifest.get('versions', {}))
        # Use the stage's own inventory. Prior exports in this directory are unrelated.
        if key == 'attribution':
            for filename in manifest['file_sha256']:
                if filename.endswith('.pdf'):
                    artifacts['attribution_pdf'] = path.parent / filename
                    relative['attribution_pdf'] = artifacts['attribution_pdf'].relative_to(
                        output).as_posix()

    scenarios = {}
    if result is not None and result.backtest is not None:
        runs = ([item.full for item in result.attribution.scenarios.values()]
                if result.attribution is not None else [result.backtest])
        for i, run in enumerate(runs):
            policy = run.settings
            scenarios[f'scenario_{i}'] = (
                f'{policy.momentum_span}m / {policy.tracking_error:.2%} annual TE')
    status = 'failed' if failed_stage else 'complete'
    record = {
        'status': status, 'failed_stage': failed_stage, 'error': error,
        'updated_at_utc': datetime.now(timezone.utc).isoformat(),
        'profile': spec.profile, 'source': spec.source.value, 'refresh': spec.refresh,
        'config': asdict(spec.config), 'settings': asdict(spec.settings),
        'requested': spec.stages, 'completed': [name for name in timings if name != failed_stage],
        'features': spec.features, 'scenarios': scenarios,
        'elapsed_seconds': timings, 'versions': versions,
        'artifacts': relative, 'manifest_sha256': hashes,
    }
    (output / 'study.json').write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')
    lines = [f'# ETF study ({status})', '', '```text', spec.plan(), '```', '']
    if failed_stage:
        lines.extend([f'**Stopped during {failed_stage}.** {error}', ''])
    lines += [f'- {name} ({label})' for name, label in scenarios.items()]
    if 'backtest' in artifacts:
        lines += ['', '## Inspect a rebalance', '',
                  'Match the [risk label](covariance_schedule.csv) to the decision close.',
                  'Compare [pretrade weights](pretrade_weights.csv) with '
                  '[targets](portfolio_targets.csv) and [scores](alpha_scores.csv).',
                  'Use the [execution date](execution_events.csv) for '
                  '[holdings](portfolio_realised_weights.csv) and '
                  '[costs](portfolio_trade_costs.csv).',
                  'Check the [audit](constraint_audit.csv) and [NAVs](portfolio_navs.csv).']
    lines += ['', '## Files from this invocation', '', '- [Study record](study.json)']
    lines += [f'- [{key}]({path})' for key, path in relative.items()]
    (output / 'index.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
