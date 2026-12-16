"""Run the ETF study. Use --plan to inspect the resolved stages before fetching prices."""
import argparse
from datetime import datetime, timezone
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    """Provide help without importing the optional factor and reporting stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--end', default=datetime.now(timezone.utc).date().isoformat(),
                        help='Exclusive Yahoo end date (default: today in UTC)')
    parser.add_argument('--cache-dir', type=Path, default=None)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--refresh', action='store_true', help='Refresh the matching Yahoo cache')
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--inputs-only', action='store_true', help='Stop before covariance fitting')
    stages.add_argument('--risk-only', action='store_true',
                        help='Stop before portfolio optimisation')
    parser.add_argument('--no-reports', action='store_true',
                        help='Save the backtest tables without rendering QIS reports')
    parser.add_argument('--no-attribution', action='store_true',
                        help='Skip standalone risk/signal layers and model attribution')
    parser.add_argument('--feature-attribution', action='store_true',
                        help='Compare baseline with three horizon/TE alternatives')
    parser.add_argument('--stress-report', action='store_true',
                        help='Stress the last optimal target book with its dated FM/FL risk model')
    parser.add_argument('--solver', choices=('MOSEK', 'CLARABEL'), default='MOSEK',
                        help='Production uses MOSEK; CLARABEL is an explicit public alternative')
    parser.add_argument('--tracking-error', type=float, default=0.03,
                        help='Annual ex-ante TE limit in fractional units (default: 0.03)')
    parser.add_argument('--transaction-cost-bps', type=float, default=5.,
                        help='Cost per bought/sold notional, for both portfolios (default: 5 bp)')
    parser.add_argument('--implementation-lag', type=int, default=0,
                        help='Price observations from decision to execution (default: same close)')

    parser.add_argument('--cache-only', action='store_true',
                        help='Require a matching verified cache without a network request')
    parser.add_argument('--plan', action='store_true',
                        help='Print resolved settings without reading prices or writing reports')
    return parser


def _parse_request(argv):
    """Translate legacy arguments to the same specification as the local runner."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.cache_only and args.refresh:
        parser.error('--cache-only and --refresh are mutually exclusive')
    if args.stress_report and (args.no_reports or args.inputs_only or args.risk_only):
        parser.error('--stress-report requires the full backtest with reporting enabled')
    if args.feature_attribution and (args.no_attribution or args.inputs_only or args.risk_only):
        parser.error('--feature-attribution requires the full backtest and attribution stages')

    from examples.oss_portfolio_pipeline.backtest import BacktestConfig
    from examples.oss_portfolio_pipeline.config import PipelineConfig
    from examples.oss_portfolio_pipeline.study import Source, Stage, StudySpec, default_output_root

    config = PipelineConfig(end=args.end)
    settings = BacktestConfig(solver=args.solver, tracking_error=args.tracking_error,
                              transaction_cost=args.transaction_cost_bps / 10000.,
                              implementation_lag=args.implementation_lag)
    stop = Stage.INPUTS if args.inputs_only else Stage.RISK if args.risk_only else Stage.BACKTEST
    spec = StudySpec(
        config=config, settings=settings, stop_after=stop,
        source=Source.CACHE if args.cache_only else Source.YAHOO,
        cache_dir=args.cache_dir, refresh=args.refresh,
        output_dir=args.output_dir or default_output_root() / args.end, fresh_output=False,
        reports=stop == Stage.BACKTEST and not args.no_reports,
        attribution=stop == Stage.BACKTEST and not args.no_attribution,
        features=args.feature_attribution, stress=args.stress_report,
    )
    return spec, args.plan


def parse_spec(argv=None):
    """Inspect the work selected by a set of command-line arguments."""
    spec, _ = _parse_request(argv)
    return spec


def main(argv=None):
    """Launch the study and return its objects when called from Python."""
    spec, plan_only = _parse_request(argv)
    if plan_only:
        print(spec.plan())
        return None
    from examples.oss_portfolio_pipeline.study import run_study

    result = run_study(spec)
    print(result.summary())
    return result


if __name__ == '__main__':
    main()
