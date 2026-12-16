"""Open this file in PyCharm and run it. The default uses no downloads or output files.

From the repository root: python -m examples.oss_portfolio_pipeline.run_local
Set LOCAL to choose a different study. Inspect the returned 'study' in the debugger.
"""
from enum import Enum
from pathlib import Path
import sys

# PyCharm's file mode and module mode should both find the checkout's example package.
if __name__ == '__main__' and not __package__:
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / 'src')]

from examples.oss_portfolio_pipeline.backtest import BacktestConfig
from examples.oss_portfolio_pipeline.config import PipelineConfig
from examples.oss_portfolio_pipeline.study import (
    Source, Stage, StudyResult, StudySpec, default_output_root, run_study,
)


class Locals(Enum):
    """Choose the last stage or the complete reporting workflow."""

    SAMPLE = 'sample'
    INPUTS = 'inputs'
    RISK = 'risk'
    BASELINE = 'baseline'
    FULL = 'full'


# Edit this block. SAMPLE always uses a fixed synthetic history and CLARABEL.
LOCAL = Locals.SAMPLE
INSPECT_DATE = None  # e.g. '2020-02-29' for the sample's Friday decision

# Settings below apply to the four public ETF profiles.
SOURCE = Source.CACHE  # choose Source.YAHOO to allow a download on a cache miss
END = '2026-10-24'  # exclusive
CACHE_DIR: Path | None = None  # override if the IDE uses a different cache
OUTPUT_ROOT: Path | None = None  # external folder for new study directories
POLICY = BacktestConfig(solver='CLARABEL')
SAVE_TABLES = False  # FULL always saves its reports
FEATURES = False     # FULL only, three additional active portfolios
STRESS = False       # FULL only, stress the last accepted target


def local_spec(local: Locals) -> StudySpec:
    """Translate the selected preset into an explicit, inspectable study plan."""
    if local == Locals.SAMPLE:
        return StudySpec(PipelineConfig(end='2020-05-05'), BacktestConfig(solver='CLARABEL'),
                         source=Source.SAMPLE)
    if SOURCE not in (Source.CACHE, Source.YAHOO):
        raise ValueError('Use Source.CACHE or Source.YAHOO for the public ETF profiles')
    stop = {Locals.INPUTS: Stage.INPUTS, Locals.RISK: Stage.RISK,
            Locals.BASELINE: Stage.BACKTEST, Locals.FULL: Stage.BACKTEST}[local]
    full = local == Locals.FULL
    return StudySpec(
        config=PipelineConfig(end=END), settings=POLICY, source=SOURCE, stop_after=stop,
        cache_dir=CACHE_DIR,
        output_dir=(OUTPUT_ROOT or default_output_root()) if full or SAVE_TABLES else None,
        reports=full, attribution=full, features=full and FEATURES, stress=full and STRESS,
    )


def run_local(local: Locals = LOCAL) -> StudyResult:
    """Run once, show the selected rebalance and leave all objects available."""
    result = run_study(local_spec(local))
    print(result.summary())
    if result.backtest is not None:
        print(result.explain_rebalance(INSPECT_DATE))
    return result


if __name__ == '__main__':
    study = run_local(LOCAL)
