"""Read one decision and its execution from the existing OP audit and QIS portfolios."""

from dataclasses import dataclass

import pandas as pd
import qis

from examples.oss_portfolio_pipeline.backtest import PortfolioBacktest
from examples.oss_portfolio_pipeline.covariance import RollingCovariances
from examples.oss_portfolio_pipeline.pipeline import PipelineInputs


@dataclass
class RebalanceExplanation:
    """Keep full precision and every position. Only the console preview is shortened."""

    model_date: pd.Timestamp
    decision_date: pd.Timestamp
    execution_date: pd.Timestamp | None
    status: str
    reason: str
    positions: pd.DataFrame
    audit: pd.DataFrame
    diagnostics: pd.Series
    decision_turnover: float | None
    executed_turnover: float | None
    cost: float | None
    funding_cash_weight: float | None

    @property
    def tracking_error(self) -> float | None:
        """Return the existing ex-ante risk estimate for the accepted decision."""
        return self.diagnostics.get('ex_ante_tracking_error')

    @property
    def binding(self) -> pd.DataFrame:
        """Identify passed rows at a bound using each stored audit tolerance."""
        rows = self.audit
        near_lower = (rows.actual - rows.lower).abs() <= rows.tolerance
        near_upper = (rows.actual - rows.upper).abs() <= rows.tolerance
        return rows.loc[rows.passed & (near_lower | near_upper)]

    def __str__(self) -> str:
        """Show the largest target adjustments alongside turnover and realised costs."""
        date = self.execution_date.date() if self.execution_date is not None else 'none'
        lines = [f"Model {self.model_date.date()} | decision {self.decision_date.date()} | "
                 f"execution {date} ({self.status})"]
        if self.reason:
            lines.append(self.reason)
        if self.diagnostics.empty:
            return '\n'.join(lines)
        limits = self.audit.set_index('constraint_type')
        turnover = ('initial funding exempt' if self.decision_turnover is None else
                    f"{self.decision_turnover:.2%} / {limits.at['turnover', 'upper']:.2%}")
        lines.extend([
            f"{self.diagnostics.solver} {self.diagnostics.status} | "
            f"accepted {self.diagnostics.accepted} | compliant {self.diagnostics.compliant}",
            f"Ex-ante TE {self.tracking_error:.2%} / "
            f"{limits.at['tracking_error', 'upper']:.2%} | decision turnover {turnover}",
        ])
        if self.executed_turnover is not None:
            lines.append(f"Executed turnover {self.executed_turnover:.2%} | "
                         f"cost {self.cost:.6f} NAV units | funding cash "
                         f"{self.funding_cash_weight:.4%}")
        active = self.binding
        important = active.loc[active.constraint_type.isin(['group_weight', 'tracking_error',
                                                           'turnover'])]
        if not important.empty:
            lines.append("At a limit: " + ', '.join(
                row.name if row.constraint_type == 'group_weight' else row.constraint_type
                for row in important.itertuples()))
        top = self.positions.change_pp.abs().nlargest(5).index
        view = self.positions.loc[top, ['score', 'benchmark', 'pretrade', 'target',
                                        'change_pp', 'executed']].copy()
        for key in ('benchmark', 'pretrade', 'target', 'executed'):
            view[key] *= 100
        lines.extend(["Largest target changes (weights in %, change in percentage points)",
                      view.round(3).to_string(na_rep='pending')])
        return '\n'.join(lines)


def explain_rebalance(inputs: PipelineInputs, risk: RollingCovariances,
                      backtest: PortfolioBacktest, date=None) -> RebalanceExplanation:
    """Accept a calendar model date or observed decision close, never a nearest match."""
    events = backtest.executed.events
    schedule = risk.schedule.observation_date
    portfolio = backtest.executed.portfolio
    if date is None:
        eligible = events.status.eq('scheduled') & events.execution.lt(portfolio.nav.index[-1])
        if not eligible.any():
            raise ValueError('No executed decision has a subsequent valuation')
        decision = events.index[eligible][-1]
    else:
        requested = pd.Timestamp(date)
        decision = schedule.get(requested, requested)
    if decision not in events.index:
        raise ValueError(f'No portfolio decision for {date}. Choose a model or decision date '
                         'with a tradable close and a subsequent valuation.')
    model, = schedule.index[schedule.eq(decision)]
    event = events.loc[decision]
    state = next(s for s in backtest.executed.states if s.date == decision)
    positions = pd.DataFrame({
        'benchmark': inputs.benchmark_weights,
        'raw_momentum': backtest.raw_alpha.loc[decision],
        'score': backtest.alpha_scores.loc[decision],
        'pretrade': state.weights,
    })
    if event.status != 'scheduled':
        return RebalanceExplanation(
            model, decision, None, event.status, event.reason, positions,
            backtest.constraint_audit.iloc[:0], pd.Series(dtype=object), None, None, None, None)

    positions['target'] = backtest.executed.targets.loc[decision]
    positions['change_pp'] = 100 * (positions.target - positions.pretrade)
    audit = backtest.constraint_audit.loc[decision].copy()
    turnover = audit.loc[audit.constraint_type.eq('turnover'), 'actual']
    execution = event.execution
    available = pd.notna(execution) and execution in portfolio.nav.index
    positions['executed'] = portfolio.weights.loc[execution] if available else float('nan')
    positions['cost'] = portfolio.realized_costs.loc[execution] if available else float('nan')
    executed_turnover = None
    if available:
        traded = portfolio.get_turnover(
            is_agg=True, roll_period=None,
            turnover_computation_type=qis.TurnoverComputationType.EXECUTED_NOTIONAL_NAV)
        executed_turnover = float(traded.loc[execution])
    return RebalanceExplanation(
        model_date=model, decision_date=decision,
        execution_date=execution if pd.notna(execution) else None,
        status=event.status if available else 'pending', reason=event.reason,
        positions=positions, audit=audit, diagnostics=backtest.diagnostics.loc[decision].copy(),
        decision_turnover=None if turnover.empty else float(turnover.item()),
        executed_turnover=executed_turnover,
        cost=float(positions.cost.sum()) if available else None,
        funding_cash_weight=1. - float(positions.executed.sum()) if available else None,
    )
