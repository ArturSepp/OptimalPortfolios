"""Build and audit cash-funded trades from portfolio weights expressed as fractions of NAV.

Use build_execution_target for one decision date and solve_execution_portfolio for
Exact execution with Ranked fallback. The caller supplies the model and annual covariance
and owns the backtest across dates.
"""
from optimalportfolios.execution.types import (
    ExecutionProblem, ExecutionRules, RankedConfig, ExecutionResult,
)
from optimalportfolios.execution.domain import audit_execution, compile_states
from optimalportfolios.execution.ranked_execution import wrapper_ranked_execution
from optimalportfolios.execution.exact_execution import wrapper_exact_execution
from optimalportfolios.execution.kernel_execution import KernelConfig, wrapper_kernel_execution
from optimalportfolios.execution.bounds import compute_perspective_lower_bound
from optimalportfolios.execution.adapter import from_resolved_problem
from optimalportfolios.execution.preparation import prepare_common_execution
from optimalportfolios.execution.position_cap import apply_position_cap
from optimalportfolios.execution.production import (
    RankedExecutionPolicyConfig, resolve_production_problem, solve_ranked_execution_portfolio,
)
from optimalportfolios.execution.policy import (
    MatchedExecutionPolicyConfig, wrapper_execution_policy, solve_execution_portfolio,
)
from optimalportfolios.execution.lifecycle import (
    ExecutionPolicyConfig, ExecutionLifecycleConfig, MandatoryTrades,
    merge_mandatory_trades, build_execution_target,
)
from optimalportfolios.execution.instrument_bounds import (
    ExecutionOptimizationResult, ExecutionSolverInfeasibility,
)
from optimalportfolios.execution.diagnostics import (
    score_execution_trades, resolve_effective_max_trades,
)
from optimalportfolios.execution.resolved import ExecutionRankingConfig, ResolvedExecutionProblem
from optimalportfolios.execution.feasibility import compute_group_bound_bridges
