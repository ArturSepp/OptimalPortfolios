"""Turn labelled holdings and instructions into a funded, audited order list.

Run: python -m examples.execution.trade_list
The sale of Exit is compulsory. Watch what happens to Buy when a ticket
is reserved for the sale or added to the discretionary allowance instead.
"""

from enum import Enum
import numpy as np
import pandas as pd

from optimalportfolios import Constraints, GroupLowerUpperConstraints
from optimalportfolios.execution import (
    MandatoryTrades, MatchedExecutionPolicyConfig, audit_execution, build_execution_target,
    compile_states, resolve_production_problem, solve_execution_portfolio,
)


def rebalance_inputs(max_trades=1, additional=False):
    """Supply a single decision date in NAV fractions, including the cash account."""
    names = ["Exit", "Buy", "Fixed", "Off-cycle", "Small", "Cash"]
    current = pd.Series([.04, .30, .20, .20, .21, .05], index=names)
    model = pd.Series([0., .34, .23, .16, .22, .05], index=names)
    allowed = pd.Series(True, index=names)
    allowed["Off-cycle"] = False
    covariance = pd.DataFrame(np.diag([.04] * 5 + [0.]), index=names, columns=names)

    # Share the very same limits and asset-by-group loadings across both steps.
    lower, upper = pd.Series(0., index=names), pd.Series(1., index=names)
    lower["Cash"], upper["Cash"] = .05, .10
    group = GroupLowerUpperConstraints(
        group_loadings=pd.DataFrame({"Noncash": [1., 1., 1., 1., 1., 0.]}, index=names),
        group_min_allocation=pd.Series({"Noncash": .90}),
        group_max_allocation=pd.Series({"Noncash": .95}),
    )
    constraints = Constraints(min_weights=lower, max_weights=upper,
                              group_lower_upper_constraints=group)
    config = MatchedExecutionPolicyConfig(
        max_trades=max_trades, add_mandatory_trades_to_max_trades=additional,
        material_trade_threshold=.02, small_trade_cutoff=.01,
        small_trade_cutoff_by_asset_class=None, tre_weight_by_asset_class={"Risk": 1.},
    )
    table = build_execution_target(
        current_weights=current, model_weights=model, config=config,
        previous_model_weights=current.copy(),  # Only in this example, to create a model exit.
        settlement_cash_asset="Cash", rebalancing_allowed=allowed,
        mandatory_trades=MandatoryTrades(hard_target={"Fixed": .20}),
        required_min_weights=lower, required_max_weights=upper,
        group_loadings=group.group_loadings, group_min=group.group_min_allocation,
        group_max=group.group_max_allocation,
    )
    return table, constraints, covariance, config


def opportunities(problem, table):
    """Explain local permissions from OP's states, separately from the actual decision."""
    rows = []
    for i, states in enumerate(compile_states(problem)):
        row = table.loc[problem.names[i]]
        moves = [s for s in states if s.ticket]
        optional = i != problem.cash and not problem.mandatory[i] and bool(moves)
        if i == problem.cash:
            reason = "settlement cash"
        elif problem.mandatory[i]:
            reason = problem.categories[i]
        elif row.pinned_instruction:
            reason = "fixed instruction"
        elif not row.rebalance_cadence_eligible:
            reason = "off cycle"
        elif problem.frozen[i] or not problem.eligible[i]:
            reason = "pinned to base"
        elif not moves:
            reason = "no trade fits"
        else:
            reason = "selected" if row.selected_trade else "eligible, not selected"
        rows.append(dict(
            candidate=row.trade_candidate, eligible=problem.eligible[i], frozen=problem.frozen[i],
            lower_pct=100 * problem.lower[i], upper_pct=100 * problem.upper[i],
            optional_move=optional, reason=reason,
        ))
    return pd.DataFrame(rows, index=problem.names)


def order_list(problem, result):
    """Extract both kinds of noncash orders after confirming alignment and delivery."""
    if not result.accepted or not result.compliant:
        raise ValueError("Only accepted and compliant deliveries can be released")
    table = result.trade_table
    if tuple(table.index) != problem.names or not result.weights.index.equals(table.index):
        raise ValueError("Instrument labels must align with the audited problem")
    weights = result.weights.to_numpy()
    audit = audit_execution(problem, weights)
    if not audit["passed"]:
        raise ValueError(f"Independent audit failed: {audit['violations']}")
    # selected_trade excludes mandatory orders. Reconcile the actual signed legs.
    if (not np.array_equal(table.executed_trade, weights - problem.current)
            or not np.array_equal(table.mandatory_trade, problem.mandatory)):
        raise ValueError("Trade table disagrees with the audited portfolio")
    traded = table.executed_trade.abs() > problem.rules.zero_tolerance
    noncash = np.arange(len(problem.names)) != problem.cash
    orders = table.loc[traded & noncash, [
        "mandatory_trade", "mandatory_category", "executed_trade",
    ]].copy()
    orders.insert(0, "side", np.where(orders.executed_trade > 0, "Buy", "Sell"))
    orders["final_weight"] = result.weights.loc[orders.index]
    orders["model_gap"] = orders.final_weight - table.loc[orders.index, "raw_model_weight"]
    return orders


def trade_table(problem, solved):
    """Show percentage weights and signed changes relative to the starting holdings."""
    return pd.DataFrame({
        "current_pct": 100 * problem.current, "base_pct": 100 * problem.base,
        "target_pct": 100 * problem.target, "execution_pct": 100 * solved.weights,
        "trade_pct": 100 * (solved.weights - problem.current),
        "model_gap_pct": 100 * (solved.weights - problem.target),
    }, index=problem.names)


def delivery_row(method, problem, solved, seconds):
    """Independently audit delivery and read risk and objective from OP diagnostics."""
    audit = audit_execution(problem, solved.weights)
    if not audit["passed"]:
        raise RuntimeError(f"{method} delivered no valid portfolio: {audit}")
    info = solved.diagnostics
    return dict(
        method=method, status=solved.status, audited=True,
        objective=info["scored_objective"], annual_te_bp=info["annual_te_bp"],
        cost_term=info["trade_cost_value"], tickets=audit["tickets"],
        mandatory=audit["mandatory_tickets"], discretionary=audit["discretionary_tickets"],
        turnover_pct=100 * audit["gross_noncash_turnover"], elapsed_s=seconds,
    )


class Locals(Enum):
    """Identify the example accepted by run_local."""
    TRADE_LIST = 1


def run_local(local: Locals):
    """Compare one total ticket with one discretionary ticket plus the forced sale."""
    if local is not Locals.TRADE_LIST:
        raise ValueError(f'Unknown local case: {local}')
    for additional in (False, True):
        inputs = rebalance_inputs(max_trades=1, additional=additional)
        # This preview exposes the bounds for teaching. This case needs no repair.
        # The actual lifecycle solve below performs its own common preparation.
        problem, _ = resolve_production_problem(*inputs)
        if not audit_execution(problem, problem.base)["passed"]:
            raise ValueError("This walkthrough requires an already feasible funded base")
        result = solve_execution_portfolio(*inputs)
        orders = order_list(problem, result)
        table = result.trade_table
        info = table.attrs["execution"]
        audit = info["audit"]
        chosen = "ranked" if info["engine"] == "ranked_audited_fallback" else "primary"
        metrics = info[chosen]["diagnostics"]
        print(f"\nOne {'discretionary' if additional else 'total'} ticket, "
              f"effective cap {problem.rules.ticket_cap}")
        print(f"Engine: {info['engine']}. Fallback reason: {info['fallback_reason']}")
        if not additional:
            print("\n1. Funding from compulsory trades (weights in % of NAV)")
            columns = ["current_weight", "previous_model_weight", "raw_model_weight",
                       "effective_model_weight", "original_base_weight", "base_weight"]
            funding = (100 * table[columns]).round(4)
            funding.columns = ["current", "prior", "model", "effective", "orig_base", "base"]
            funding["instruction"] = table.execution_instruction
            funding["reason"] = table.mandatory_reason
            print(funding.to_string())
        print("\n2. Local trade opportunities and decision")
        print(opportunities(problem, table).round(4).to_string())
        print("\n3. Audited orders (% of NAV)")
        display = orders.copy()
        for column in ("executed_trade", "final_weight", "model_gap"):
            display[column] = 100 * orders[column]
        print(display.round(4).to_string())
        print("\nReconciliation including cash (% of NAV)")
        print(trade_table(problem, result).round(4).to_string())
        print(f"Investment {result.weights.sum():.2%}, "
              f"noncash {(problem.groups @ result.weights.to_numpy())[0]:.2%} (90–95%), "
              f"cash {result.weights['Cash']:.2%} (5–10%)")
        print(f"Mandatory {audit['mandatory_tickets']}, discretionary "
              f"{audit['discretionary_tickets']}, below minimum with exemption "
              f"{audit['subminimum_exempt_tickets']}, "
              f"gross turnover {audit['gross_noncash_turnover']:.2%}")
        print(f"Annual tracking error {metrics['annual_te_bp']:.2f} bp, "
              f"objective {metrics['scored_objective']:.8f}, audit {audit['passed']}, "
              f"violations {audit['violations']}")


if __name__ == '__main__':
    run_local(local=Locals.TRADE_LIST)
