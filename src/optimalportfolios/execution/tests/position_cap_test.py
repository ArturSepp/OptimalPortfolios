"""Optional cap on noncash holdings for Exact and Kernel Execution.

The enumeration reference sizes every state combination of the capped domain
with the cap field removed, then filters by the audit with the cap. It never
uses the model row it checks.
"""
from dataclasses import fields, replace
from itertools import product
from types import SimpleNamespace

import cvxpy as cp
import numpy as np
import pandas as pd
import pytest

from optimalportfolios import Constraints, GroupLowerUpperConstraints
from optimalportfolios.execution import (
    ExecutionPolicyConfig, ExecutionProblem, ExecutionRules, KernelConfig,
    MatchedExecutionPolicyConfig, RankedExecutionPolicyConfig, apply_position_cap,
    audit_execution, build_execution_target, compile_states, prepare_common_execution,
    solve_execution_portfolio, solve_ranked_execution_portfolio, wrapper_exact_execution,
    wrapper_kernel_execution,
)
from optimalportfolios.execution import policy as primary
from optimalportfolios.execution import production
from optimalportfolios.execution import schema as s
from optimalportfolios.execution.domain import TradeState, held_state, variance
from optimalportfolios.execution.lifecycle import RiskBudgetExecutionLifecycleConfig
from optimalportfolios.execution.model import build_model, solve_qp

NAMES = ('a', 'b', 'c', 'd', 'e', 'cash')
VOL = np.array([.20, .20, .10, .30, .20, 0.])
COV = np.diag(.7 * VOL ** 2) + .3 * np.outer(VOL, VOL)
CAP = 3
NATIVE = pytest.mark.skipif('MOSEK' not in cp.installed_solvers(),
                            reason='Optional native backend unavailable')


def book(current, target, ticket_cap=None, floor=.02):
    """Return a corridor book between current and target with one holding floor."""
    current, target = np.asarray(current, float), np.asarray(target, float)
    return ExecutionProblem(
        names=NAMES, cash=5, current=current, base=current, target=target,
        lower=np.r_[np.minimum(current, target)[:-1], 0.],
        upper=np.r_[np.maximum(current, target)[:-1], 1.],
        full_lower=np.zeros(6), full_upper=np.r_[np.full(5, .3), 1.],
        groups=np.zeros((0, 6)), group_lower=np.zeros(0), group_upper=np.zeros(0),
        mandatory=np.zeros(6, bool), categories=('',) * 6, eligible=np.ones(6, bool),
        frozen=np.zeros(6, bool),
        rules=ExecutionRules(minimum_ticket=.01, holding_floor=np.r_[np.full(5, floor), 0.],
                             ticket_cap=ticket_cap),
        covariance=COV)


def at_cap_with_entry():
    """Three holdings at the cap; entering d lowers tracking variance most."""
    return book([.20, .20, .10, 0., 0., .50], [.22, .22, .11, .15, 0., .30])


def above_cap():
    """Five holdings, all below target, against a cap of three."""
    return book([.20, .20, .10, .05, .05, .40], [.24, .24, .12, .08, .08, .24])


def zero_split():
    """Three holdings at the cap and no floor: c can be sold to zero inside its sale interval."""
    return book([.20, .20, .05, 0., 0., .55], [.22, .22, 0., .15, .10, .31], floor=0.)


CASES = {'at_cap_with_entry': at_cap_with_entry, 'above_cap': above_cap,
         'zero_split': zero_split}


def enumerate_capped(capped):
    """Return the best variance over all state combinations, by three verdicts.

    The cases are the compiled states of the domain with the cap field removed.
    Each interval that contains zero and positive weights adds one case that
    fixes the name at zero; the case is written here, not taken from the
    compiler. ``capped`` and ``open`` filter by the audit with and without the
    cap. ``labelled`` counts each case held when it reaches above zero and omits
    the added cases: the count before zero was a state of its own.
    """
    open_domain = replace(capped, rules=replace(capped.rules, position_cap=None))
    states = compile_states(open_domain)
    noncash = [i for i in range(len(NAMES)) if i != capped.cash]
    cases = {i: [(state.lower, state.upper, False) for state in states[i]]
             + [(0., 0., True) for state in states[i] if state.lower <= 0. < state.upper]
             for i in noncash}
    best = {key: (np.inf, None) for key in ('capped', 'open', 'labelled')}
    for combination in product(*(cases[i] for i in noncash)):
        x = cp.Variable(len(NAMES))
        rows = [cp.sum(x) == capped.investment,
                x[capped.cash] >= capped.lower[capped.cash],
                x[capped.cash] <= capped.upper[capped.cash]]
        for i, (lower, upper, _) in zip(noncash, combination):
            rows += [x[i] >= lower, x[i] <= upper]
        graph = cp.Problem(cp.Minimize(1e4 * cp.quad_form(x - capped.target, COV)), rows)
        graph.solve(solver='CLARABEL', tol_feas=1e-10, tol_gap_abs=1e-10, tol_gap_rel=1e-10)
        if x.value is None:
            continue
        weights = x.value.copy()
        value = variance(capped, weights)
        labels = sum(upper > 1e-8 for _, upper, _ in combination)
        verdicts = dict(
            capped=audit_execution(capped, weights)['passed'],
            open=audit_execution(open_domain, weights)['passed'],
            labelled=(audit_execution(capped, weights)['passed']
                      and labels <= capped.rules.position_cap
                      and not any(added for _, _, added in combination)))
        for key, passed in verdicts.items():
            if passed and value < best[key][0]:
                best[key] = (value, weights)
    return best


@NATIVE
@pytest.mark.parametrize('case', sorted(CASES))
def test_exact_matches_enumeration_under_binding_cap(case):
    """Exact Execution delivers the enumerated optimum of the capped domain."""
    capped = apply_position_cap(CASES[case](), CAP)
    enumerated = enumerate_capped(capped)
    (best, reference), (open_best, open_weights) = enumerated['capped'], enumerated['open']
    base_audit = audit_execution(capped, capped.base)
    if case == 'above_cap':
        assert base_audit['violations'] == ['position_cap'] and base_audit['holdings'] == 5
    else:
        assert base_audit['passed'] and base_audit['holdings'] == CAP
    # The cap binds: without it the optimum holds more names at lower variance.
    assert audit_execution(capped, open_weights)['holdings'] > CAP and open_best < best
    solved = wrapper_exact_execution(capped, 'CORRIDOR', time_limit_s=30., threads=1)
    audit = audit_execution(capped, solved.weights)
    assert solved.status == 'audited_incumbent' and audit['passed']
    assert audit['holdings'] <= CAP
    assert abs(variance(capped, solved.weights) - best) <= 1e-4 * best
    if case == 'at_cap_with_entry':
        # The entry displaces an existing holding instead of being refused.
        assert solved.weights[3] > .1 and reference[3] > .1
        assert solved.weights[2] == pytest.approx(0., abs=1e-8)
    if case == 'zero_split':
        # c is sold to zero inside its interval, which frees the slot for d.
        assert solved.weights[2] == pytest.approx(0., abs=1e-8)
        assert solved.weights[3] == pytest.approx(.15, abs=1e-6)
        assert solved.weights[0] == pytest.approx(.22, abs=1e-6)


def test_zero_split_enumeration_numbers():
    """The enumeration gives 4.0000e-4 with zero as a state, 2.6970e-3 by interval labels."""
    enumerated = enumerate_capped(apply_position_cap(zero_split(), CAP))
    best, weights = enumerated['capped']
    assert best == pytest.approx(4.0000e-4, rel=1e-6)
    np.testing.assert_allclose(weights, [.22, .22, 0., .15, 0., .41], atol=1e-6)
    labelled, labelled_weights = enumerated['labelled']
    assert labelled == pytest.approx(2.6970e-3, abs=5e-8)
    # a and b are interchangeable, so either one exits; c stays at 0.05.
    assert sorted(labelled_weights[:2]) == pytest.approx([0., .22], abs=1e-6)
    assert labelled_weights[2] == pytest.approx(.05, abs=1e-6)


@NATIVE
@pytest.mark.parametrize('case', sorted(CASES))
def test_kernel_delivers_within_cap(case):
    """Kernel Execution inherits the row and returns an audited delivery within the cap."""
    capped = apply_position_cap(CASES[case](), CAP)
    solved = wrapper_kernel_execution(capped, KernelConfig(time_limit_s=30.))
    audit = audit_execution(capped, solved.weights)
    assert solved.status == 'audited_incumbent' and audit['passed']
    assert audit['holdings'] <= CAP


def test_capped_domain_admits_zero_and_excludes_small_sales():
    """Zero is admissible under a cap; a weight between zero and the corridor is not."""
    problem = at_cap_with_entry()
    capped = apply_position_cap(problem, CAP)
    assert capped.provenance['position_cap']['opened'] == ('a', 'b', 'c')
    sold = capped.base.copy()
    sold[2], sold[5] = 0., sold[5] + capped.base[2]
    assert audit_execution(capped, sold)['passed']
    assert audit_execution(capped, sold)['holdings'] == 2
    assert audit_execution(problem, sold)['violations'] == ['bounds']
    small = capped.base.copy()
    small[2], small[5] = .05, small[5] + capped.base[2] - .05
    assert audit_execution(capped, small)['violations'] == ['holding_floor']
    assert min(state.upper for state in compile_states(capped)[2]) == 0.
    assert min(state.lower for state in compile_states(problem)[2]) == pytest.approx(.10)


def test_mandatory_frozen_and_ineligible_names_keep_intervals():
    """Only optional, eligible held names with a zero hard lower bound are opened."""
    problem = above_cap()
    base = problem.base.copy()
    base[4], base[5] = .03, .42
    lower, upper = problem.lower.copy(), problem.upper.copy()
    full_lower, full_upper = problem.full_lower.copy(), problem.full_upper.copy()
    lower[0] = upper[0] = full_lower[0] = full_upper[0] = base[0]
    lower[4] = upper[4] = full_lower[4] = full_upper[4] = base[4]
    full_lower[1] = .05
    problem = replace(problem, base=base, lower=lower, upper=upper, full_lower=full_lower,
                      full_upper=full_upper, frozen=np.r_[True, np.zeros(5, bool)],
                      eligible=np.r_[False, np.ones(5, bool)],
                      mandatory=np.r_[np.zeros(4, bool), True, False],
                      categories=('',) * 4 + ('product_max_sell', ''))
    capped = apply_position_cap(problem, CAP)
    assert capped.provenance['position_cap']['opened'] == ('c', 'd')
    np.testing.assert_array_equal(capped.lower[[0, 1, 4]], problem.lower[[0, 1, 4]])
    assert capped.provenance['position_cap']['zero_states'] == 2


def test_model_row_enters_integer_relaxed_and_fixed_state_graphs():
    """The row counts held labels in every graph and is absent without a cap."""
    capped = apply_position_cap(above_cap(), CAP)
    open_domain = replace(capped, rules=replace(capped.rules, position_cap=None))
    assert (len(build_model(capped).linear_constraints)
            == len(build_model(open_domain).linear_constraints) + 1)
    relaxed = build_model(capped, continuous=True)
    relaxed.optimisation.solve(solver='CLARABEL')
    labels = {i: np.array([held_state(state, 1e-8) for state in capped_states], float)
              for i, capped_states in enumerate(relaxed.states) if i in relaxed.selectors}
    occupancy = sum(labels[i] @ selector.value for i, selector in relaxed.selectors.items())
    assert occupancy <= CAP + 1e-6
    states = compile_states(capped)
    buys = {i: next(j for j, state in enumerate(states[i]) if state.lower > capped.current[i])
            for i in range(5)}
    zeros = {i: next(j for j, state in enumerate(states[i]) if state.upper == 0.)
             for i in range(5)}
    assert solve_qp(build_model(capped, fixed_states=buys)) is None
    within = {**buys, 3: zeros[3], 4: zeros[4]}
    weights = solve_qp(build_model(capped, fixed_states=within))
    assert audit_execution(capped, weights)['passed']
    assert audit_execution(capped, weights)['holdings'] == CAP


def test_cap_splits_zero_from_intervals_containing_it():
    """With a cap the point zero is a state of its own; with None the states are unchanged."""
    capped = apply_position_cap(above_cap(), CAP)
    problem = book(above_cap().current, [.24, .24, .12, 0., 0., .40], floor=0.)
    unfloored = apply_position_cap(problem, CAP)
    assert capped.provenance['position_cap']['zero_containing_intervals'] == 0
    record = unfloored.provenance['position_cap']
    assert record['opened'] == ('a', 'b', 'c')
    assert record['zero_containing_intervals'] == 2 and record['zero_states'] == 5
    uncapped = compile_states(replace(unfloored, rules=replace(unfloored.rules,
                                                               position_cap=None)))
    split = compile_states(unfloored)
    assert compile_states(problem)[3] == uncapped[3]
    for i in (3, 4):
        interval = next(state for state in uncapped[i] if state.lower == 0. < state.upper)
        assert held_state(interval, 1e-8) and interval.ticket
        zero = TradeState(0., 0., interval.ticket)
        assert zero not in uncapped[i] and not held_state(zero, 1e-8)
        assert set(split[i]) == set(uncapped[i]) | {zero}
    assert all(split[i] == uncapped[i] for i in (0, 1, 2, 5))


@pytest.mark.parametrize('ticket_cap,expected', [(None, None), (2, 2)])
def test_optional_tickets_follow_the_ticket_rules(ticket_cap, expected):
    """Record unlimited, total-cap and discretionary ticket capacity."""
    capped = apply_position_cap(book(above_cap().current, above_cap().target, ticket_cap), CAP)
    assert capped.provenance['position_cap']['optional_tickets'] == expected


# Production path: lifecycle table, preparation, cap and policy.
ASSETS = pd.Index(['a', 'b', 'c', 'd', 'e', 'Cash'])
COVARIANCE = pd.DataFrame(COV, index=ASSETS, columns=ASSETS)
ENTRY = dict(current=[.20, .20, .10, 0., .05, .45], model=[.22, .22, .11, .15, 0., .30],
             previous=[.22, .22, .11, 0., .05, .40])
ABOVE = dict(current=[.20, .20, .10, .05, .05, .40], model=[.24, .24, .12, .08, .08, .24],
             previous=[.24, .24, .12, .08, .08, .24])


def policy_config(cls=MatchedExecutionPolicyConfig, **kwargs):
    """Return a policy with a 2% holding floor, 1% tickets and SCIPY preparation."""
    if issubclass(cls, RankedExecutionPolicyConfig):
        kwargs.setdefault('preparation_solver', 'SCIPY')
    return cls(tre_weight_by_asset_class={'Risk': 1.}, small_trade_cutoff=.02,
               material_trade_threshold=.01, **kwargs)


def lifecycle(book_inputs, config, allowed=None):
    """Build the lifecycle table and long-only product constraints."""
    table = build_execution_target(
        pd.Series(book_inputs['current'], index=ASSETS),
        pd.Series(book_inputs['model'], index=ASSETS), config,
        previous_model_weights=pd.Series(book_inputs['previous'], index=ASSETS),
        settlement_cash_asset='Cash',
        rebalancing_allowed=None if allowed is None else pd.Series(allowed, index=ASSETS))
    constraints = Constraints(min_weights=pd.Series(0., index=ASSETS),
                              max_weights=pd.Series([.3] * 5 + [1.], index=ASSETS))
    return table, constraints


class Called(Exception):
    """Signal that a solver was reached."""


def solver_called(*args, **kwargs):
    """Fail the test path that must not reach a solver."""
    raise Called


def no_solver(monkeypatch):
    """Make every engine call of both production functions raise ``Called``."""
    monkeypatch.setattr(primary, 'wrapper_exact_execution', solver_called)
    monkeypatch.setattr(primary, 'wrapper_ranked_execution', solver_called)
    monkeypatch.setattr(production, 'wrapper_ranked_execution', solver_called)


def capacity_numbers(record):
    """Return n, P, B, X_m and X_o of a position cap record."""
    return (record['holdings'], record['cap'], record['optional_tickets'],
            record['mandatory_zero_states'], record['optional_zero_states'])


@pytest.mark.parametrize('solve', [solve_execution_portfolio, solve_ranked_execution_portfolio])
@pytest.mark.parametrize('options,allowed,numbers', [
    (dict(max_trades=1, add_mandatory_trades_to_max_trades=True), None, (5, 3, 1, 0, 5)),
    ({}, [False, False, False, True, True, True], (5, 2, None, 0, 2)),
])
def test_unreachable_cap_raises_before_any_solve(monkeypatch, solve, options, allowed, numbers):
    """n - P > X_m + min(B, X_o) fails before Exact or Ranked and reports all five numbers."""
    no_solver(monkeypatch)
    n, cap, tickets, mandatory, optional = numbers
    config = policy_config(position_cap=cap, **options)
    table, constraints = lifecycle(ABOVE, config, allowed)
    with pytest.raises(RuntimeError, match=f'n={n} .*P={cap} .*B={tickets} .*X_m={mandatory} '
                                           f'.*X_o={optional} ') as error:
        solve(table, constraints, COVARIANCE, config)
    record = error.value.diagnostics['position_cap']
    assert capacity_numbers(record) == numbers
    assert record['zero_states'] == mandatory + optional
    pd.testing.assert_frame_equal(error.value.trade_table, table)


def mandatory_sale(zero):
    """Five holdings, one mandatory sale of e and no optional ticket.

    With ``zero`` the corridor of e reaches zero, so e has a zero state; without
    it the corridor stops above zero and every exit needs an optional ticket.
    """
    problem = book(above_cap().current, above_cap().target, ticket_cap=1)
    base, lower, upper = problem.base.copy(), problem.lower.copy(), problem.upper.copy()
    full_lower, full_upper = problem.full_lower.copy(), problem.full_upper.copy()
    base[4], base[5] = .04, .41
    lower[4] = full_lower[4] = 0. if zero else .03
    upper[4] = full_upper[4] = .04
    return replace(problem, base=base, lower=lower, upper=upper, full_lower=full_lower,
                   full_upper=full_upper, mandatory=np.r_[np.zeros(4, bool), True, False],
                   categories=('',) * 4 + ('product_max_sell', ''))


@pytest.mark.parametrize('solve', [solve_execution_portfolio, solve_ranked_execution_portfolio])
def test_mandatory_exit_uses_its_reserved_ticket(monkeypatch, solve):
    """n - P = 1 with B = 0 reaches the solver when a mandatory held name has a zero state."""
    no_solver(monkeypatch)
    config = policy_config(position_cap=4)
    table, constraints = lifecycle(ABOVE, config)
    for module in (primary, production):
        monkeypatch.setattr(module, 'prepare_common_execution',
                            lambda *args, **kwargs: (mandatory_sale(True), {}))
    with pytest.raises(Called):
        solve(table, constraints, COVARIANCE, config)
    for module in (primary, production):
        monkeypatch.setattr(module, 'prepare_common_execution',
                            lambda *args, **kwargs: (mandatory_sale(False), {}))
    with pytest.raises(RuntimeError, match='n=5 .*P=4 .*B=0 .*X_m=0 .*X_o=4 ') as error:
        solve(table, constraints, COVARIANCE, config)
    assert capacity_numbers(error.value.diagnostics['position_cap']) == (5, 4, 0, 0, 4)
    reached = apply_position_cap(mandatory_sale(True), 4).provenance['position_cap']
    assert capacity_numbers(reached) == (5, 4, 0, 1, 4)


def test_reachable_cap_reaches_the_solver(monkeypatch):
    """n - P equal to X_m + min(B, X_o) is left to the solvers."""
    monkeypatch.setattr(primary, 'wrapper_exact_execution', solver_called)
    config = policy_config(position_cap=3, max_trades=2, add_mandatory_trades_to_max_trades=True)
    with pytest.raises(Called):
        solve_execution_portfolio(*lifecycle(ABOVE, config), COVARIANCE, config)


def failed_primary(*args, **kwargs):
    """Force Exact Execution to fail so that Ranked is the only engine."""
    raise RuntimeError('forced primary failure')


def test_ranked_fallback_above_cap_delivers_nothing(monkeypatch):
    """With Exact failing and the base above the cap, the policy raises."""
    monkeypatch.setattr(primary, 'wrapper_exact_execution', failed_primary)
    config = policy_config(position_cap=CAP)
    table, constraints = lifecycle(ABOVE, config)
    with pytest.raises(RuntimeError, match='Ranked fallback rejected') as error:
        solve_execution_portfolio(table, constraints, COVARIANCE, config)
    diagnostics = error.value.diagnostics
    assert diagnostics['ranked']['status'] == 'bounded_abstention'
    assert diagnostics['position_cap']['holdings'] == 5
    assert not diagnostics['ranked']['audit']['passed']


def test_ranked_fallback_within_cap_passes_audit(monkeypatch):
    """With Exact failing and the base within the cap, Ranked delivers an audited book."""
    monkeypatch.setattr(primary, 'wrapper_exact_execution', failed_primary)
    config = policy_config(position_cap=CAP)
    table, constraints = lifecycle(ENTRY, config)
    solved = solve_execution_portfolio(table, constraints, COVARIANCE, config)
    audit = solved.trade_table.attrs['execution']['audit']
    assert solved.outcome.accepted and audit['passed'] and audit['holdings'] <= CAP
    assert solved.trade_table['execution_engine'].iloc[0] == 'ranked_audited_fallback'
    assert solved.trade_table.attrs['execution']['position_cap']['holdings'] == CAP


def test_lifecycle_entry_is_a_candidate_under_a_cap():
    """A cap leaves a new model entry optional and every other rule unchanged."""
    plain, _ = lifecycle(ENTRY, policy_config())
    capped, _ = lifecycle(ENTRY, policy_config(position_cap=CAP))
    assert plain.loc['d', s.MANDATORY_TRADE]
    assert plain.loc['d', s.MANDATORY_CATEGORY] == 'model_entry'
    entry = capped.loc['d']
    assert not entry[s.MANDATORY_TRADE] and entry[s.MANDATORY_CATEGORY] == ''
    assert entry[s.BASE_WEIGHT] == 0. and entry[s.RULE4_TRADE] and entry[s.TRADE_CANDIDATE]
    assert entry[s.MODEL_ENTRY]
    assert capped.loc['e', s.MANDATORY_CATEGORY] == 'model_exit'
    others = (['a', 'b', 'c', 'e'], [s.MANDATORY_TRADE, s.BASE_WEIGHT, s.RULE4_TRADE])
    pd.testing.assert_frame_equal(capped.loc[others], plain.loc[others])


def test_group_minimum_takes_the_optional_entry_through_preparation():
    """A group minimum that only a new entry can carry after a cutoff exit forces the entry.

    The lifecycle table lists the entry as optional. The common preparation repairs
    the group breach of the base through the entry, which makes it compulsory; the
    delivery then meets the group minimum within the cap.
    """
    loadings = pd.DataFrame({'G': [0., 0., 0., 1., 1., 0.]}, index=ASSETS)
    group_min, group_max = pd.Series({'G': .10}), pd.Series({'G': 1.})
    config = policy_config(position_cap=4)
    table = build_execution_target(
        pd.Series([.20, .20, .10, 0., .015, .485], index=ASSETS),
        pd.Series([.22, .22, .11, .15, .01, .29], index=ASSETS), config,
        previous_model_weights=pd.Series([.22, .22, .11, 0., .015, .435], index=ASSETS),
        settlement_cash_asset='Cash', group_loadings=loadings, group_min=group_min,
        group_max=group_max)
    assert table.loc['e', s.MANDATORY_CATEGORY] == 'small_cutoff'
    assert table.loc['d', s.MODEL_ENTRY] and not table.loc['d', s.MANDATORY_TRADE]
    assert table.loc['d', s.BASE_WEIGHT] == 0.
    constraints = Constraints(
        min_weights=pd.Series(0., index=ASSETS),
        max_weights=pd.Series([.3] * 5 + [1.], index=ASSETS),
        group_lower_upper_constraints=GroupLowerUpperConstraints(
            group_loadings=loadings, group_min_allocation=group_min,
            group_max_allocation=group_max))
    solved = solve_execution_portfolio(table, constraints, COVARIANCE, config)
    record = solved.trade_table.attrs['execution']
    preparation = record['preparation']
    assert preparation['original_audit']['violations'] == ['groups']
    assert [repair['name'] for repair in preparation['repairs']] == ['d']
    assert solved.trade_table.loc['d', s.MANDATORY_CATEGORY] == 'compulsory_saa_funding_repair'
    assert record['position_cap']['holdings'] == 4
    weights = np.asarray(solved.weights, float)
    audit = record['audit']
    assert solved.outcome.accepted and audit['passed'] and audit['holdings'] <= 4
    assert weights[3] > .09 and weights[4] == pytest.approx(0., abs=1e-8)
    assert weights[[3, 4]].sum() >= .10 - 1e-6


def test_lifecycle_without_cap_accepts_consumer_config_without_field():
    """A consumer configuration without the field yields the uncapped table."""
    config = policy_config(ExecutionPolicyConfig)
    consumer = SimpleNamespace(**{item.name: getattr(config, item.name)
                                  for item in fields(config) if item.name != 'position_cap'})
    assert not hasattr(consumer, 'position_cap')
    pd.testing.assert_frame_equal(lifecycle(ENTRY, consumer)[0], lifecycle(ENTRY, config)[0])


@pytest.mark.parametrize('value', [0, -1, True, np.bool_(True), 1.5, '3'])
def test_invalid_cap_values_are_rejected(value):
    """Caps must be positive integers in the rules, the configuration and the function."""
    with pytest.raises(ValueError, match='Position cap'):
        ExecutionRules(position_cap=value)
    with pytest.raises(ValueError, match='Position cap'):
        policy_config(ExecutionPolicyConfig, position_cap=value)
    with pytest.raises(ValueError, match='Position cap'):
        policy_config(RankedExecutionPolicyConfig, position_cap=value)
    with pytest.raises(ValueError, match='Position cap'):
        apply_position_cap(above_cap(), value)


def test_valid_and_unsupported_caps():
    """Integer types normalise; None, a repeated cap and unqualified domains are refused."""
    assert ExecutionRules(position_cap=np.int64(4)).position_cap == 4
    assert type(ExecutionRules(position_cap=np.int64(4)).position_cap) is int
    with pytest.raises(ValueError, match='positive integer'):
        apply_position_cap(above_cap(), None)
    capped = apply_position_cap(above_cap(), CAP)
    with pytest.raises(ValueError, match='already carries'):
        apply_position_cap(capped, CAP)
    with pytest.raises(ValueError, match='apply_position_cap'):
        prepare_common_execution(capped, solver='SCIPY')
    with pytest.raises(ValueError, match='CORRIDOR'):
        build_model(capped, 'FULL')
    with pytest.raises(ValueError, match='position cap'):
        RiskBudgetExecutionLifecycleConfig(
            tre_weight_by_asset_class={'Risk': 1.}, execution_tre_budget=.005,
            target_band_tight_by_asset_class={'Risk': 0.},
            target_band_wide_by_asset_class={'Risk': .01}, position_cap=CAP)


def test_default_audit_reports_holdings_without_a_verdict_change():
    """Without a cap the audit only adds the holdings count."""
    problem = above_cap()
    audit = audit_execution(problem, problem.base)
    assert audit['passed'] and audit['violations'] == [] and audit['holdings'] == 5
    assert ExecutionRules().position_cap is None
