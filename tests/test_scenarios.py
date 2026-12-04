"""Frozen acceptance tests for WP16: scenario sweeps (opoise.scenarios).

Copy byte-for-byte to tests/test_scenarios.py. A test that looks wrong is reported to the
planner, never edited. Every problem is small and synthetic.
"""
import dataclasses
import subprocess
import sys
import warnings

import numpy as np
import pytest

import opoise
from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    AssetCost,
    Budget,
    GroupRiskCap,
    Problem,
    RiskCap,
    RiskTerm,
    ScenarioRecord,
    ScenarioResults,
    SolverSettings,
    TransactionCostModel,
    TransactionCostTerm,
    Turnover,
    apply_scenario,
    portfolio_risk,
    run_scenarios,
    scenario_frontier,
    solve,
    synthetic_data,
)
from opoise.scenarios import METRICS

TIGHT = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
DATA = synthetic_data(n_assets=12, n_factors=3, n_sectors=3, seed=3)
IDS = DATA.universe.ids()
ALPHA = AlphaSignal(values={i: 0.002 * ((k * 5) % 7 - 3) for k, i in enumerate(IDS)})
W0 = {i: 1 / 12 for i in IDS}
TURN = "constraints[turnover].limit"
TE = "constraints[te].limit"
NAMES = "budget, long_only, turnover, te, sector_cap"


def base_problem(**overrides):
    kw = {
        "universe": DATA.universe,
        "risk_model": DATA.risk_model,
        "benchmark": DATA.benchmark,
        "alpha": ALPHA,
        "initial_holdings": W0,
        "objective": [AlphaTerm(scale=1.0), RiskTerm(aversion=5.0, active=True)],
        "constraints": [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0, upper=0.3),
            Turnover(name="turnover", limit=0.5),
            RiskCap(name="te", active=True, limit=0.05),
            GroupRiskCap(name="sector_cap", attribute="sector", caps={"S0": 0.3, "S1": 0.3, "S2": 0.3}),
        ],
        "settings": SolverSettings(solver_options=TIGHT),
    }
    kw.update(overrides)
    return Problem(**kw)


def comparable(results):
    """Everything that must not depend on n_jobs: all fields except the solver clock."""
    out = []
    for r in results:
        metrics = {k: v for k, v in r.metrics().items() if k != "solve_seconds"}
        full = r.result.model_dump(exclude={"solve_seconds"}) if r.result is not None else None
        out.append((r.index, r.params, r.status, r.message, metrics, full))
    return out


@pytest.fixture
def solve_counter(monkeypatch):
    """Count calls of opoise.optimize.solve (the sweep must look it up at call time)."""
    from opoise import optimize

    real = optimize.solve
    calls = []

    def counting(problem):
        calls.append(problem)
        return real(problem)

    monkeypatch.setattr(optimize, "solve", counting)
    return calls


# ------------------------------------------------------------------ T1, T2 input forms

def test_t1_dict_of_lists_is_a_cartesian_product_in_order():
    base = base_problem()
    res = run_scenarios(base, {TURN: [0.3, 0.6], TE: [0.04, 0.05, 0.06]})
    assert isinstance(res, ScenarioResults)
    assert len(res) == 6 and res.n_requested == 6 and res.interrupted is False
    assert [r.index for r in res] == list(range(6))
    # first key slowest, last key fastest (itertools.product order)
    assert [(r.params[TURN], r.params[TE]) for r in res] == [
        (0.3, 0.04), (0.3, 0.05), (0.3, 0.06), (0.6, 0.04), (0.6, 0.05), (0.6, 0.06)]
    assert all(list(r.params) == [TURN, TE] for r in res)
    assert all(r.status == "optimal" for r in res)
    # the parameter really reached the solve: the turnover limit binds at 0.3, not at 0.6 for a loose cap
    assert res[0].turnover <= 0.3 + 1e-6
    assert res[5].turnover > res[0].turnover
    assert res[2].result.diagnostics.active.total_risk <= 0.06 + 1e-6
    # indexing, iteration and the solved filter
    assert res[3].index == 3 and [r.index for r in res[1:3]] == [1, 2]
    assert [r.index for r in res.solved()] == list(range(6))


def test_t1b_numpy_arrays_tuples_and_ranges_are_values_and_come_back_as_python_numbers():
    base = base_problem()
    res = run_scenarios(base, {TURN: np.linspace(0.3, 0.5, 3), TE: (0.04, 0.05)})
    assert len(res) == 6
    assert [r.params[TURN] for r in res] == pytest.approx([0.3, 0.3, 0.4, 0.4, 0.5, 0.5])
    assert all(type(r.params[TURN]) is float for r in res)
    res = run_scenarios(base, {"constraints[long_only].upper": range(1, 3)})
    assert [r.params["constraints[long_only].upper"] for r in res] == [1, 2]


def test_t2_explicit_list_runs_exactly_the_given_scenarios():
    base = base_problem()
    scenarios = [
        {TURN: 0.3, TE: 0.04},
        {},                                   # the base problem unchanged
        {TE: 0.06},                           # a different key set is fine
        {TURN: np.float64(0.4)},
    ]
    res = run_scenarios(base, scenarios)
    assert len(res) == 4 and res.n_requested == 4          # no product
    assert [r.index for r in res] == [0, 1, 2, 3]
    assert [r.params for r in res] == [{TURN: 0.3, TE: 0.04}, {}, {TE: 0.06}, {TURN: 0.4}]
    assert type(res[3].params[TURN]) is float
    # the empty scenario is the base problem: same objective as a direct solve
    direct = solve(base)
    assert res[1].objective_value == pytest.approx(direct.objective_value, rel=1e-9, abs=1e-12)
    assert res[1].result.weights == pytest.approx(direct.weights, abs=1e-7)


# ------------------------------------------------------------------ T3 addressing

def two_same_type():
    return base_problem(constraints=[
        Budget(name="budget"),
        AssetBounds(name="long_only", lower=0.0, upper=0.3),
        RiskCap(name="te_total", active=True, limit=0.05),
        RiskCap(name="te_style", active=True, limit=0.03, factors=["STYLE1"]),
        Turnover(name="turnover", limit=0.5),
    ])


def test_t3_constraint_is_addressed_by_name_even_with_two_of_the_same_type():
    base = two_same_type()
    changed = apply_scenario(base, {"constraints[te_style].limit": 0.02})
    by_name = {c.name: c for c in changed.constraints}
    assert by_name["te_style"].limit == 0.02 and by_name["te_total"].limit == 0.05
    assert by_name["te_style"].factors == ["STYLE1"]
    changed = apply_scenario(base, {"constraints[te_total].limit": 0.07})
    by_name = {c.name: c for c in changed.constraints}
    assert by_name["te_total"].limit == 0.07 and by_name["te_style"].limit == 0.03
    # the constraint order is kept
    assert [c.name for c in changed.constraints] == [c.name for c in base.constraints]


@pytest.mark.parametrize("key, value, read", [
    (TURN, 0.25, lambda p: next(c for c in p.constraints if c.name == "turnover").limit),
    ("constraints[long_only].upper", 0.2, lambda p: next(c for c in p.constraints if c.name == "long_only").upper),
    ("constraints[sector_cap].caps[S1]", 0.2, lambda p: next(c for c in p.constraints if c.name == "sector_cap").caps),
    ("objective[1].aversion", 9.0, lambda p: p.objective[1].aversion),
    ("objective[risk].aversion", 9.0, lambda p: p.objective[1].aversion),     # tag, unique
    ("objective[alpha].scale", 2.0, lambda p: p.objective[0].scale),
    ("settings.binding_tol", 1e-4, lambda p: p.settings.binding_tol),
    ("settings.solver_options[tol_feas]", 1e-8, lambda p: p.settings.solver_options),
    ("initial_holdings[" + IDS[0] + "]", 0.0, lambda p: p.initial_holdings[IDS[0]]),
])
def test_t3b_addressing_forms(key, value, read):
    base = base_problem()
    changed = apply_scenario(base, {key: value})
    got = read(changed)
    if isinstance(got, dict):
        assert value in got.values()
    else:
        assert got == value


def test_t3c_a_whole_constraint_can_be_replaced_by_a_dict():
    base = base_problem()
    changed = apply_scenario(base, {"constraints[turnover]": {"type": "turnover", "name": "turnover", "limit": 0.2}})
    assert changed.constraints[2] == Turnover(name="turnover", limit=0.2)


def test_t3d_constraint_names_may_contain_dots_and_digits():
    base = base_problem(constraints=[
        Budget(name="budget"),
        Turnover(name="to.1:a-b", limit=0.5),
        AssetBounds(name="7", lower=0.0, upper=0.4),
    ])
    changed = apply_scenario(base, {"constraints[to.1:a-b].limit": 0.3, "constraints[7].upper": 0.35})
    assert changed.constraints[1].limit == 0.3 and changed.constraints[2].upper == 0.35


# ------------------------------------------------------------------ T4 path errors (raised before any solve)

def err(msg):
    import re
    return "^" + re.escape(msg) + "$"


PROBLEM_FIELDS = "universe, risk_model, initial_holdings, benchmark, objective, constraints, settings, alpha, transaction_costs"


@pytest.mark.parametrize("key, message", [
    ("constraints[nope].limit", f"scenarios: key 'constraints[nope].limit': no constraint named 'nope' (constraints: {NAMES})"),
    ("constraints[turnover].lmit",
     "scenarios: key 'constraints[turnover].lmit': unknown field 'lmit' on Turnover (fields: name, soft, priority, type, limit)"),
    ("turnover.limit", f"scenarios: key 'turnover.limit': unknown field 'turnover' on Problem (fields: {PROBLEM_FIELDS})"),
    ("objective[zzz].scale", "scenarios: key 'objective[zzz].scale': no objective term 'zzz' (terms: 0:alpha, 1:risk)"),
    ("objective[9].scale", "scenarios: key 'objective[9].scale': index 9 of 'objective' is out of range (0..1)"),
    ("constraints[sector_cap].caps[S9]",
     "scenarios: key 'constraints[sector_cap].caps[S9]': no key 'S9' in 'caps' (keys: S0, S1, S2)"),
    ("constraints[turnover].limit[0]", "scenarios: key 'constraints[turnover].limit[0]': cannot select '[0]' inside a float"),
    ("settings.solver.x", "scenarios: key 'settings.solver.x': cannot address field 'x' inside a str"),
    ("transaction_costs.default", "scenarios: key 'transaction_costs.default': 'transaction_costs' is None; nothing to address inside it"),
    ("constraints[turnover", "scenarios: key 'constraints[turnover': malformed path (expected e.g. constraints[name].limit)"),
    ("constraints[].limit", "scenarios: key 'constraints[].limit': malformed path (expected e.g. constraints[name].limit)"),
    ("constraints[turnover]limit", "scenarios: key 'constraints[turnover]limit': malformed path (expected e.g. constraints[name].limit)"),
    ("", "scenarios: key '': malformed path (expected e.g. constraints[name].limit)"),
    ("turnover limit", "scenarios: key 'turnover limit': malformed path (expected e.g. constraints[name].limit)"),
])
def test_t4_unknown_or_malformed_paths_raise_before_any_solve(solve_counter, key, message):
    base = base_problem()
    with pytest.raises(ValueError, match=err(message)):
        run_scenarios(base, {key: [0.1, 0.2]})
    with pytest.raises(ValueError, match=err(message)):
        run_scenarios(base, [{TE: 0.04}, {key: 0.1}])          # an explicit list is checked in full first
    with pytest.raises(ValueError, match=err(message)):
        apply_scenario(base, {key: 0.1})
    assert solve_counter == []


def test_t4b_ambiguous_objective_tag_is_an_error_and_the_index_is_the_way_out():
    base = base_problem(objective=[AlphaTerm(scale=1.0), RiskTerm(aversion=5.0, active=True), RiskTerm(aversion=1.0)])
    with pytest.raises(ValueError, match=err(
            "scenarios: key 'objective[risk].aversion': ambiguous objective term 'risk' (indices 1, 2); use objective[<index>]")):
        apply_scenario(base, {"objective[risk].aversion": 2.0})
    changed = apply_scenario(base, {"objective[2].aversion": 2.0})
    assert [t.aversion for t in changed.objective[1:]] == [5.0, 2.0]
    changed = apply_scenario(base, {"objective[alpha].scale": 3.0})     # a unique tag still works
    assert changed.objective[0].scale == 3.0


def test_t4c_overlapping_keys_are_an_error():
    base = base_problem()
    with pytest.raises(ValueError, match=err(
            "scenarios: keys 'constraints[sector_cap].caps' and 'constraints[sector_cap].caps[S1]' address overlapping parameters")):
        run_scenarios(base, {"constraints[sector_cap].caps": [{"S0": 0.3, "S1": 0.3, "S2": 0.3}],
                             "constraints[sector_cap].caps[S1]": [0.2]})
    with pytest.raises(ValueError, match=err(
            "scenarios: keys 'objective[1].aversion' and 'objective[risk].aversion' address overlapping parameters")):
        apply_scenario(base, {"objective[1].aversion": 1.0, "objective[risk].aversion": 2.0})
    # the same key in two different scenarios of an explicit list is not an overlap
    assert len(run_scenarios(base, [{TE: 0.04}, {TE: 0.05}])) == 2


# ------------------------------------------------------------------ T5 base problem unchanged, validated copies

def test_t5_the_base_problem_is_never_mutated():
    base = base_problem()
    before = base.model_dump()
    caps_before = dict(next(c for c in base.constraints if c.name == "sector_cap").caps)
    changed = apply_scenario(base, {TURN: 0.2, TE: 0.03, "objective[risk].aversion": 9.0, "constraints[sector_cap].caps[S1]": 0.2})
    assert changed is not base
    assert base.model_dump() == before
    assert next(c for c in base.constraints if c.name == "sector_cap").caps == caps_before
    assert next(c for c in changed.constraints if c.name == "sector_cap").caps is not next(
        c for c in base.constraints if c.name == "sector_cap").caps
    run_scenarios(base, {TURN: [0.2, 0.4], TE: [0.03, 0.05]})
    assert base.model_dump() == before
    # the copy is the problem a user would have built by hand
    by_hand = base_problem(
        objective=[AlphaTerm(scale=1.0), RiskTerm(aversion=9.0, active=True)],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0, upper=0.3),
            Turnover(name="turnover", limit=0.2),
            RiskCap(name="te", active=True, limit=0.03),
            GroupRiskCap(name="sector_cap", attribute="sector", caps={"S0": 0.3, "S1": 0.2, "S2": 0.3}),
        ])
    assert changed == by_hand and changed.model_dump() == by_hand.model_dump()


def test_t5b_a_scenario_is_a_validated_copy_so_cross_field_rules_still_hold():
    base = base_problem()
    with pytest.raises(Exception) as caught:
        apply_scenario(base, {TURN: -0.1})
    assert type(caught.value).__name__ == "ValidationError"
    # a rule that lives in Problem (not in the constraint): a soft constraint next to a share cap, unknown asset in holdings
    with pytest.raises(Exception) as caught:
        apply_scenario(base, {"initial_holdings": {"NOPE": 1.0}})
    assert "initial_holdings: unknown asset 'NOPE'" in str(caught.value)


# ------------------------------------------------------------------ T6 failure isolation

def test_t6_invalid_value_is_recorded_and_the_sweep_goes_on():
    res = run_scenarios(base_problem(), {TURN: [0.3, -0.1, 0.5]})
    assert [r.status for r in res] == ["optimal", "error", "optimal"]
    bad = res[1]
    assert bad.message.startswith("ValidationError: ") and "greater than or equal to 0" in bad.message
    assert bad.result is None and bad.objective_value is None and bad.solved is False
    assert all(getattr(bad, m) is None for m in METRICS)
    assert res.interrupted is False and len(res) == 3 and bad.params == {TURN: -0.1}


def test_t6b_infeasible_scenario_is_recorded_with_its_message():
    # one asset above the cap at the start: to get under the 0.5 asset cap the trades must sum to 1.0
    first = IDS[0]
    start = {i: 0.0 for i in IDS}
    start[first] = 1.0
    base = base_problem(initial_holdings=start, constraints=[
        Budget(name="budget"), AssetBounds(name="long_only", lower=0.0, upper=0.5), Turnover(name="turnover", limit=1.5)])
    res = run_scenarios(base, {TURN: [0.5, 1.5, 2.0]})
    assert [r.status for r in res] == ["infeasible", "optimal", "optimal"]
    bad = res[0]
    assert bad.message != "" and "turnover" in bad.message
    assert bad.result is not None and bad.result.status == "infeasible"
    assert bad.objective_value is None and bad.turnover is None and bad.active_risk is None and bad.n_holdings is None
    assert bad.solved is False and res[1].solved is True
    assert [r.index for r in res.solved()] == [1, 2]


def test_t6c_a_solver_that_cannot_take_the_problem_is_an_error_record():
    res = run_scenarios(base_problem(), {"settings.solver": ["CLARABEL", "OSQP"]})
    assert [r.status for r in res] == ["optimal", "error"]
    assert res[1].message.startswith("SolverCapabilityError: ")


def test_t6d_any_exception_inside_a_scenario_is_a_record(monkeypatch):
    from opoise import optimize

    real = optimize.solve
    state = {"n": 0}

    def flaky(problem):
        state["n"] += 1
        if state["n"] == 2:
            raise RuntimeError("boom")
        return real(problem)

    monkeypatch.setattr(optimize, "solve", flaky)
    res = run_scenarios(base_problem(), {TURN: [0.3, 0.4, 0.5]})
    assert [r.status for r in res] == ["optimal", "error", "optimal"]
    assert res[1].message == "RuntimeError: boom"


def test_t6e_keyboard_interrupt_returns_the_partial_results_by_default(monkeypatch):
    from opoise import optimize

    real = optimize.solve
    state = {"n": 0}

    def interrupted(problem):
        state["n"] += 1
        if state["n"] == 3:
            raise KeyboardInterrupt
        return real(problem)

    monkeypatch.setattr(optimize, "solve", interrupted)
    with pytest.warns(RuntimeWarning, match=r"^run_scenarios interrupted after 2 of 5 scenarios$"):
        res = run_scenarios(base_problem(), {TURN: [0.2, 0.3, 0.4, 0.5, 0.6]})
    assert res.interrupted is True and res.n_requested == 5 and len(res) == 2
    assert [r.index for r in res] == [0, 1] and all(r.status == "optimal" for r in res)
    # on_interrupt="raise" re-raises and returns nothing
    state["n"] = 0
    with pytest.raises(KeyboardInterrupt):
        run_scenarios(base_problem(), {TURN: [0.2, 0.3, 0.4]}, on_interrupt="raise")
    with pytest.raises(ValueError, match=err("on_interrupt: expected 'return' or 'raise'")):
        run_scenarios(base_problem(), {TURN: [0.2]}, on_interrupt="ignore")


# ------------------------------------------------------------------ T7 metrics

def test_t7_metrics_are_the_values_the_result_already_holds():
    base = base_problem()
    res = run_scenarios(base, [{TURN: 0.3}])
    rec = res[0]
    r = rec.result
    d = r.diagnostics
    assert rec.status == r.status == "optimal" and rec.message == r.message
    assert rec.objective_value == r.objective_value
    assert rec.total_risk == d.portfolio.total_risk
    assert rec.active_risk == d.active.total_risk
    assert rec.expected_return == d.alpha.expected_return
    assert rec.active_expected_return == d.alpha.active_expected_return
    assert rec.turnover == d.turnover == pytest.approx(sum(abs(t) for t in r.trades.values()), rel=1e-12)
    assert rec.beta == d.beta
    assert rec.solve_seconds == r.solve_seconds
    assert rec.n_holdings == sum(1 for w in r.weights.values() if abs(w) > 1e-6)
    assert rec.transaction_cost is None                          # no cost model
    # one risk implementation: the record's active risk is what opoise.portfolio_risk says of the weights
    assert rec.active_risk == pytest.approx(
        portfolio_risk(base.risk_model, r.weights, benchmark=base.benchmark, universe=base.universe), rel=1e-12)
    assert rec.total_risk == pytest.approx(
        portfolio_risk(base.risk_model, r.weights, universe=base.universe), rel=1e-12)
    assert rec.metrics() == {name: getattr(rec, name) for name in METRICS}


def test_t7b_metrics_that_do_not_apply_are_none():
    base = base_problem(benchmark=None, alpha=None, objective=[RiskTerm(aversion=1.0)], constraints=[Budget(name="budget")])
    rec = run_scenarios(base, [{}])[0]
    assert rec.status == "optimal"
    assert rec.active_risk is None and rec.active_expected_return is None and rec.expected_return is None
    assert rec.transaction_cost is None and rec.beta is None
    assert rec.total_risk > 0 and rec.n_holdings == 12


def test_t7c_transaction_cost_and_holdings_tolerance():
    base = base_problem(
        transaction_costs=TransactionCostModel(default=AssetCost(buy=0.002, sell=0.002)),
        objective=[AlphaTerm(scale=1.0), RiskTerm(aversion=5.0, active=True), TransactionCostTerm(scale=1.0)])
    res = run_scenarios(base, [{}], holdings_tol=0.05)
    rec = res[0]
    assert rec.transaction_cost == rec.result.diagnostics.costs.total > 0
    assert rec.n_holdings == sum(1 for w in rec.result.weights.values() if abs(w) > 0.05)
    loose = run_scenarios(base, [{}])[0]
    assert loose.n_holdings >= rec.n_holdings


def test_t7d_keep_results_false_drops_only_the_result_object():
    base = base_problem()
    kept = run_scenarios(base, {TURN: [0.3, 0.5]})
    lean = run_scenarios(base, {TURN: [0.3, 0.5]}, keep_results=False)
    assert all(r.result is None for r in lean) and all(r.result is not None for r in kept)
    for a, b in zip(kept, lean):
        assert {k: v for k, v in a.metrics().items() if k != "solve_seconds"} == {
            k: v for k, v in b.metrics().items() if k != "solve_seconds"}
        assert (a.status, a.message, a.params) == (b.status, b.message, b.params)


def test_t7e_post_trade_metrics_describe_the_unfiltered_optimum():
    from opoise import PostTrade

    base = base_problem(settings=SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.01, mode="drop")))
    rec = run_scenarios(base, [{}])[0]
    assert rec.result.post_trade is not None
    assert rec.turnover == rec.result.diagnostics.turnover


# ------------------------------------------------------------------ T8 record shapes and to_rows

def test_t8_record_and_results_shapes():
    assert [f.name for f in dataclasses.fields(ScenarioRecord)] == [
        "index", "params", "status", "message", *METRICS, "result"]
    assert METRICS == ("objective_value", "total_risk", "active_risk", "expected_return", "active_expected_return",
                       "turnover", "n_holdings", "transaction_cost", "beta", "solve_seconds")
    rec = ScenarioRecord(index=0, params={}, status="optimal")        # three required fields, the rest default
    assert rec.message == "" and rec.result is None and all(getattr(rec, m) is None for m in METRICS)
    assert rec.solved is True
    assert ScenarioRecord(index=0, params={}, status="optimal_inaccurate").solved is True
    for status in ("infeasible", "unbounded", "error"):
        assert ScenarioRecord(index=0, params={}, status=status).solved is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.status = "error"
    results = ScenarioResults(records=[rec], n_requested=1)
    assert results.interrupted is False and len(results) == 1 and list(results) == [rec] and results[0] is rec


def test_t8b_to_rows_is_flat_and_ready_for_a_data_frame():
    res = run_scenarios(base_problem(), {TURN: [0.3, -0.1], TE: [0.04]})
    rows = res.to_rows()
    assert len(rows) == 2
    assert list(rows[0]) == ["index", "status", "message", TURN, TE, *METRICS]
    assert rows[0]["index"] == 0 and rows[0]["status"] == "optimal" and rows[0][TURN] == 0.3 and rows[0][TE] == 0.04
    assert rows[0]["active_risk"] == res[0].active_risk
    assert rows[1]["status"] == "error" and rows[1]["active_risk"] is None and rows[1][TURN] == -0.1
    assert all("result" not in row for row in rows)


# ------------------------------------------------------------------ T9 shape errors, scale guard, argument errors

@pytest.mark.parametrize("scenarios, message", [
    ({}, "scenarios: no scenarios given"),
    ([], "scenarios: no scenarios given"),
    (5, "scenarios: expected a dict of lists or a list of dicts"),
    ("turnover", "scenarios: expected a dict of lists or a list of dicts"),
    (None, "scenarios: expected a dict of lists or a list of dicts"),
    ({TURN: 0.3}, f"scenarios: key '{TURN}': expected a list of values"),
    ({TURN: "0.3"}, f"scenarios: key '{TURN}': expected a list of values"),
    ({TURN: []}, f"scenarios: key '{TURN}': empty list of values"),
    ({3: [0.3]}, "scenarios: key 3 is not a string"),
    ([{TURN: 0.3}, 0.5], "scenarios[1]: expected a dict of parameters"),
    ([{TURN: 0.3}, {4: 0.5}], "scenarios[1]: key 4 is not a string"),
])
def test_t9_shape_errors(solve_counter, scenarios, message):
    with pytest.raises(ValueError, match=err(message)):
        run_scenarios(base_problem(), scenarios)
    assert solve_counter == []


def test_t9b_scale_guard_counts_before_building_anything(solve_counter):
    base = base_problem()
    # 101 x 101 = 10201 scenarios against the default limit of 10000; nothing is solved or built
    with pytest.raises(ValueError, match=err(
            "scenarios: 10201 scenarios exceed max_scenarios=10000; pass a larger max_scenarios to run them")):
        run_scenarios(base, {TURN: [0.001 * i for i in range(101)], TE: [0.01 + 0.0005 * i for i in range(101)]})
    # a product that would not fit in memory is refused from the lengths alone
    huge = {f"settings.solver_options[k{i}]": list(range(1000)) for i in range(5)}
    with pytest.raises(ValueError, match=err(
            f"scenarios: {1000 ** 5} scenarios exceed max_scenarios=10000; pass a larger max_scenarios to run them")):
        run_scenarios(base, huge)
    with pytest.raises(ValueError, match=err(
            "scenarios: 6 scenarios exceed max_scenarios=5; pass a larger max_scenarios to run them")):
        run_scenarios(base, {TURN: [0.2, 0.3, 0.4], TE: [0.04, 0.05]}, max_scenarios=5)
    with pytest.raises(ValueError, match=err(
            "scenarios: 3 scenarios exceed max_scenarios=2; pass a larger max_scenarios to run them")):
        run_scenarios(base, [{}, {}, {}], max_scenarios=2)                  # also for an explicit list
    assert solve_counter == []
    # exactly at the limit runs; the guard is explicit, not a default of "never"
    assert len(run_scenarios(base, {TURN: [0.2, 0.3, 0.4], TE: [0.04, 0.05]}, max_scenarios=6)) == 6


def test_t9c_the_guard_comes_before_path_checks_and_argument_checks_come_first():
    base = base_problem()
    with pytest.raises(ValueError, match=r"exceed max_scenarios=2"):
        run_scenarios(base, {"nonsense": [1, 2, 3]}, max_scenarios=2)
    with pytest.raises(ValueError, match=err("n_jobs: expected an integer >= 1")):
        run_scenarios(base, {"nonsense": [1]}, n_jobs=0)


@pytest.mark.parametrize("kwargs, message", [
    ({"n_jobs": 0}, "n_jobs: expected an integer >= 1"),
    ({"n_jobs": -1}, "n_jobs: expected an integer >= 1"),
    ({"n_jobs": 1.5}, "n_jobs: expected an integer >= 1"),
    ({"n_jobs": True}, "n_jobs: expected an integer >= 1"),
    ({"max_scenarios": 0}, "max_scenarios: expected an integer >= 1"),
    ({"max_scenarios": 2.5}, "max_scenarios: expected an integer >= 1"),
])
def test_t9d_argument_errors(kwargs, message):
    with pytest.raises(ValueError, match=err(message)):
        run_scenarios(base_problem(), [{}], **kwargs)


# ------------------------------------------------------------------ T10 frontier (computation only)

def rec(i, status="optimal", **metrics):
    return ScenarioRecord(index=i, params={}, status=status, **metrics)


HAND = [
    rec(0, active_risk=0.10, expected_return=0.05),     # A: on the frontier
    rec(1, active_risk=0.12, expected_return=0.07),     # B: on the frontier
    rec(2, active_risk=0.15, expected_return=0.06),     # C: dominated by B (more risk, less return)
    rec(3, active_risk=0.10, expected_return=0.04),     # D: dominated by A (same risk, less return)
    rec(4, active_risk=0.20, expected_return=0.09),     # E: on the frontier
    rec(5, active_risk=0.12, expected_return=0.07),     # F: duplicate of B, neither dominates the other
    rec(6, status="infeasible"),                        # no portfolio: skipped
    rec(7, active_risk=0.30),                           # a chosen metric is None: skipped
    rec(8, status="optimal_inaccurate", active_risk=0.11, expected_return=0.06),   # G: on the frontier (A < G < B in risk)
]


def test_t10_frontier_two_metrics_hand_checked():
    # G (0.11, 0.06) is not dominated by A (0.10, 0.05): A has less risk but also less return
    front = scenario_frontier(HAND, {"active_risk": "min", "expected_return": "max"})
    assert [r.index for r in front] == [0, 1, 4, 5, 8]          # input order, duplicates kept, C and D gone
    assert all(isinstance(r, ScenarioRecord) for r in front) and front[0] is HAND[0]


def test_t10b_frontier_directions_and_metric_order():
    flip = scenario_frontier(HAND, {"active_risk": "max", "expected_return": "min"})
    assert [r.index for r in flip] == [2, 3, 4]                 # dominated points of the first question
    same = scenario_frontier(HAND, {"expected_return": "max", "active_risk": "min"})
    assert [r.index for r in same] == [0, 1, 4, 5, 8]
    both_min = scenario_frontier(HAND, {"active_risk": "min", "expected_return": "min"})
    assert [r.index for r in both_min] == [3]                   # (0.10, 0.04) beats every other point on both


def test_t10c_frontier_three_metrics_hand_checked():
    pts = [
        rec(0, active_risk=0.10, expected_return=0.05, turnover=0.30),    # on the frontier
        rec(1, active_risk=0.10, expected_return=0.05, turnover=0.40),    # dominated by 0 (same, same, more turnover)
        rec(2, active_risk=0.10, expected_return=0.05, turnover=0.20),    # dominates 0 and 1
        rec(3, active_risk=0.12, expected_return=0.08, turnover=0.50),    # on the frontier: best return
        rec(4, active_risk=0.08, expected_return=0.04, turnover=0.60),    # on the frontier: least risk
        rec(5, active_risk=0.12, expected_return=0.07, turnover=0.55),    # dominated by 3
    ]
    front = scenario_frontier(pts, {"active_risk": "min", "expected_return": "max", "turnover": "min"})
    assert [r.index for r in front] == [2, 3, 4]


def test_t10d_frontier_tolerance_treats_solver_noise_as_equal():
    noisy = [rec(0, active_risk=0.10, expected_return=0.05), rec(1, active_risk=0.10 + 1e-8, expected_return=0.05)]
    metrics = {"active_risk": "min", "expected_return": "max"}
    assert [r.index for r in scenario_frontier(noisy, metrics)] == [0, 1]            # default tol: equal, both kept
    assert [r.index for r in scenario_frontier(noisy, metrics, tol=0.0)] == [0]      # exact: 0 dominates 1
    assert [r.index for r in scenario_frontier(noisy, metrics, tol=1e-6)] == [0, 1]
    far = [rec(0, active_risk=0.10, expected_return=0.05), rec(1, active_risk=0.11, expected_return=0.05)]
    assert [r.index for r in scenario_frontier(far, metrics)] == [0]                 # a real difference still counts


def test_t10e_frontier_accepts_results_and_any_iterable_and_handles_empty():
    metrics = {"active_risk": "min", "expected_return": "max"}
    assert scenario_frontier([], metrics) == []
    assert scenario_frontier(iter(HAND), metrics) == scenario_frontier(HAND, metrics)
    assert scenario_frontier(ScenarioResults(records=list(HAND), n_requested=9), metrics) == scenario_frontier(HAND, metrics)
    assert scenario_frontier([rec(0, status="error")], metrics) == []
    assert [r.index for r in scenario_frontier([HAND[0]], metrics)] == [0]


@pytest.mark.parametrize("metrics, message", [
    ({}, "metrics: expected at least two metrics"),
    ({"active_risk": "min"}, "metrics: expected at least two metrics"),
    ({"active_risk": "min", "sharpe": "max"}, "metrics: unknown metric 'sharpe' (metrics: " + ", ".join(METRICS) + ")"),
    ({"active_risk": "min", "turnover": "smallest"}, "metrics: 'turnover': direction must be 'min' or 'max'"),
])
def test_t10f_frontier_argument_errors(metrics, message):
    with pytest.raises(ValueError, match=err(message)):
        scenario_frontier(HAND, metrics)


def test_t10g_frontier_of_a_real_sweep():
    base = base_problem()
    res = run_scenarios(base, {TURN: [0.0, 0.2, 0.3, 0.4, 0.6]})
    # measured on this problem: 0.0 is infeasible (the start portfolio breaks the tracking-error cap); active risk falls
    # steadily as the limit rises (0.046, 0.038, 0.030, 0.016) while the expected return does not move in step
    assert [r.status for r in res] == ["infeasible", "optimal", "optimal", "optimal", "optimal"]
    risk = [r.active_risk for r in res.solved()]
    assert risk == sorted(risk, reverse=True)
    # turnover against active risk: more turnover always buys less risk, so every solved scenario is non-dominated
    front = scenario_frontier(res, {"turnover": "min", "active_risk": "min"})
    assert [r.index for r in front] == [1, 2, 3, 4]
    # an extra, clearly worse scenario (more turnover and more risk than all) is dropped
    worse = ScenarioRecord(index=99, params={}, status="optimal", turnover=0.9, active_risk=0.05)
    assert [r.index for r in scenario_frontier([*res, worse], {"turnover": "min", "active_risk": "min"})] == [1, 2, 3, 4]
    # risk against expected return: the last scenario has both the least risk and the most return, so it alone remains
    front = scenario_frontier(res, {"active_risk": "min", "expected_return": "max"})
    assert [r.index for r in front] == [4]


# ------------------------------------------------------------------ T11 processes

def test_t11_n_jobs_gives_the_same_results_in_the_same_order():
    base = base_problem()
    grid = {TURN: [0.0, 0.2, 0.3, -0.1, 0.5, 0.8], TE: [0.04]}      # includes infeasible-or-optimal and an invalid value
    serial = run_scenarios(base, grid)
    assert {r.status for r in serial} >= {"optimal", "error"}
    two = run_scenarios(base, grid, n_jobs=2)
    three = run_scenarios(base, grid, n_jobs=3)
    assert [r.index for r in two] == [r.index for r in three] == list(range(6))
    assert comparable(two) == comparable(serial)
    assert comparable(three) == comparable(serial)
    assert two.interrupted is False and two.n_requested == 6
    # more workers than scenarios is capped, a single scenario never needs a pool
    assert comparable(run_scenarios(base, [{TURN: 0.3}], n_jobs=4)) == comparable(run_scenarios(base, [{TURN: 0.3}]))


def test_t11b_n_jobs_refuses_types_workers_cannot_import():
    from typing import Literal

    from opoise import ConstraintBase, register_constraint, unregister_constraint
    from opoise.constraints.turnover import CATEGORY
    from opoise.rows import Row

    class LocalCap(ConstraintBase):
        category = CATEGORY
        type: Literal["local_cap"] = "local_cap"
        limit: float

        def build(self, ctx):
            import cvxpy as cp

            return Row(constraint=self.name, labels=[self.name], expr=cp.hstack([cp.norm1(ctx.w - ctx.w0)]),
                       lower=np.array([-np.inf]), upper=np.array([self.limit]), convex=True)

    LocalCap.__module__ = "__main__"
    register_constraint(LocalCap)
    try:
        base = base_problem(constraints=[Budget(name="budget"), LocalCap(name="cap", limit=0.5)])
        assert run_scenarios(base, {"constraints[cap].limit": [0.3, 0.5]})[0].status == "optimal"     # serial works
        with pytest.raises(ValueError, match=err(
                "n_jobs: LocalCap is defined in __main__ and cannot be sent to worker processes; "
                "define it in an importable module or use n_jobs=1")):
            run_scenarios(base, {"constraints[cap].limit": [0.3, 0.5]}, n_jobs=2)
    finally:
        unregister_constraint("local_cap", missing_ok=True)


# ------------------------------------------------------------------ T12 exports, laziness

def test_t12_exports_and_cvxpy_stays_unloaded():
    for name in ("run_scenarios", "scenario_frontier", "apply_scenario", "ScenarioRecord", "ScenarioResults"):
        assert name in opoise.__all__
        assert getattr(opoise, name) is getattr(opoise.scenarios, name)
    assert sorted(opoise.scenarios.__all__) == sorted(
        ["METRICS", "ScenarioRecord", "ScenarioResults", "apply_scenario", "run_scenarios", "scenario_frontier"])
    code = (
        "import sys, opoise\n"
        "from opoise import run_scenarios, scenario_frontier, ScenarioRecord, apply_scenario, synthetic_data\n"
        "ScenarioRecord(index=0, params={}, status='optimal')\n"
        "print('cvxpy' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_t12b_a_sweep_emits_no_warning_of_its_own():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        run_scenarios(base_problem(), {TURN: [0.3, 0.5]})
