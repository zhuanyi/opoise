"""Acceptance tests for Cardinality and mixed-integer plumbing (WP13a)."""
import itertools

import cvxpy as cp
import numpy as np
import pytest
from helpers import TIGHT
from pydantic import ValidationError

import opoise
from opoise import (
    AlphaSignal,
    AlphaTerm,
    AlphaUncertaintyTerm,
    AssetBounds,
    AssetCost,
    Bounds,
    Budget,
    Cardinality,
    GroupRiskShareCap,
    MipSettings,
    PostTrade,
    Problem,
    RiskCap,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    TransactionCostModel,
    TransactionCostTerm,
    solve,
    synthetic_data,
)

SMALL = synthetic_data(8, 2, 3, seed=1)
S_IDS = SMALL.universe.ids()
SECTOR = [a.attributes["sector"] for a in SMALL.universe.assets]
ALPHA8 = np.array([0.01 * (k % 4) - 0.01 for k in range(8)])
W0 = np.full(8, 1.0 / 8)
EXACT = MipSettings(gap=0.0)


def small(constraints, alpha_scale=1.0, lower=0.0, upper=0.6, mip=EXACT, solver="CLARABEL", **kw):
    """The 8-asset oracle problem of probe_oracle.py: -a'w + 2 w'Sigma w, budget 1, lower <= w <= upper."""
    return Problem(universe=SMALL.universe, risk_model=SMALL.risk_model,
                   alpha=AlphaSignal(values={i: float(alpha_scale * a) for i, a in zip(S_IDS, ALPHA8)}),
                   objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                   constraints=[Budget(name="budget"), AssetBounds(name="bounds", lower=lower, upper=upper), *constraints],
                   settings=SolverSettings(solver=solver, solver_options=TIGHT if solver == "CLARABEL" else {}, mip=mip),
                   **kw)


def weights(result):
    return np.array([result.weights[i] for i in S_IDS])


def pinned(problem, per_asset):
    """The continuous problem with per-asset bounds pinned (the in-test enumeration oracle)."""
    extra = AssetBounds(name="pin", per_asset={i: Bounds(lower=lo, upper=hi) for i, (lo, hi) in per_asset.items()})
    kept = [c for c in problem.constraints if not getattr(c, "requires_integer", False)]
    return solve(problem.model_copy(update={"constraints": kept + [extra]}))


# ---- A1: basic cardinality ----
def test_a1_basic_cardinality():
    p = small([Cardinality(name="card", upper=3)])
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.072721131258, abs=1e-7)
    assert r.mip is not None
    assert r.mip.held == ["A003", "A006", "A007"]
    w = weights(r)
    assert w[3] == pytest.approx(0.242664, abs=1e-6)
    assert w[6] == pytest.approx(0.336739, abs=1e-6)
    assert w[7] == pytest.approx(0.420597, abs=1e-6)
    for i in [0, 1, 2, 4, 5]:
        assert abs(w[i]) < 1e-9
    assert r.solver == "SCIP"
    assert r.mip.method == "exact"
    assert r.mip.stop == "optimal"
    assert r.mip.polished is True


# ---- A2: enumeration oracle ----
def test_a2_enumeration():
    p = small([Cardinality(name="card", upper=3)])
    r = solve(p)
    best = np.inf
    for size in range(1, 4):
        for support in itertools.combinations(range(8), size):
            per = {S_IDS[i]: (0.0, 0.6) if i in support else (0.0, 0.0) for i in range(8)}
            sub = pinned(p, per)
            if sub.status == "optimal" and sub.objective_value < best:
                best = sub.objective_value
    assert r.objective_value == pytest.approx(best, abs=1e-7)


# ---- A3: long-short ----
def test_a3_long_short():
    p = small([Cardinality(name="card", upper=4)], alpha_scale=5.0, lower=-0.3)
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(-0.000293139914, abs=1e-7)
    assert r.mip.held == ["A003", "A004", "A006", "A007"]
    assert weights(r)[4] == pytest.approx(-0.125964, abs=1e-6)


# ---- A4: exclude ----
def test_a4_exclude():
    p = small([Cardinality(name="card", upper=3, exclude=["A007"])])
    r = solve(p)
    # enumeration: supports of size 0-3 among A000-A006, A007 free in [0, 0.6]
    best = np.inf
    counted_ids = [i for i in range(8) if S_IDS[i] != "A007"]
    for size in range(4):
        for support in itertools.combinations(counted_ids, size):
            per = {}
            for i in range(8):
                if i in support or S_IDS[i] == "A007":
                    per[S_IDS[i]] = (0.0, 0.6)
                else:
                    per[S_IDS[i]] = (0.0, 0.0)
            sub = pinned(p, per)
            if sub.status == "optimal" and sub.objective_value < best:
                best = sub.objective_value
    assert r.objective_value == pytest.approx(best, abs=1e-7)
    # row value: held names other than A007
    card_report = [rr for rr in r.diagnostics.constraints if rr.row == "card"][0]
    held_other = [i for i in r.mip.held if i != "A007"]
    assert card_report.value == len(held_other)
    assert card_report.value <= 3


# ---- A5: engine with SOC rows ----
def test_a5_engine_soc():
    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0),
                   AlphaUncertaintyTerm(kappa=0.02, omega="diagonal", anchor="benchmark")],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     RiskCap(name="te", active=True, limit=0.04),
                     Cardinality(name="card", upper=15)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=MipSettings(gap=0.0)),
        benchmark=data.benchmark,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.0504088046, abs=1e-7)
    assert len(r.mip.held) == 15
    te_report = [rr for rr in r.diagnostics.constraints if rr.row == "te"][0]
    assert te_report.value == pytest.approx(0.04, abs=1e-7)
    assert te_report.dual == pytest.approx(-0.925743, abs=1e-4)
    budget_report = [rr for rr in r.diagnostics.constraints if rr.row == "budget"][0]
    assert budget_report.dual == pytest.approx(0.092170, abs=1e-4)
    card_report = [rr for rr in r.diagnostics.constraints if rr.row == "card"][0]
    assert card_report.dual is None


# ---- A6: conditional dual ----
def test_a6_conditional_dual():
    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}

    def make(limit):
        return Problem(
            universe=data.universe, risk_model=data.risk_model,
            alpha=AlphaSignal(values=alpha_vals),
            objective=[AlphaTerm(), RiskTerm(aversion=2.0),
                       AlphaUncertaintyTerm(kappa=0.02, omega="diagonal", anchor="benchmark")],
            constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                         RiskCap(name="te", active=True, limit=limit),
                         Cardinality(name="card", upper=15)],
            settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=MipSettings(gap=0.0)),
            benchmark=data.benchmark,
        )

    h = 1e-4
    r_plus = solve(make(0.04 + h))
    r_minus = solve(make(0.04 - h))
    r_center = solve(make(0.04))
    fd = (r_plus.objective_value - r_minus.objective_value) / (2 * h)
    te_dual = [rr for rr in r_center.diagnostics.constraints if rr.row == "te"][0].dual
    assert abs(fd - te_dual) / max(abs(te_dual), 1e-12) < 5e-3
    # patterns match
    assert r_plus.mip.held == r_center.mip.held
    assert r_minus.mip.held == r_center.mip.held


# ---- A7: no polish ----
def test_a7_no_polish():
    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0),
                   AlphaUncertaintyTerm(kappa=0.02, omega="diagonal", anchor="benchmark")],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     RiskCap(name="te", active=True, limit=0.04),
                     Cardinality(name="card", upper=15)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT,
                                mip=MipSettings(gap=0.0, polish=False)),
        benchmark=data.benchmark,
    )
    r = solve(p)
    for rr in r.diagnostics.constraints:
        assert rr.dual is None
    assert r.mip.polished is False
    # compare with A5
    p2 = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0),
                   AlphaUncertaintyTerm(kappa=0.02, omega="diagonal", anchor="benchmark")],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     RiskCap(name="te", active=True, limit=0.04),
                     Cardinality(name="card", upper=15)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=MipSettings(gap=0.0)),
        benchmark=data.benchmark,
    )
    r2 = solve(p2)
    w1 = np.array([r.weights[i] for i in ids])
    w2 = np.array([r2.weights[i] for i in ids])
    assert np.max(np.abs(w1 - w2)) <= 5e-3
    te_report = [rr for rr in r.diagnostics.constraints if rr.row == "te"][0]
    assert te_report.value <= 0.04 + 1e-4
    # status depends on whether any hard row is violated
    any_violated = any(rr.violated and rr.mode == "hard" for rr in r.diagnostics.constraints)
    if any_violated:
        assert r.status == "optimal_inaccurate"
        violated_labels = [rr.row for rr in r.diagnostics.constraints if rr.violated and rr.mode == "hard"]
        for label in violated_labels:
            assert label in r.message
    else:
        assert r.status == "optimal"


# ---- A8: time limit ----
def test_a8_time_limit():
    data = synthetic_data(500, 10, 8, seed=0)
    ids = data.universe.ids()
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        objective=[RiskTerm(aversion=1.0, active=True)],
        constraints=[Budget(name="budget"), AssetBounds(name="bounds", lower=0, upper=0.1),
                     Cardinality(name="card", upper=30)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT,
                                mip=MipSettings(time_limit=3.0)),
        benchmark={i: 1.0 / 500 for i in ids},
    )
    r = solve(p)
    assert r.status == "optimal_inaccurate"
    assert r.mip.stop == "time_limit"
    assert r.mip.gap > 0
    assert "time limit" in r.message.lower()
    assert r.mip.seconds <= 3.0 + 1.0


# ---- A9: infeasible ----
def test_a9_infeasible():
    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0),
                   AlphaUncertaintyTerm(kappa=0.02, omega="diagonal", anchor="benchmark")],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     Cardinality(name="card", upper=5)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=MipSettings(gap=0.0)),
        benchmark=data.benchmark,
    )
    r = solve(p)
    assert r.status == "infeasible"
    assert set(r.infeasibility.conflict_set) == {"budget", "long_only", "card"}
    assert r.infeasibility.solves == 3
    assert "supply the big-M" in r.message


# ---- A10: no SCIP ----
def test_a10_no_scip():
    import cvxpy
    orig = cvxpy.installed_solvers
    try:
        cvxpy.installed_solvers = lambda: ["CLARABEL", "OSQP", "SCS"]
        p = small([Cardinality(name="card", upper=3)])
        with pytest.raises(opoise.SolverNotAvailableError, match=r"mixed-integer solver SCIP is not installed"):
            solve(p)
        with pytest.raises(opoise.SolverNotAvailableError, match=r"pip install 'opoise\[mip\]'"):
            solve(p)
        # continuous problem still works
        p2 = small([])
        r = solve(p2)
        assert r.status == "optimal"
    finally:
        cvxpy.installed_solvers = orig


# ---- A11: validation ----
@pytest.mark.parametrize("case", ["a", "b", "c", "d", "e", "f", "g"])
def test_a11_validation(case):
    if case == "a":
        # V3: missing bounds — name the constraint and the first missing asset
        with pytest.raises(ValidationError, match=r"constraint 'card' needs finite weight bounds"):
            Problem(
                universe=SMALL.universe, risk_model=SMALL.risk_model,
                alpha=AlphaSignal(values={i: float(a) for i, a in zip(S_IDS, ALPHA8)}),
                objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                constraints=[Budget(name="budget"), Cardinality(name="card", upper=3)],
                settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
            )
        with pytest.raises(ValidationError, match=r"missing: A000 \(lower and upper\)"):
            Problem(
                universe=SMALL.universe, risk_model=SMALL.risk_model,
                alpha=AlphaSignal(values={i: float(a) for i, a in zip(S_IDS, ALPHA8)}),
                objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                constraints=[Budget(name="budget"), Cardinality(name="card", upper=3)],
                settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
            )
    elif case == "b":
        with pytest.raises(ValidationError, match=r"Input should be greater than or equal to 0"):
            Cardinality(name="c", upper=-1)
    elif case == "c":
        with pytest.raises(ValidationError, match=r"Input should be a valid integer"):
            Cardinality(name="c", upper=2.5)
    elif case == "d":
        with pytest.raises(ValidationError, match=r"constraint 'card': unknown asset 'ZZZ'"):
            small([Cardinality(name="card", upper=3, exclude=["ZZZ"])])
    elif case == "e":
        with pytest.raises(ValidationError, match=r"share-of-risk caps cannot be combined with discrete constraints"):
            small([GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.5}),
                   Cardinality(name="card", upper=3)])
    elif case == "f":
        with pytest.raises(ValidationError, match=r"constraint name 'mip_fixed' is reserved"):
            small([Cardinality(name="mip_fixed", upper=3)])
    elif case == "g":
        # soft bounds as the only bounds -> V3 (soft does not count as hard bounds)
        with pytest.raises(ValidationError, match=r"constraint 'card' needs finite weight bounds"):
            Problem(
                universe=SMALL.universe, risk_model=SMALL.risk_model,
                alpha=AlphaSignal(values={i: float(a) for i, a in zip(S_IDS, ALPHA8)}),
                objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                constraints=[Budget(name="budget"),
                             AssetBounds(name="bounds", lower=0, upper=0.6, soft=SoftSpec(penalty=1.0)),
                             Cardinality(name="card", upper=3)],
                settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
            )
        with pytest.raises(ValidationError, match=r"missing: A000 \(lower and upper\)"):
            Problem(
                universe=SMALL.universe, risk_model=SMALL.risk_model,
                alpha=AlphaSignal(values={i: float(a) for i, a in zip(S_IDS, ALPHA8)}),
                objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                constraints=[Budget(name="budget"),
                             AssetBounds(name="bounds", lower=0, upper=0.6, soft=SoftSpec(penalty=1.0)),
                             Cardinality(name="card", upper=3)],
                settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
            )


# ---- A12: soft count ----
@pytest.mark.parametrize("penalty,expected_obj,expected_held", [
    (1e-3, 0.065947575114, ["A001", "A002", "A003", "A005", "A006", "A007"]),
    (1e-2, 0.072721131258, ["A003", "A006", "A007"]),
])
def test_a12_soft_count(penalty, expected_obj, expected_held):
    p = small([Cardinality(name="card", upper=3, soft=SoftSpec(penalty=penalty))])
    r = solve(p)
    assert r.objective_value == pytest.approx(expected_obj, abs=1e-7)
    assert r.mip.held == expected_held
    if penalty == 1e-3:
        assert "card" in r.diagnostics.relaxed
        assert r.diagnostics.penalty == pytest.approx(0.003, abs=1e-9)
    else:
        assert r.diagnostics.relaxed == []


# ---- A13: priority on the count ----
def test_a13_priority():
    p = small([Cardinality(name="card", upper=2, priority=1)], upper=0.4)
    r = solve(p)
    assert r.status == "optimal"
    assert r.hierarchy is not None
    assert r.hierarchy.relaxed
    assert "card" in r.diagnostics.relaxed
    card_report = [rr for rr in r.diagnostics.constraints if rr.row == "card"][0]
    assert card_report.value == 3
    # enumeration over size-3 supports with [0, 0.4]
    best = np.inf
    for support in itertools.combinations(range(8), 3):
        per = {S_IDS[i]: (0.0, 0.4) if i in support else (0.0, 0.0) for i in range(8)}
        sub = pinned(p, per)
        if sub.status == "optimal" and sub.objective_value < best:
            best = sub.objective_value
    assert r.objective_value == pytest.approx(best, abs=1e-7)


# ---- A14: impact ----
def test_a14_impact():
    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     Cardinality(name="card", upper=15)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=MipSettings(gap=0.0)),
        transaction_costs=TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003, impact=0.02)),
        initial_holdings={i: 1.0 / 50 for i in ids},
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.0380428543, abs=1e-7)
    # compile should not raise
    from opoise import compile_problem
    compiled = compile_problem(p)
    compiled.cvx.get_problem_data(cp.SCIP)
    # context.integer should be True
    assert compiled.context.integer is True


# ---- A15: linear costs ----
def test_a15_linear_costs():
    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     Cardinality(name="card", upper=15)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=MipSettings(gap=0.0)),
        transaction_costs=TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003)),
        initial_holdings={i: 1.0 / 50 for i in ids},
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.0327995667, abs=1e-7)
    from opoise import cost_report
    cr = cost_report(p, r.weights)
    assert r.diagnostics.costs.total == pytest.approx(cr.total, abs=1e-12)


# ---- A16: schema ----
def test_a16_schema():
    # no discrete constraints -> no mip in dump
    p = Problem(universe=SMALL.universe, risk_model=SMALL.risk_model,
                alpha=AlphaSignal(values={i: float(a) for i, a in zip(S_IDS, ALPHA8)}),
                objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                constraints=[Budget(name="budget"), AssetBounds(name="bounds", lower=0, upper=0.6)])
    assert "mip" not in p.settings.model_dump()
    r = solve(p)
    assert "mip" not in r.model_dump()
    # Cardinality dump
    c = Cardinality(name="card", upper=3)
    assert c.model_dump(mode="json") == {"name": "card", "type": "cardinality", "upper": 3}
    # dispatch
    data = {"type": "cardinality", "name": "card", "upper": 3}
    obj = Cardinality.model_validate(data)
    assert isinstance(obj, Cardinality)
    # workspace round trip
    import tempfile
    from pathlib import Path

    from opoise import load_workspace, save_workspace
    p2 = small([Cardinality(name="card", upper=3)], mip=MipSettings(time_limit=10.0))
    with tempfile.TemporaryDirectory() as td:
        path_json = Path(td) / "p.json"
        save_workspace(p2, path_json)
        loaded = load_workspace(path_json)
        assert loaded.settings.mip.time_limit == 10.0
        assert loaded.constraints[-1].upper == 3
        path_yaml = Path(td) / "p.yaml"
        save_workspace(p2, path_yaml)
        loaded2 = load_workspace(path_yaml)
        assert loaded2.settings.mip.time_limit == 10.0
        assert loaded2.constraints[-1].upper == 3
    # schema version
    from opoise.workspace import SCHEMA_VERSION
    assert SCHEMA_VERSION == 2


# ---- A17: report fields ----
def test_a17_report_fields():
    p = small([Cardinality(name="card", upper=3)])
    r = solve(p)
    assert r.mip.solver_gap <= 1e-9
    assert r.mip.best_bound <= r.objective_value + 1e-6
    assert abs(r.mip.solver_objective - r.objective_value) < 1e-6
    assert r.mip.nodes >= 1
    assert r.mip.seconds >= 0
    assert r.solve_seconds >= r.mip.seconds
    # W0 = 0 so traded == held
    assert r.mip.traded == r.mip.held


# ---- A18: OSQP polish ----
def test_a18_osqp_polish():
    p = small([Cardinality(name="card", upper=3)],
              solver="OSQP",
              mip=EXACT)
    p = p.model_copy(update={
        "settings": SolverSettings(solver="OSQP",
                                   solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000},
                                   mip=EXACT)
    })
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.072721131258, abs=1e-6)
    assert r.solver == "SCIP"


# ---- A19: post-trade ----
def test_a19_post_trade():
    p = small([Cardinality(name="card", upper=3)])
    p = p.model_copy(update={
        "settings": p.settings.model_copy(update={
            "post_trade": PostTrade(min_trade=0.01, mode="resolve")
        })
    })
    r = solve(p)
    assert r.post_trade.status == "optimal"
    # compare with A1
    r1 = solve(small([Cardinality(name="card", upper=3)]))
    for i in S_IDS:
        assert r.post_trade.weights[i] == pytest.approx(r1.weights[i], abs=1e-6)


# ---- A20: project constraint ----
def test_a20_project_constraint():
    from typing import ClassVar
    from typing import Literal as Lit

    from opoise.constraints import register_constraint, unregister_constraint
    from opoise.constraints.discrete import CATEGORY
    from opoise.rows import Row

    @register_constraint
    class TwoNames(opoise.ConstraintBase):
        category = CATEGORY
        requires_integer: ClassVar[bool] = True
        type: Lit["two_names"] = "two_names"

        def build(self, ctx):
            h = ctx.held()
            return Row(constraint=self.name, labels=[self.name],
                       expr=cp.hstack([cp.sum(h)]),
                       lower=np.array([-np.inf]), upper=np.array([2.0]))

    try:
        p = small([TwoNames(name="two")])
        r = solve(p)
        p2 = small([Cardinality(name="card", upper=2)])
        r2 = solve(p2)
        assert r.objective_value == pytest.approx(r2.objective_value, abs=1e-7)
    finally:
        unregister_constraint("two_names")


# ---- Review round 4 regression tests ----

def test_review_lower_or_upper_required():
    """WP13b: Cardinality requires at least one of lower/upper (spec §3.2)."""
    with pytest.raises(ValidationError, match="at least one of lower/upper must be set"):
        Cardinality(name="card")


def test_review_prioritised_feasible_hierarchy():
    """R4-3: feasible prioritised MIP gets a hierarchy report (spec §3.6 step 7)."""
    # upper=3 is feasible with [0, 0.6] bounds and budget 1, so no relaxation needed
    p = small([Cardinality(name="card", upper=3, priority=1)])
    r = solve(p)
    assert r.status == "optimal"
    assert r.hierarchy is not None
    assert not r.hierarchy.relaxed  # nothing was relaxed


def test_review_no_polish_no_duplicate_reports():
    """R4-4/R4-5: unpolished path does not duplicate discrete reports or double-count penalty."""
    p = small([Cardinality(name="card", upper=3)], mip=MipSettings(gap=0.0, polish=False))
    r = solve(p)
    # Count how many times "card" appears in diagnostics.constraints
    card_reports = [rr for rr in r.diagnostics.constraints if rr.row == "card"]
    assert len(card_reports) == 1, f"Expected 1 card report, got {len(card_reports)}"
    # Penalty should not be double-counted
    assert r.diagnostics.penalty == pytest.approx(0.0, abs=1e-12)


def test_review_gap_limit_no_polish_preserves_violation():
    """R4-2: gap-limit stop without polish preserves row-check violation status.

    Monkeypatch _outcome to force stop='gap' so the gap-limit branch runs
    regardless of what SCIP actually returns.  Use a problem whose unpolished
    SCIP point violates a hard row by more than 1e-5 (spec E1: TE cap violated
    by 1.13e-5 on a cardinality problem).

    On x86_64, SCIP's unpolished point may satisfy all hard rows within tolerance,
    making the test non-deterministic (aarch64 violates TE cap by ~1.13e-5, x86_64
    does not). To make the violation deterministic, we patch _optimal_result to
    nudge one weight 1e-3 above its long_only upper bound (0.1).
    """
    from unittest.mock import patch

    import opoise.mip as _mip
    import opoise.optimize as _opt

    data = synthetic_data(50, 5, 5, seed=3)
    ids = data.universe.ids()
    alpha_vals = {i: 0.01 * (k % 7 - 3) / 3 for k, i in enumerate(ids)}
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0), AlphaUncertaintyTerm(kappa=0.02, omega="diagonal", anchor="benchmark")],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0, upper=0.1),
                     RiskCap(name="te", active=True, limit=0.04), Cardinality(name="card", upper=15)],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT,
                                mip=MipSettings(gap=1e-4, polish=False)),
        benchmark=data.benchmark,
    )

    real_outcome = _mip._outcome
    real_optimal_result = _opt._optimal_result
    nudged = []

    def _fake_outcome(cvx):
        """Force stop='gap' so the gap-limit branch runs."""
        result = real_outcome(cvx)
        result["stop"] = "gap"
        return result

    def _nudging_optimal_result(problem, compiled, status, seconds, objective_value, message):
        """Nudge one weight above its upper bound to force a deterministic violation.

        On x86_64, SCIP's unpolished point may satisfy all hard rows within tolerance,
        making the test non-deterministic (aarch64 violates TE cap by ~1.13e-5, x86_64
        does not). This patch pushes the largest-weight asset 1e-3 above its long_only
        upper bound (0.1), without renormalizing, to force a deterministic violation of
        the long_only constraint. The budget row is also violated by about 1e-3.
        """
        ids = problem.universe.ids()
        w = compiled.context.w.value
        if w is None:
            raise AssertionError("SCIP returned no solution weights")
        w_array = np.asarray(w, dtype=float).reshape(-1).copy()
        # Unconditionally nudge the largest weight above the upper bound
        k = int(np.argmax(w_array))
        w_array[k] = 0.1 + 1e-3
        compiled.context.w.value = w_array
        nudged.append(ids[k])
        return real_optimal_result(problem, compiled, status, seconds, objective_value, message)

    with patch.object(_mip, "_outcome", side_effect=_fake_outcome), \
         patch.object(_opt, "_optimal_result", side_effect=_nudging_optimal_result):
        r = solve(p)

    assert nudged, "injection did not run"
    # With gap stop and no polish, hard-row violations must be preserved
    violated_hard = [rr for rr in r.diagnostics.constraints if rr.violated and rr.mode == "hard"]
    assert violated_hard, "test setup: expected at least one violated hard row"
    assert r.status == "optimal_inaccurate", f"expected optimal_inaccurate, got {r.status}"
    assert "violates" in r.message, f"expected 'violates' in message, got {r.message!r}"
    assert "long_only[" in r.message, f"expected 'long_only[' in message, got {r.message!r}"


def test_review_hierarchy_unpolished_has_mip_report():
    """R4-13: infeasible + prioritised + no-polish returns mip report and solver.

    upper=0 makes the Cardinality infeasible with budget=1, so the hierarchy
    relaxes it.  polish=False means the unpolished hierarchy result is returned.
    Spec §3.6 step 7 and §3.7: every discrete solve returns mip and solver.
    """
    p = small(
        [Cardinality(name="card", upper=0, priority=1)],
        mip=MipSettings(polish=False),
    )
    r = solve(p)
    assert r.mip is not None, "hierarchy branch must set mip"
    assert r.mip.polished is False, "polish=False → mip.polished is False"
    assert r.solver == "SCIP", f"expected solver='SCIP', got {r.solver!r}"
    assert r.hierarchy is not None, "hierarchy branch must keep hierarchy report"


def test_polish_no_double_count_continuous_penalty():
    """Polished MIP objective must not double-count continuous soft penalties.

    A soft AssetBounds on one asset (upper=0.01, penalty=1e-4) is violated at
    the continuous optimum.  A non-binding Cardinality(upper=8) forces the MIP
    path but does not change the pattern.  The polished objective must equal
    the continuous-only objective (no discrete penalty), and the weights must
    match.  Before the fix the continuous penalty was added twice.
    """
    # Problem with soft bound on A000 that will be violated
    soft_bounds = AssetBounds(
        name="soft_cap",
        per_asset={"A000": Bounds(lower=0.0, upper=0.01)},
        soft=SoftSpec(penalty=1e-4),
    )
    # Non-binding cardinality (8 assets, upper=8) triggers MIP path
    p_mip = small([soft_bounds, Cardinality(name="card", upper=8)])
    r_mip = solve(p_mip)
    assert r_mip.status == "optimal"
    assert r_mip.mip is not None
    assert r_mip.mip.polished is True

    # Same problem without the Cardinality (pure continuous)
    p_cont = small([soft_bounds])
    r_cont = solve(p_cont)
    assert r_cont.status == "optimal"

    # The soft bound is violated → positive penalty
    soft_reports = [rr for rr in r_mip.diagnostics.constraints if rr.constraint == "soft_cap"]
    total_soft_penalty = sum(rr.penalty for rr in soft_reports)
    assert total_soft_penalty > 0, "test setup: soft bound must be violated"
    assert r_mip.diagnostics.penalty > 0

    # Objectives must match (non-binding cardinality → discrete_penalty = 0)
    assert abs(r_mip.objective_value - r_cont.objective_value) < 1e-8, (
        f"polished objective {r_mip.objective_value} differs from "
        f"continuous {r_cont.objective_value} by "
        f"{abs(r_mip.objective_value - r_cont.objective_value):.2e}"
    )

    # Weights must match
    w_mip = np.array([r_mip.weights[i] for i in S_IDS])
    w_cont = np.array([r_cont.weights[i] for i in S_IDS])
    assert np.max(np.abs(w_mip - w_cont)) < 1e-6


def test_hierarchy_polish_no_double_count_continuous_penalty():
    """Hierarchy polish path must not double-count continuous soft penalties.

    A prioritised Cardinality(upper=0) makes the problem infeasible; the
    hierarchy relaxes it (count capped at ~1).  With upper=1.0 bounds, one
    asset holds the entire budget.  A soft AssetBounds on A007 (the optimizer's
    pick) with upper=0.01 and penalty=1e-4 is violated.  The polished objective
    must equal the manual polish objective (re-solving with the pattern pinned)
    plus discrete penalties only.  Before the fix continuous penalties were
    added twice.
    """
    soft_bounds = AssetBounds(
        name="soft_cap",
        per_asset={"A007": Bounds(lower=0.0, upper=0.01)},
        soft=SoftSpec(penalty=1e-4),
    )
    p_hier = small(
        [soft_bounds, Cardinality(name="card", upper=0, priority=1)],
        upper=1.0,
        mip=EXACT,
    )
    r_hier = solve(p_hier)
    assert r_hier.status == "optimal"
    assert r_hier.mip is not None
    assert r_hier.mip.polished is True
    assert r_hier.hierarchy is not None
    assert r_hier.hierarchy.relaxed

    # The soft bound is violated → positive penalty
    soft_reports = [rr for rr in r_hier.diagnostics.constraints if rr.constraint == "soft_cap"]
    total_soft_penalty = sum(rr.penalty for rr in soft_reports)
    assert total_soft_penalty > 0, "test setup: soft bound must be violated"

    # Manually solve the polished problem (pin the pattern from r_hier)
    held = r_hier.mip.held
    per_asset_pin = {}
    for aid in S_IDS:
        if aid in held:
            per_asset_pin[aid] = Bounds(lower=0.0, upper=1.0)
        else:
            per_asset_pin[aid] = Bounds(lower=0.0, upper=0.0)
    pin_bounds = AssetBounds(name="pin", per_asset=per_asset_pin)
    kept = [c for c in p_hier.constraints if not getattr(c, "requires_integer", False)]
    p_manual = p_hier.model_copy(update={"constraints": kept + [pin_bounds]})
    r_manual = solve(p_manual)
    assert r_manual.status == "optimal"

    # Discrete penalties (from the relaxed cardinality)
    card_reports = [rr for rr in r_hier.diagnostics.constraints if rr.row == "card"]
    discrete_penalty = sum(rr.penalty for rr in card_reports)

    # The result's objective should equal manual polish objective + discrete penalty only
    expected_obj = r_manual.objective_value + discrete_penalty
    assert abs(r_hier.objective_value - expected_obj) < 1e-8, (
        f"hierarchy polished objective {r_hier.objective_value} differs from "
        f"expected {expected_obj} (manual {r_manual.objective_value} + "
        f"discrete_penalty {discrete_penalty}) by "
        f"{abs(r_hier.objective_value - expected_obj):.2e}"
    )

    # Weights must match the manual polish
    w_hier = np.array([r_hier.weights[i] for i in S_IDS])
    w_manual = np.array([r_manual.weights[i] for i in S_IDS])
    assert np.max(np.abs(w_hier - w_manual)) < 1e-6
