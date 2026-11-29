"""Priority hierarchy: levels, lexicographic optima, statuses, validation, workspace round trip."""
import json

import cvxpy as cp
import numpy as np
import pytest
import yaml
from helpers import BENCH, BETA, DATA, SIGMA, TIGHT, problem, row, te
from pydantic import ValidationError

from opoise import (
    Asset,
    AssetBounds,
    BetaBounds,
    Bounds,
    Budget,
    FactorRiskModel,
    GroupRiskShareCap,
    HierarchyReport,
    LevelReport,
    Problem,
    RiskCap,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    Turnover,
    Universe,
    load_workspace,
    save_workspace,
    solve,
)

OSQP = SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-10, "eps_rel": 1e-10, "max_iter": 200000, "polish": True})
IDS = DATA.universe.ids()


def toy(constraints, settings=None, **kw):
    universe = Universe(assets=[Asset(id="A"), Asset(id="B")])
    risk = FactorRiskModel(asset_ids=["A", "B"], factor_ids=["F"], exposures=[[0.0], [0.0]],
                           factor_covariance=[[0.01]], specific_variance=[0.04, 0.01])
    return Problem(universe=universe, risk_model=risk, objective=[RiskTerm(aversion=1.0)],
                   constraints=constraints, settings=settings or SolverSettings(solver_options=TIGHT), **kw)


def toy_levels(cap_priority, floor_priority, settings=None):
    return toy([Budget(name="budget"),
                AssetBounds(name="a_cap", per_asset={"A": Bounds(upper=0.3)}, priority=cap_priority),
                AssetBounds(name="a_floor", per_asset={"A": Bounds(lower=0.5)}, priority=floor_priority)], settings)


STARTS = "infeasible as stated; relaxed priority constraints level by level:"

H1 = [
    ("H1a", 1, 2, 4, 0.3, 0.0085, [(0.0, 1e-6), (0.199999, 0.2)], ["a_floor[A]"]),
    ("H1b", 2, 1, 4, 0.5, 0.0125, [(0.0, 1e-6), (0.199999, 0.2)], ["a_cap[A]"]),
    ("H1c", 1, 1, 3, 0.3, 0.0085, [(0.2, 0.200001)], ["a_floor[A]"]),
]


@pytest.mark.parametrize("case", H1, ids=[c[0] for c in H1])
def test_h1_toy_levels(case):
    _, cap_priority, floor_priority, solves, w_a, objective, levels, relaxed = case
    result = solve(toy_levels(cap_priority, floor_priority))
    assert result.status == "optimal"
    assert result.hierarchy.solves == solves and result.hierarchy.relaxed is True
    assert result.weights["A"] == pytest.approx(w_a, abs=2e-6)
    assert result.objective_value == pytest.approx(objective, abs=1e-7)
    assert len(result.hierarchy.levels) == len(levels)
    for report, (minimum, cap) in zip(result.hierarchy.levels, levels):
        assert report.minimum == pytest.approx(minimum, abs=2e-6)
        assert report.cap == pytest.approx(cap, abs=2e-6)
        assert report.violation <= report.cap + 1e-9
    assert result.diagnostics.relaxed == relaxed
    assert result.message.startswith(STARTS)
    for name, priority in (("a_cap[A]", cap_priority), ("a_floor[A]", floor_priority)):
        r = row(result, name)
        assert r.mode == "priority" and r.priority == priority
    assert all(isinstance(r.dual, float) for r in result.diagnostics.constraints)


def test_h2_feasible_as_stated_never_relaxes():
    result = solve(toy([Budget(name="budget"),
                        AssetBounds(name="a_cap", per_asset={"A": Bounds(upper=0.3)}, priority=1)]))
    assert result.status == "optimal"
    assert result.weights["A"] == pytest.approx(0.2, abs=1e-6) and result.weights["B"] == pytest.approx(0.8, abs=1e-6)
    assert result.objective_value == pytest.approx(0.008, abs=1e-8)
    assert result.hierarchy.relaxed is False and result.hierarchy.solves == 1
    level = result.hierarchy.levels[0]
    assert level.minimum is None and level.cap is None and level.violation == pytest.approx(0.0, abs=1e-9)
    assert result.message == ""


def synth(priorities, **kw):
    return problem([RiskTerm(aversion=1.0)],
                   [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                    BetaBounds(name="beta_min", lower=1.3, priority=priorities[0]),
                    RiskCap(name="te", active=True, limit=0.02, priority=priorities[1])], **kw)


def vector(result):
    return np.array([result.weights[i] for i in IDS])


def test_h3a_synthetic_beta_first():
    result = solve(synth((1, 2)))
    w = vector(result)
    assert result.status == "optimal" and result.hierarchy.solves == 4
    assert BETA @ w >= 1.3 - 2e-6
    assert te(w) == pytest.approx(0.1375970722, abs=1e-5)
    assert result.objective_value == pytest.approx(0.07023251354, abs=1e-5)
    first, second = result.hierarchy.levels
    assert first.minimum == pytest.approx(0.0, abs=1e-7) and first.cap == pytest.approx(1e-6, abs=1e-7)
    assert second.minimum == pytest.approx(0.1175970718, abs=1e-5)


def test_h3b_synthetic_te_first():
    result = solve(synth((2, 1)))
    w = vector(result)
    assert result.status == "optimal" and result.hierarchy.solves == 4
    assert te(w) <= 0.02 + 2e-6
    assert BETA @ w == pytest.approx(1.058669761, abs=1e-5)
    assert result.objective_value == pytest.approx(0.03622446085, abs=1e-5)
    assert result.hierarchy.levels[1].minimum == pytest.approx(0.2413292394, abs=1e-5)


def test_h4a_independent_check_beta_first():
    result = solve(synth((1, 2)))
    w = cp.Variable(len(IDS))
    chol = np.linalg.cholesky(SIGMA)
    check = cp.Problem(cp.Minimize(cp.norm(chol.T @ (w - BENCH))), [cp.sum(w) == 1, w >= 0, BETA @ w >= 1.3])
    check.solve(solver="CLARABEL", **TIGHT)
    assert float(check.value) - 0.02 == pytest.approx(0.1175976916, abs=1e-5)
    level = result.hierarchy.levels[1]
    assert level.minimum == pytest.approx(float(check.value) - 0.02, abs=1e-5)
    assert level.violation <= level.cap + 1e-9


def test_h4b_independent_check_te_first():
    result = solve(synth((2, 1)))
    w = cp.Variable(len(IDS))
    chol = np.linalg.cholesky(SIGMA)
    check = cp.Problem(cp.Maximize(BETA @ w), [cp.sum(w) == 1, w >= 0, cp.norm(chol.T @ (w - BENCH)) <= 0.02])
    check.solve(solver="CLARABEL", **TIGHT)
    assert 1.3 - float(check.value) == pytest.approx(0.2413319669, abs=1e-5)
    level = result.hierarchy.levels[1]
    assert level.minimum == pytest.approx(1.3 - float(check.value), abs=1e-5)
    assert result.hierarchy.levels[0].violation <= 1e-6 + 1e-9


def test_h5_hard_rows_infeasible():
    p = problem([RiskTerm(aversion=1.0)],
                [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0), BetaBounds(name="beta_min", lower=5.0),
                 RiskCap(name="te", active=True, limit=0.02, priority=1)])
    result = solve(p)
    assert result.status == "infeasible" and result.weights is None
    assert result.infeasibility.conflict_set == ["budget", "long_only", "beta_min"]
    assert result.infeasibility.solves == 4
    assert result.message.startswith("the hard constraints are infeasible on their own")
    assert result.hierarchy.solves == 2
    assert all(level.violation is None for level in result.hierarchy.levels)
    off = solve(p.model_copy(update={"settings": SolverSettings(solver_options=TIGHT, diagnose_infeasibility=False)}))
    assert off.status == "infeasible" and off.infeasibility is None
    assert off.message.endswith("(diagnosis disabled)")


def test_h6_soft_and_priority_together():
    constraints = [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                   BetaBounds(name="beta_min", lower=1.3, priority=1), RiskCap(name="te", active=True, limit=0.02, priority=2),
                   Turnover(name="turnover", limit=0.2, soft=SoftSpec(penalty=0.05))]
    result = solve(problem([RiskTerm(aversion=1.0)], constraints, initial_holdings=DATA.benchmark))
    # The final hierarchy solve is a degenerate conic QP, and TIGHT is only just
    # certifiable (see helpers.py): Clarabel certifies 1e-9 gap and feasibility on
    # aarch64 but only reaches "almost solved" on some x86_64 CPUs, which cvxpy
    # maps to optimal_inaccurate. The documented contract is "optimal_inaccurate
    # when any step reported reduced accuracy", and every value below still holds
    # to the asserted tolerance on both architectures (objective 0.11390524 vs
    # 0.11390530, all rows within 1e-9 of their bounds).
    assert result.status in ("optimal", "optimal_inaccurate")
    assert result.hierarchy.solves == 4
    if result.status == "optimal_inaccurate":
        assert result.message.endswith("solver reported reduced accuracy")
    assert result.objective_value == pytest.approx(0.1139053024, abs=1e-5)
    turnover = row(result, "turnover")
    assert turnover.violation == pytest.approx(0.8734502752, abs=1e-5)
    assert turnover.penalty == pytest.approx(0.04367251376, abs=1e-6)
    w = vector(result)
    # The reported objective and the values recomputed from the weights agree to
    # machine precision on a certified solve but differ by the solver's remaining
    # duality gap for the L1 epigraph otherwise (2e-16 on aarch64, 3.4e-8 on
    # x86_64 at TIGHT), so bound it by the solver's accuracy: 1e-7 is about 3x
    # the 3.4e-8 measured on x86_64.
    assert abs(result.objective_value - float(w @ SIGMA @ w) - result.diagnostics.penalty) <= 1e-7
    assert result.hierarchy.levels[1].minimum == pytest.approx(0.1175970719, abs=1e-5)
    assert "te" in result.diagnostics.relaxed and "turnover" in result.diagnostics.relaxed


def test_h7_hierarchy_tol():
    settings = SolverSettings(solver_options=TIGHT, hierarchy_tol=1e-3)
    result = solve(toy_levels(2, 1, settings))
    assert result.weights["A"] == pytest.approx(0.499, abs=1e-6) and result.weights["B"] == pytest.approx(0.501, abs=1e-6)
    assert result.objective_value == pytest.approx(0.01247005, abs=1e-8)
    assert result.hierarchy.tol == 1e-3
    assert result.hierarchy.levels[0].cap == pytest.approx(0.001, abs=1e-6)
    assert result.hierarchy.levels[1].minimum == pytest.approx(0.199, abs=1e-6)


def test_h8_osqp():
    result = solve(toy_levels(1, 2, OSQP))
    assert result.status == "optimal" and result.hierarchy.solves == 4
    assert result.weights["A"] == pytest.approx(0.3, abs=2e-6) and result.weights["B"] == pytest.approx(0.7, abs=2e-6)
    assert result.objective_value == pytest.approx(0.0085, abs=1e-7)


def failing_on(monkeypatch, call_number):
    from opoise import hierarchy

    real = hierarchy.run
    calls = []

    def wrapper(cvx, settings):
        calls.append(1)
        if len(calls) == call_number:
            return "solver_error", 0.0, "boom"
        return real(cvx, settings)

    monkeypatch.setattr(hierarchy, "run", wrapper)


def test_h9_statuses(monkeypatch):
    failing_on(monkeypatch, 2)
    result = solve(toy_levels(1, 2))
    assert result.status == "error" and result.message == "priority level 2: boom" and result.weights is None
    assert result.hierarchy.levels[0].minimum == pytest.approx(0.0, abs=1e-7)
    assert result.hierarchy.levels[1].minimum is None
    assert all(level.violation is None for level in result.hierarchy.levels)
    monkeypatch.undo()
    failing_on(monkeypatch, 3)
    result = solve(toy_levels(1, 2))
    assert result.status == "error" and result.message == "final hierarchy solve: boom" and result.weights is None
    assert result.hierarchy.levels[1].minimum == pytest.approx(0.199999, abs=2e-6)
    assert all(level.violation is None for level in result.hierarchy.levels)


def test_h10_validation():
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        Budget(name="b", priority=0)
    with pytest.raises(ValidationError, match="valid integer"):
        Budget(name="b", priority=True)
    with pytest.raises(ValidationError, match="soft and priority are mutually exclusive"):
        Budget(name="b", priority=1, soft=SoftSpec(penalty=1))
    with pytest.raises(ValidationError, match="cannot be soft or prioritised"):
        GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.3}, priority=1)
    with pytest.raises(ValidationError, match="share-of-risk caps cannot be combined"):
        problem([RiskTerm(aversion=1.0)],
                [Budget(name="budget", priority=1), GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.3})])
    with pytest.raises(ValidationError, match="greater than 0"):
        SolverSettings(hierarchy_tol=0)


def test_h11_workspace_round_trip(tmp_path):
    p = synth((1, 2), initial_holdings=DATA.benchmark).add_constraint(
        Turnover(name="turnover", limit=0.4, soft=SoftSpec(penalty=0.5)))
    for suffix in (".json", ".yaml"):
        path = tmp_path / f"ws{suffix}"
        save_workspace(p, path)
        assert load_workspace(path) == p
        raw = json.loads(path.read_text()) if suffix == ".json" else yaml.safe_load(path.read_text())
        by_name = {c["name"]: c for c in raw["problem"]["constraints"]}
        assert by_name["beta_min"]["priority"] == 1 and by_name["te"]["priority"] == 2
        assert "priority" not in by_name["budget"] and "priority" not in by_name["turnover"]
        assert raw["problem"]["settings"]["hierarchy_tol"] == 1e-6
    plain = problem([RiskTerm(aversion=1.0)], [Budget(name="budget")])
    assert solve(plain).hierarchy is None
    assert isinstance(solve(synth((1, 2))).hierarchy, HierarchyReport)
    assert isinstance(solve(synth((1, 2))).hierarchy.levels[0], LevelReport)
