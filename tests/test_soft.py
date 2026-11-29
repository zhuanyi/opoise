"""Soft constraints: penalties, the relaxation report, validation, workspace version 2."""
import json

import pytest
import yaml
from helpers import DATA, TIGHT, W_MV, problem, row, te
from pydantic import ValidationError

from opoise import (
    Asset,
    AssetBounds,
    BetaBounds,
    Bounds,
    Budget,
    FactorRiskModel,
    GroupRiskShareCap,
    Problem,
    RiskCap,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    Turnover,
    Universe,
    WorkspaceFormatError,
    compile_problem,
    load_workspace,
    save_workspace,
    solve,
)
from opoise.soft import penalty_value
from opoise.workspace import SUPPORTED_SCHEMA_VERSIONS


def toy(constraints, settings=None, **kw):
    universe = Universe(assets=[Asset(id="A"), Asset(id="B")])
    risk = FactorRiskModel(asset_ids=["A", "B"], factor_ids=["F"], exposures=[[0.0], [0.0]],
                           factor_covariance=[[0.01]], specific_variance=[0.04, 0.01])
    return Problem(universe=universe, risk_model=risk, objective=[RiskTerm(aversion=1.0)],
                   constraints=constraints, settings=settings or SolverSettings(solver_options=TIGHT), **kw)


OSQP = SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-10, "eps_rel": 1e-10, "max_iter": 200000, "polish": True})


def soft_floor(spec, settings=None):
    return toy([Budget(name="budget"),
                AssetBounds(name="a_floor", per_asset={"A": Bounds(lower=0.5)}, soft=spec)], settings)


def variance(w):
    return 0.04 * w["A"] ** 2 + 0.01 * w["B"] ** 2


S1 = [
    ("S1a", SoftSpec(penalty=0.01), 0.3, 0.0105, 0.2, 0.002, 0.01, ["a_floor[A]"], 1e-6, 1e-6, 1e-6),
    ("S1b", SoftSpec(penalty=0.3), 0.5, 0.0125, 0.0, 0.0, 0.03, [], 1e-6, 1e-7, 1e-6),
    ("S1c", SoftSpec(penalty=0.01, scale=0.5), 0.4, 0.012, 0.1, 0.002, 0.02, ["a_floor[A]"], 1e-6, 1e-6, 1e-6),
    ("S1d", SoftSpec(penalty=0.05, norm="l2"), 0.35, 0.01025, 0.15, 0.001125, 0.015, ["a_floor[A]"], 1e-6, 1e-6, 1e-6),
    ("S1e", SoftSpec(penalty=1e6, norm="l2"), 0.5, 0.0125, 0.0, 0.0, 0.03, [], 1e-6, 1e-7, 1e-6),
    ("S1f", SoftSpec(penalty=0), 0.2, 0.008, 0.3, 0.0, None, ["a_floor[A]"], 1e-6, 1e-6, None),
    ("S1g", SoftSpec(penalty=1e-8), 0.2, 0.008, 0.3, 0.0, 1e-8, ["a_floor[A]"], 2e-6, 2e-6, 1e-9),
]


@pytest.mark.parametrize("case", S1, ids=[c[0] for c in S1])
def test_s1_soft_floor(case):
    _, spec, w_a, objective, violation, penalty, dual, relaxed, w_tol, v_tol, d_tol = case
    result = solve(soft_floor(spec))
    assert result.status == "optimal"
    assert result.weights["A"] == pytest.approx(w_a, abs=w_tol)
    assert result.objective_value == pytest.approx(objective, abs=1e-8)
    r = row(result, "a_floor[A]")
    assert r.mode == "soft"
    assert r.violation == pytest.approx(violation, abs=v_tol)
    if case[0] == "S1e":
        assert r.violation <= 1e-7 and r.penalty <= 1e-9
    elif case[0] == "S1g":
        assert r.penalty <= 1e-8
    else:
        assert r.penalty == pytest.approx(penalty, abs=1e-8)
    if dual is None:
        assert r.dual is None
    else:
        assert r.dual == pytest.approx(dual, abs=d_tol)
    assert result.diagnostics.relaxed == relaxed
    assert result.diagnostics.penalty == pytest.approx(sum(x.penalty for x in result.diagnostics.constraints), abs=1e-12)
    assert abs(result.objective_value - variance(result.weights) - result.diagnostics.penalty) <= 1e-9
    if case[0] == "S1b":
        assert r.binding
    if case[0] == "S1f":
        assert r.violated
    if case[0] == "S1a":
        assert penalty_value(spec, r.violation) == r.penalty
        with pytest.raises(ValueError, match=r"unknown constraint name\(s\): nope"):
            compile_problem(soft_floor(spec), relax=["nope"])


def test_s2_soft_budget_alone():
    result = solve(toy([Budget(name="budget", soft=SoftSpec(penalty=0.008, norm="l2"))]))
    assert result.weights["A"] == pytest.approx(0.1, abs=1e-6) and result.weights["B"] == pytest.approx(0.4, abs=1e-6)
    assert sum(result.weights.values()) == pytest.approx(0.5, abs=1e-6)
    assert result.objective_value == pytest.approx(0.004, abs=1e-8)
    r = row(result, "budget")
    assert r.violation == pytest.approx(0.5, abs=1e-6) and r.penalty == pytest.approx(0.002, abs=1e-8)
    assert r.dual == pytest.approx(0.008, abs=1e-6)


def te_problem(spec):
    return problem([RiskTerm(aversion=1.0)],
                   [Budget(name="budget"), RiskCap(name="te", active=True, limit=0.5 * te(W_MV), soft=spec)])


HARD = solve(problem([RiskTerm(aversion=1.0)],
                     [Budget(name="budget"), RiskCap(name="te", active=True, limit=0.5 * te(W_MV))]))
LAMBDA = row(HARD, "te").dual


def test_s3_soft_l1_ten_times_the_dual():
    result = solve(te_problem(SoftSpec(penalty=10 * abs(LAMBDA))))
    w = [result.weights[i] for i in DATA.universe.ids()]
    assert max(abs(a - HARD.weights[i]) for a, i in zip(w, DATA.universe.ids())) <= 1e-6
    assert row(result, "te").violation <= 1e-7
    assert result.objective_value == pytest.approx(0.02373157856, abs=1e-8)
    assert result.diagnostics.relaxed == []


def test_s4_soft_l1_half_the_dual():
    result = solve(te_problem(SoftSpec(penalty=0.5 * abs(LAMBDA))))
    r = row(result, "te")
    assert r.value == pytest.approx(0.07904438865, abs=1e-6)
    assert r.violation == pytest.approx(0.02634813287, abs=1e-6)
    assert r.penalty == pytest.approx(0.001388447962, abs=1e-8)
    assert result.objective_value == pytest.approx(0.02303735483, abs=1e-8)
    assert r.dual == pytest.approx(-0.05269624671, abs=1e-6)


def test_s5_soft_l2():
    seen = []
    for penalty, violation, objective, v_tol in ((1e2, 5.217452309e-4, 0.02370408449, 1e-7),
                                                  (1e4, 5.272445292e-6, 0.02373130093, 1e-8)):
        result = solve(te_problem(SoftSpec(penalty=penalty, norm="l2")))
        r = row(result, "te")
        assert r.violation == pytest.approx(violation, abs=v_tol)
        assert result.objective_value == pytest.approx(objective, abs=1e-8)
        seen.append((r.violation, result))
    assert seen[1][0] < seen[0][0]
    assert max(abs(seen[1][1].weights[i] - HARD.weights[i]) for i in DATA.universe.ids()) <= 2e-5


def test_s6_zero_penalty_is_unconstrained():
    result = solve(te_problem(SoftSpec(penalty=0)))
    assert max(abs(result.weights[i] - w) for i, w in zip(DATA.universe.ids(), W_MV)) <= 1e-6
    assert result.objective_value == pytest.approx(0.02095468312, abs=1e-8)
    r = row(result, "te")
    assert r.violation == pytest.approx(0.05269625578, abs=1e-6) and r.dual is None


def test_s7_osqp():
    for spec, w_a, objective in ((SoftSpec(penalty=0.01), 0.3, 0.0105), (SoftSpec(penalty=0.05, norm="l2"), 0.35, 0.01025)):
        result = solve(soft_floor(spec, OSQP))
        assert result.status == "optimal"
        assert result.weights["A"] == pytest.approx(w_a, abs=1e-6)
        assert result.objective_value == pytest.approx(objective, abs=1e-6)


def test_s8_validation():
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        SoftSpec(penalty=-1)
    with pytest.raises(ValidationError, match="'l1' or 'l2'"):
        SoftSpec(penalty=1, norm="linf")
    with pytest.raises(ValidationError, match="greater than 0"):
        SoftSpec(penalty=1, scale=0)
    with pytest.raises(ValidationError, match="finite number"):
        SoftSpec(penalty=float("inf"))
    with pytest.raises(ValidationError, match="Extra inputs"):
        SoftSpec(penalty=1, bogus=1)
    with pytest.raises(ValidationError, match="cannot be soft or prioritised"):
        GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.3}, soft=SoftSpec(penalty=1))
    with pytest.raises(ValidationError, match=r"share-of-risk caps cannot be combined with soft or prioritised "
                                              r"constraints \(constraint 'budget'\)"):
        problem([RiskTerm(aversion=1.0)],
                [Budget(name="budget", soft=SoftSpec(penalty=1)),
                 GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.3})])


def test_s9_workspace_version_2(tmp_path):
    p = problem([RiskTerm(aversion=1.0)],
                [Budget(name="budget", soft=SoftSpec(penalty=2.0, norm="l2", scale=0.1)),
                 AssetBounds(name="long_only", lower=0.0),
                 Turnover(name="turnover", limit=0.4, soft=SoftSpec(penalty=0.5))],
                initial_holdings=DATA.benchmark)
    assert SUPPORTED_SCHEMA_VERSIONS == (1, 2)
    for suffix in (".json", ".yaml"):
        path = tmp_path / f"ws{suffix}"
        save_workspace(p, path)
        assert load_workspace(path) == p
        raw = json.loads(path.read_text()) if suffix == ".json" else yaml.safe_load(path.read_text())
        assert raw["schema_version"] == 2
        assert "soft" in raw["problem"]["constraints"][0] and "soft" not in raw["problem"]["constraints"][1]
        assert "priority" not in raw["problem"]["constraints"][1]
    old = {"format": "opoise-workspace", "schema_version": 1, "problem": hard_problem().model_dump(mode="json")}
    (tmp_path / "old.json").write_text(json.dumps(old))
    assert load_workspace(tmp_path / "old.json") == hard_problem()
    (tmp_path / "new.json").write_text(json.dumps({**old, "schema_version": 3}))
    with pytest.raises(WorkspaceFormatError, match="schema_version 1 or 2"):
        load_workspace(tmp_path / "new.json")


def hard_problem():
    return problem([RiskTerm(aversion=1.0)], [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0)])


def test_s10_infeasible_with_a_soft_row():
    p = problem([RiskTerm(aversion=1.0)],
                [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0), BetaBounds(name="beta_min", lower=5.0),
                 RiskCap(name="te", active=True, limit=0.02, soft=SoftSpec(penalty=1))])
    result = solve(p)
    assert result.status == "infeasible"
    assert result.infeasibility.conflict_set == ["budget", "long_only", "beta_min"]
    assert result.infeasibility.solves == 4
