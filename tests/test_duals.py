"""Shadow prices: the dual of every constraint row label."""
import numpy as np
import pytest
from helpers import DATA, TIGHT, W_MV, problem, te, vec

from opoise import (
    Asset,
    AssetBounds,
    BetaBounds,
    Bounds,
    Budget,
    FactorRiskModel,
    GroupBounds,
    GroupRiskShareCap,
    Problem,
    RiskCap,
    RiskTerm,
    SolverSettings,
    Turnover,
    Universe,
    solve,
)
from opoise.result import ConstraintRowReport


def toy(constraints, settings=None, **kw):
    universe = Universe(assets=[Asset(id="A"), Asset(id="B")])
    risk = FactorRiskModel(asset_ids=["A", "B"], factor_ids=["F"], exposures=[[0.0], [0.0]],
                           factor_covariance=[[0.01]], specific_variance=[0.04, 0.01])
    return Problem(universe=universe, risk_model=risk, objective=[RiskTerm(aversion=1.0)],
                   constraints=constraints, settings=settings or SolverSettings(solver_options=TIGHT), **kw)


def d3(tel, tv, s0, blo, bup, **shift):
    """D3 problem. `shift` moves one bound by t: budget, te, turnover, sectors, beta (floats) or long_only=(asset_id, t)."""
    lo_id, lo_t = shift.get("long_only", (None, 0.0))
    moved = lambda v: None if v is None else v + shift.get("beta", 0.0)
    cons = [Budget(name="budget", total=1.0 + shift.get("budget", 0.0)),
            AssetBounds(name="long_only", lower=0.0, per_asset={lo_id: Bounds(lower=lo_t)} if lo_id else {}),
            RiskCap(name="te", active=True, limit=tel + shift.get("te", 0.0)),
            Turnover(name="turnover", limit=tv + shift.get("turnover", 0.0)),
            GroupBounds(name="sectors", attribute="sector", bounds={"S0": Bounds(upper=s0 + shift.get("sectors", 0.0))}),
            BetaBounds(name="beta", lower=moved(blo), upper=moved(bup))]
    return problem([RiskTerm(aversion=1.0)], cons, initial_holdings=DATA.benchmark)


def fd(build, h=1e-5):
    up, dn = solve(build(h)), solve(build(-h))
    assert up.status == dn.status == "optimal"
    return (up.objective_value - dn.objective_value) / (2 * h)


def test_d1_binding_floor_and_budget():
    p = toy([Budget(name="budget"), AssetBounds(name="a_floor", per_asset={"A": Bounds(lower=0.5)})])
    r = solve(p)
    assert r.status == "optimal"
    np.testing.assert_allclose([r.weights["A"], r.weights["B"]], [0.5, 0.5], atol=1e-6)
    assert r.objective_value == pytest.approx(0.0125, abs=1e-8)
    floor = next(x for x in r.diagnostics.constraints if x.row == "a_floor[A]")
    assert floor.dual == pytest.approx(0.03, abs=1e-7)
    budget = next(x for x in r.diagnostics.constraints if x.row == "budget")
    assert budget.dual == pytest.approx(0.01, abs=1e-7)
    from opoise.compiler import compile_problem, emit, emit_parts
    compiled = compile_problem(p)
    assert [part.kind for part in compiled.parts["budget"]] == ["equality"]
    for row in compiled.rows:
        direct = emit(row)
        parts = emit_parts(row)
        assert len(direct) == len(parts)
        assert [type(c) for c in direct] == [type(part.constraint) for part in parts]


def test_d1b_binding_upper_has_negative_dual():
    r = solve(toy([Budget(name="budget"), AssetBounds(name="a_cap", per_asset={"A": Bounds(upper=0.1)})]))
    assert r.status == "optimal"
    np.testing.assert_allclose([r.weights["A"], r.weights["B"]], [0.1, 0.9], atol=1e-6)
    assert r.objective_value == pytest.approx(0.0085, abs=1e-8)
    cap = next(x for x in r.diagnostics.constraints if x.row == "a_cap[A]")
    assert cap.binding and cap.upper is not None and cap.lower is None
    assert cap.dual == pytest.approx(-0.01, abs=1e-7)
    for report in r.diagnostics.constraints:
        if not report.binding:
            continue
        if report.lower is not None and report.upper is None:
            assert report.dual >= 0.0
        if report.upper is not None and report.lower is None:
            assert report.dual <= 0.0


def test_d2_risk_cap_dual_matches_finite_difference():
    limit = 0.5 * te(W_MV)
    r = solve(problem([RiskTerm(aversion=1.0)],
                      [Budget(name="budget"), RiskCap(name="te", active=True, limit=limit)]))
    assert r.status == "optimal"
    np.testing.assert_allclose(vec(r.weights), 0.5 * W_MV + 0.5 * vec(DATA.benchmark), atol=1e-6)
    assert r.objective_value == pytest.approx(0.02373157855, abs=1e-8)
    caps = [x for x in r.diagnostics.constraints if x.row == "te"]
    assert caps[0].dual == pytest.approx(-0.1053925126, abs=1e-6)
    differenced = fd(lambda t: problem([RiskTerm(aversion=1.0)],
                                       [Budget(name="budget"), RiskCap(name="te", active=True, limit=limit + t)]))
    assert abs(caps[0].dual - differenced) <= 1e-5
    budget = [x for x in r.diagnostics.constraints if x.row == "budget"]
    assert budget[0].dual == pytest.approx(0.04190936624, abs=1e-6)


D3_CASES = [
    ("a", (0.06, 0.8, 0.25, None, 0.85), 0.02402618652,
     {"budget": 0.04725402137, "long_only[A006]": 0.002515001795, "long_only[A019]": 0.001470303017,
      "te": -0.09700802398, "sectors[S0]": -0.01115138915}),
    ("b", (0.06, 0.6, 0.25, None, 0.9), 0.02442689111,
     {"budget": 0.05432591802, "te": -0.0305223429, "turnover": -0.0071929701,
      "sectors[S0]": -0.01628547687}),
    ("c", (0.06, 0.8, 0.25, 0.9, None), 0.02700543338,
     {"budget": 0.015539043, "sectors[S0]": -0.005627845479, "beta": 0.04430976122}),
]


def perturb(args, label, t):
    if label == "budget":
        return d3(*args, budget=t)
    if label == "te":
        return d3(*args, te=t)
    if label == "turnover":
        return d3(*args, turnover=t)
    if label == "sectors[S0]":
        return d3(*args, sectors=t)
    if label == "beta":
        return d3(*args, beta=t)
    if label.startswith("long_only["):
        return d3(*args, long_only=(label[len("long_only["):-1], t))
    raise AssertionError(label)


@pytest.mark.parametrize("name, args, objective, duals", D3_CASES, ids=["d3a", "d3b", "d3c"])
def test_d3_binding_duals_match_finite_differences(name, args, objective, duals):
    r = solve(d3(*args))
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(objective, abs=1e-8)
    for label, value in duals.items():
        report = next(x for x in r.diagnostics.constraints if x.row == label)
        assert report.binding
        assert report.dual == pytest.approx(value, abs=1e-6)
        assert abs(report.dual - fd(lambda t, label=label: perturb(args, label, t))) <= 1e-5
    for report in r.diagnostics.constraints:
        if not report.binding:
            assert abs(report.dual) <= 1e-6


def test_d4_min_variance_closed_form():
    r = solve(problem([RiskTerm(aversion=1.0)], [Budget(name="budget")]))
    assert r.status == "optimal"
    budget = next(x for x in r.diagnostics.constraints if x.row == "budget")
    assert budget.dual == pytest.approx(0.04190936624, abs=1e-8)


def test_d5_share_cap_rows_have_no_dual():
    r = solve(problem([RiskTerm(aversion=1.0)],
                      [Budget(name="budget"),
                       GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.3})]))
    assert r.status == "optimal"
    shares = [x for x in r.diagnostics.constraints if x.constraint == "share"]
    assert shares and all(x.dual is None for x in shares)
    budget = next(x for x in r.diagnostics.constraints if x.row == "budget")
    assert isinstance(budget.dual, float)


def test_d6_first_order_solvers():
    for solver, options, tolerance in [
        ("OSQP", {"eps_abs": 1e-10, "eps_rel": 1e-10, "max_iter": 200000, "polish": True}, 1e-5),
        ("SCS", {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iters": 200000}, 1e-4),
    ]:
        p = toy([Budget(name="budget"), AssetBounds(name="a_floor", per_asset={"A": Bounds(lower=0.5)})],
                settings=SolverSettings(solver=solver, solver_options=options))
        r = solve(p)
        assert r.status in ("optimal", "optimal_inaccurate")
        floor = next(x for x in r.diagnostics.constraints if x.row == "a_floor[A]")
        assert floor.dual == pytest.approx(0.03, abs=tolerance)
    assert ConstraintRowReport(constraint="c", row="c", value=0, lower=0, upper=None,
                               slack=0, binding=True, violated=False).dual is None
