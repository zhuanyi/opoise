"""Acceptance tests of WP10: named factor groups, factor sub-block caps and weighted caps.

The toy is six assets, four factors in three disjoint groups and cross-group
covariance; the closed forms are the KKT system of a binding second-order cone.
Every expected weight and objective comes from that closed form, except where a
test says a number is a probe value.
"""
import numpy as np
import pytest
import yaml
from helpers import DATA, TIGHT
from pydantic import ValidationError

from opoise import (
    Asset,
    AssetBounds,
    Budget,
    FactorRiskModel,
    GroupRiskShareCap,
    PostTrade,
    Problem,
    RiskCap,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    Universe,
    load_workspace,
    save_workspace,
    solve,
)
from opoise.compiler import compile_problem
from opoise.errors import SolverCapabilityError

IDS = ["A", "B", "C", "D", "E", "F"]
FIDS = ["W", "I1", "I2", "ST"]
GROUPS = {"world": ["W"], "industry": ["I1", "I2"], "style": ["ST"]}
BX = np.array([[0.9, 1, 0, 1.0], [1.1, 1, 0, -0.5], [1.0, 1, 0, 0.3],
               [1.2, 0, 1, -1.0], [0.8, 0, 1, 0.6], [1.0, 0, 1, 0.2]])
VOL = np.sqrt(np.array([0.02, 0.01, 0.012, 0.004]))
CORR = np.array([[1.0, 0.3, 0.2, -0.2], [0.3, 1.0, 0.4, 0.1], [0.2, 0.4, 1.0, 0.25], [-0.2, 0.1, 0.25, 1.0]])
FX = CORR * np.outer(VOL, VOL)
DX = np.array([0.02, 0.025, 0.03, 0.025, 0.035, 0.045])
SPEC = [RiskTerm(measure="specific", aversion=1.0)]

ONE = np.ones(6)
BV = np.full(6, 1 / 6)
SIGMA = BX @ FX @ BX.T + np.diag(DX)
DM = np.diag(DX)


def sub(positions):
    p = list(positions)
    return BX[:, p] @ FX[np.ix_(p, p)] @ BX[:, p].T


M_IW = sub([0, 1, 2])
M_FAC = BX @ FX @ BX.T


def model(groups=GROUPS):
    return FactorRiskModel(asset_ids=IDS, factor_ids=FIDS, exposures=BX.tolist(), factor_covariance=FX.tolist(),
                           specific_variance=DX.tolist(), **({"factor_groups": groups} if groups is not None else {}))


def toy(constraints=(), objective=None, groups=GROUPS, solver="CLARABEL", options=TIGHT, settings=None):
    universe = Universe(assets=[Asset(id=i, attributes={"sector": "S1" if i in "ABC" else "S2"}) for i in IDS])
    return Problem(universe=universe, risk_model=model(groups), benchmark={i: 1 / 6 for i in IDS},
                   objective=objective or [RiskTerm(aversion=1.0)], constraints=[Budget(name="budget"), *constraints],
                   settings=settings or SolverSettings(solver=solver, solver_options=options))


def w(result):
    return np.array([result.weights[i] for i in IDS])


def row(result, label, diagnostics=None):
    return next(r for r in (diagnostics or result.diagnostics).constraints if r.row == label)


def check(got, want, tol):
    assert np.max(np.abs(np.asarray(got, dtype=float) - np.asarray(want, dtype=float))) <= tol


def error_of(call):
    with pytest.raises(ValidationError) as info:
        call()
    return str(info.value)


IW = {"name": "iw", "factors": ["industry", "world"]}
W_IW = (0.3796599638, 0.0343115422, 0.1363745594, -0.0926096169, 0.4261365937, 0.1161269579)


def test_g1_subblock_cap():
    p = toy([RiskCap(limit=0.17, **IW)])
    assert p.constraints[-1].measure == "factor"
    r = solve(p)
    assert r.status == "optimal"
    check(w(r), W_IW, 5e-5)
    assert abs(r.objective_value - 0.041306726291) <= 5e-9
    k = row(r, "iw")
    assert abs(k.value - 0.17) <= 1e-6 and k.binding
    assert abs(k.dual - -0.5553458738) <= 2e-5
    # the raw factor ids and the two entry orders compile to the same sorted block
    r_ids = solve(toy([RiskCap(name="iw", factors=["W", "I1", "I2"], limit=0.17)]))
    r_order = solve(toy([RiskCap(name="iw", factors=["world", "industry"], limit=0.17)]))
    check(w(r_ids), w(r), 1e-12)
    check(w(r_order), w(r), 1e-12)
    # the cap is feasible and binding: the plain minimum-variance portfolio breaks it, the
    # smallest sub-block risk over the budget meets it
    mv = np.linalg.solve(SIGMA, ONE)
    mv = mv / mv.sum()
    mv_risk = float(np.sqrt(mv @ M_IW @ mv))
    min_risk = float(np.sqrt(1.0 / (ONE @ (np.linalg.pinv(M_IW) @ ONE))))
    assert mv_risk > 0.17 > min_risk
    assert abs(mv_risk - 0.180420118998) <= 1e-9
    assert abs(min_risk - 0.083103) <= 1e-6


def test_g2_weighted_cap():
    r = solve(toy([RiskCap(name="wr", weights={"factor": 2.0, "specific": 0.5}, limit=0.259)]))
    assert r.status == "optimal"
    assert r.diagnostics.constraints[-1].row == "wr"
    x = w(r)
    check(x, (0.3084604420, 0.1022056184, 0.1409915977, 0.0167030391, 0.3243903102, 0.1072489926), 5e-5)
    assert abs(r.objective_value - 0.038766547594) <= 5e-9
    k = row(r, "wr")
    assert abs(k.dual - -0.3702656495) <= 2e-5
    assert abs(k.value - np.sqrt(2 * x @ BX @ FX @ BX.T @ x + 0.5 * np.sum(DX * x * x))) <= 1e-12


def test_g3_subblock_plus_specific():
    p = toy([RiskCap(name="iws", measure="total", factors=["style"], limit=0.075)])
    assert p.constraints[-1].measure == "total"
    r = solve(p)
    assert r.status == "optimal"
    check(w(r), (0.2766154863, 0.1366438818, 0.1478339283, 0.1032583868, 0.2260308596, 0.1096174572), 5e-5)
    assert abs(r.objective_value - 0.038551937685) <= 5e-9
    assert abs(row(r, "iws").dual - -0.0543303010) <= 2e-5


def test_g4_equivalences():
    def same(a, b, tol=1e-8, otol=1e-10):
        ra, rb = solve(toy([a], objective=SPEC)), solve(toy([b], objective=SPEC))
        assert ra.status == rb.status == "optimal"
        assert row(ra, "c").binding
        check(w(ra), w(rb), tol)
        check(ra.objective_value, rb.objective_value, otol)

    same(RiskCap(name="c", weights={"factor": 1.0, "specific": 1.0}, limit=0.198), RiskCap(name="c", limit=0.198))
    same(RiskCap(name="c", weights={"factor": 1.0, "specific": 0.0}, limit=0.1339),
         RiskCap(name="c", measure="factor", limit=0.1339))
    same(RiskCap(name="c", factors=["world", "industry", "style"], limit=0.1339),
         RiskCap(name="c", measure="factor", limit=0.1339))
    same(RiskCap(name="c", weights={"factor": 4.0, "specific": 4.0}, limit=0.396), RiskCap(name="c", limit=0.198),
         5e-5, 5e-9)


def test_g5_active_group_cap():
    r = solve(toy([RiskCap(name="te_ind", factors=["industry"], active=True, limit=0.005)]))
    assert r.status == "optimal"
    check(w(r), (0.2889281763, 0.1128092892, 0.1417220041, 0.0780658531, 0.2629990295, 0.1154756478), 5e-5)
    assert abs(row(r, "te_ind").dual - -0.0105648796) <= 2e-5
    assert abs(r.diagnostics.active.factor_group_risk["industry"] - 0.005) <= 1e-6


def test_g6_risk_report_groups():
    r = solve(toy([RiskCap(limit=0.17, **IW)]))
    x = w(r)
    y = BX.T @ x
    report = r.diagnostics.portfolio
    assert list(report.factor_group_risk) == ["world", "industry", "style"]
    assert list(report.by_factor_group) == ["world", "industry", "style"]
    for group, positions in {"world": [0], "industry": [1, 2], "style": [3]}.items():
        want = float(np.sqrt(y[positions] @ FX[np.ix_(positions, positions)] @ y[positions]))
        assert abs(report.factor_group_risk[group] - want) <= 1e-12
    check([report.factor_group_risk[g] for g in ("world", "industry", "style")],
          (0.1218650335, 0.0873140816, 0.0490110995), 1e-5)
    check([report.by_factor_group[g] for g in ("world", "industry", "style")],
          (0.0830007588, 0.0576144749, 0.0102381486), 1e-5)
    assert abs(sum(report.by_factor_group.values()) + report.specific_contribution - report.total_risk) <= 1e-12
    # a cap on one group reports that group's stand-alone risk as its row value
    r_ind = solve(toy([RiskCap(name="ind", factors=["industry"], limit=0.095)]))
    assert abs(row(r_ind, "ind").value - r_ind.diagnostics.portfolio.factor_group_risk["industry"]) <= 1e-12
    # without groups both fields are empty and absent from a dump
    r_nog = solve(toy([], groups=None))
    assert r_nog.diagnostics.portfolio.factor_group_risk == {}
    assert r_nog.diagnostics.portfolio.by_factor_group == {}
    dumped = r_nog.diagnostics.portfolio.model_dump()
    assert "factor_group_risk" not in dumped and "by_factor_group" not in dumped


def test_g7_dual_and_soft():
    r = solve(toy([RiskCap(limit=0.17, **IW)]))
    h = 1e-4
    fp = solve(toy([RiskCap(limit=0.17 + h, **IW)])).objective_value
    fm = solve(toy([RiskCap(limit=0.17 - h, **IW)])).objective_value
    assert abs(row(r, "iw").dual - (fp - fm) / (2 * h)) <= 1e-5
    rs = solve(toy([RiskCap(limit=0.17, soft=SoftSpec(penalty=0.2), **IW)]))
    k = row(rs, "iw")
    assert k.mode == "soft"
    assert abs(k.value - 0.1765975315) <= 1e-6
    assert abs(k.violation - (k.value - 0.17)) <= 1e-12
    assert abs(k.dual - -0.2) <= 1e-5
    assert abs(rs.objective_value - 0.040141879396) <= 5e-9
    assert rs.diagnostics.relaxed == ["iw"]
    rh = solve(toy([RiskCap(limit=0.17, soft=SoftSpec(penalty=1.0), **IW)]))
    assert row(rh, "iw").violation <= 1e-8
    check(w(rh), w(r), 5e-5)


def test_g8_priority_and_infeasibility():
    rp = solve(toy([RiskCap(name="ind", factors=["industry"], limit=0.05, priority=1)]))
    assert rp.status == "optimal"
    assert rp.hierarchy.relaxed and rp.hierarchy.solves == 3
    kp = row(rp, "ind")
    assert kp.mode == "priority"
    assert abs(kp.value - 0.0872669224) <= 2e-6
    check(w(rp), (0.2997376805, 0.1227489197, 0.1494311960, 0.0662198842, 0.2535436030, 0.1083187165), 2e-5)
    assert abs(rp.objective_value - 0.038444419653) <= 1e-8
    rh = solve(toy([RiskCap(name="ind", factors=["industry"], limit=0.05)]))
    assert rh.status == "infeasible"
    assert rh.infeasibility.conflict_set == ["budget", "ind"]
    assert rh.infeasibility.solves == 3


def test_g9_post_trade():
    base = [RiskCap(limit=0.17, **IW), AssetBounds(name="long_only", lower=0.0)]
    reports = {}
    for mode in ("drop", "nearest", "resolve"):
        settings = SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.05, mode=mode))
        reports[mode] = solve(toy(base, settings=settings)).post_trade
        assert reports[mode].fixed == ["B", "D", "F"]
    resolve, drop, nearest = reports["resolve"], reports["drop"], reports["nearest"]
    assert resolve.status == "optimal" and resolve.passes == 1 and resolve.violated == []
    assert abs(row(resolve, "iw", resolve.diagnostics).value - 0.17) <= 1e-6
    assert abs(row(resolve, "iw", resolve.diagnostics).dual - -0.8427476029) <= 1e-4
    assert abs(resolve.objective_after - 0.042352788793) <= 1e-7
    assert drop.violated == ["budget"]
    assert abs(row(drop, "iw", drop.diagnostics).value - 0.1645848195) <= 1e-6
    assert abs(drop.objective_after - 0.040373248368) <= 1e-7
    assert nearest.violated == []
    assert abs(row(nearest, "iw", nearest.diagnostics).value - 0.1696499327) <= 1e-6
    assert abs(nearest.objective_after - 0.042669974647) <= 1e-7
    assert resolve.objective_after < nearest.objective_after


def test_g10_share_cap_next_to_group_cap():
    r = solve(toy([RiskCap(limit=0.17, **IW), GroupRiskShareCap(name="share", attribute="sector", caps={"S1": 0.5})]))
    assert r.status == "optimal" and r.sca.converged and r.sca.iterations == 3
    share = row(r, "share[S1]")
    assert share.value <= 0.5 + 1e-6 and share.dual is None
    cap = row(r, "iw")
    assert cap.value <= 0.17 + 1e-6 and cap.binding
    assert abs(r.objective_value - 0.041310630198) <= 1e-7


def test_g11_synthetic():
    risk_model = FactorRiskModel(**DATA.risk_model.model_dump(),
                                 factor_groups={"market": ["MARKET"], "style": ["STYLE1", "STYLE2"]})

    def syn(constraints):
        return Problem(universe=DATA.universe, risk_model=risk_model, benchmark=DATA.benchmark,
                       objective=[RiskTerm(aversion=1.0)], constraints=[Budget(name="budget"), *constraints],
                       settings=SolverSettings(solver_options=TIGHT))

    long_only = AssetBounds(name="long_only", lower=0.0)
    r0 = solve(syn([long_only]))
    assert r0.status == "optimal"
    assert abs(r0.diagnostics.portfolio.factor_group_risk["market"] - 0.1218865310) <= 1e-6
    assert abs(r0.diagnostics.portfolio.factor_group_risk["style"] - 0.0186719901) <= 1e-6
    assert abs(r0.diagnostics.active.factor_group_risk["style"] - 0.0040118222) <= 1e-6
    te = RiskCap(name="te_style", factors=["style"], active=True, limit=0.003)
    rte = solve(syn([long_only, te]))
    assert rte.status == "optimal"
    kt = row(rte, "te_style")
    assert abs(kt.value - 0.003) <= 1e-6 and kt.binding
    assert abs(kt.dual - -0.0107033018) <= 1e-5
    h = 1e-4
    fp = solve(syn([long_only, RiskCap(name="te_style", factors=["style"], active=True, limit=0.003 + h)]))
    fm = solve(syn([long_only, RiskCap(name="te_style", factors=["style"], active=True, limit=0.003 - h)]))
    assert abs(kt.dual - (fp.objective_value - fm.objective_value) / (2 * h)) <= 1e-5
    assert abs(rte.objective_value - 0.021355216663) <= 1e-8
    rw = solve(syn([long_only, RiskCap(name="wte", active=True, weights={"factor": 1.0, "specific": 0.25},
                                       limit=0.02)]))
    kw = row(rw, "wte")
    assert kw.binding
    x = np.array([rw.weights[a.id] for a in DATA.universe.assets]) - np.array(
        [DATA.benchmark.get(a.id, 0.0) for a in DATA.universe.assets])
    B, F, d = DATA.risk_model.arrays()
    assert abs(kw.value - np.sqrt(x @ B @ F @ B.T @ x + 0.25 * np.sum(d * x * x))) <= 1e-9
    assert abs(kw.dual - -0.2428379256) <= 1e-5
    assert abs(rw.objective_value - 0.025902076647) <= 1e-8


def test_g12_objective_two_terms():
    r = solve(toy([], objective=[RiskTerm(measure="factor", aversion=3.0), RiskTerm(measure="specific", aversion=0.5)]))
    assert r.status == "optimal"
    check(w(r), (0.2530786652, 0.1492245652, 0.1221106181, -0.1383220178, 0.5634735076, 0.0504346616), 1e-7)
    assert abs(r.objective_value - 0.096440114556) <= 1e-10


def test_g13_solvers():
    with pytest.raises(SolverCapabilityError, match="OSQP solves QPs only"):
        solve(toy([RiskCap(limit=0.17, **IW)], solver="OSQP", options={}))
    r = solve(toy([RiskCap(limit=0.17, **IW)], solver="SCS",
                  options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iters": 200000}))
    assert r.status == "optimal"
    check(w(r), W_IW, 5e-5)


def test_g14_compiles_to_one_cone():
    caps = [RiskCap(name="k", factors=["industry", "world"], limit=0.17),
            RiskCap(name="k", factors=["industry"], active=True, limit=0.005),
            RiskCap(name="k", measure="total", factors=["style"], limit=0.075),
            RiskCap(name="k", weights={"factor": 2.0, "specific": 0.5}, limit=0.259),
            RiskCap(name="k", factors=["style"], weights={"factor": 1.0, "specific": 0.5}, limit=0.08),
            RiskCap(name="k", weights={"factor": 1.0, "specific": 0.0}, limit=0.17)]
    for cap in caps:
        compiled = compile_problem(toy([cap]))
        assert compiled.cvx.is_dcp() and not compiled.cvx.is_qp()
        last = compiled.rows[-1]
        assert last.convex and last.expr.shape == (1,)
    compiled = compile_problem(toy([RiskCap(limit=0.17, **IW)]))
    data, _, _ = compiled.cvx.get_problem_data("CLARABEL")
    assert data["dims"].soc == [4]


def test_g15_factor_group_validation():
    cases = [
        ({"": ["W"]}, "factor_groups: a group name must not be empty"),
        ({"W": ["W"]}, "factor_groups: group 'W' has the name of a factor"),
        ({"industry": []}, "factor_groups: group 'industry' is empty"),
        ({"industry": ["I1", "X9"]}, "factor_groups: group 'industry': unknown factor 'X9'"),
        ({"industry": ["I1", "I1"]}, "factor_groups: group 'industry': duplicate factor 'I1'"),
        ({"industry": ["I1", "I2"], "market": ["W", "I1"]}, "factor_groups: factor 'I1' is in groups 'industry' and 'market'"),
        ({"industry": "I1"}, "Input should be a valid list"),
    ]
    for groups, message in cases:
        assert message in error_of(lambda groups=groups: model(groups))
    assert list(model().model_dump()) == ["asset_ids", "factor_ids", "exposures", "factor_covariance",
                                          "specific_variance", "factor_groups"]
    assert "factor_groups" not in model(None).model_dump()


def test_g16_risk_cap_validation():
    cases = [
        ({"factors": []}, "List should have at least 1 item after validation, not 0"),
        ({"measure": "specific", "factors": ["industry"]}, "factors requires measure 'factor' or 'total'"),
        ({"weights": {"factor": -1.0, "specific": 1.0}}, "Input should be greater than or equal to 0"),
        ({"weights": {"risk": 1.0, "specific": 1.0}}, "Input should be 'factor' or 'specific'"),
        ({"weights": {"factor": 1.0}}, "weights: expected the keys 'factor' and 'specific'"),
        ({"weights": {}}, "weights: expected the keys 'factor' and 'specific'"),
        ({"weights": {"factor": 0.0, "specific": 0.0}}, "weights: at least one weight must be positive"),
        ({"measure": "factor", "weights": {"factor": 1.0, "specific": 1.0}}, "weights requires measure 'total'"),
        ({"weights": {"factor": float("nan"), "specific": 1.0}}, "Input should be a finite number"),
        ({"weights": {"factor": float("inf"), "specific": 1.0}}, "Input should be a finite number"),
        ({"factors": ["industry"], "weights": {"factor": 0.0, "specific": 1.0}},
         "factors has no effect with a factor weight of 0"),
        ({"factors": "industry"}, "Input should be a valid list"),
    ]
    for fields, message in cases:
        assert message in error_of(lambda fields=fields: RiskCap(name="c", limit=0.1, **fields))
    assert RiskCap(name="c", limit=0.1, factors=["industry"]).measure == "factor"
    assert RiskCap(name="c", limit=0.1, factors=["industry"], measure="total").measure == "total"
    assert RiskCap(name="c", limit=0.1, weights={"factor": 2.0, "specific": 0.5}).measure == "total"
    plain = RiskCap(name="te", limit=0.05)
    assert plain.model_dump(mode="json") == {"name": "te", "type": "risk_cap", "measure": "total",
                                             "active": False, "limit": 0.05}
    for cap in (RiskCap(name="c", limit=0.1, factors=["industry"]),
                RiskCap(name="c", limit=0.1, weights={"factor": 2.0, "specific": 0.5}),
                RiskCap(name="c", limit=0.1, factors=["style"], weights={"factor": 1.0, "specific": 0.5}),
                plain):
        assert RiskCap.model_validate(cap.model_dump(mode="json")) == cap


def test_g17_problem_validation():
    cases = [
        (["industry", "growth"], GROUPS, "constraint 'c': unknown factor or factor group 'growth'"),
        (["industry", "industry"], GROUPS, "constraint 'c': factor 'I1' is selected twice"),
        (["industry", "I2"], GROUPS, "constraint 'c': factor 'I2' is selected twice"),
        (["W", "W"], GROUPS, "constraint 'c': factor 'W' is selected twice"),
        (["industry"], None, "constraint 'c': unknown factor or factor group 'industry'"),
    ]
    for entries, groups, message in cases:
        cap = RiskCap(name="c", limit=0.1, factors=entries)
        assert message in error_of(lambda cap=cap, groups=groups: toy([cap], groups=groups))
    toy([RiskCap(name="c", limit=0.1, factors=["W", "ST"])], groups=None)
    p = toy([{"type": "risk_cap", "name": "iw", "factors": ["industry", "world"], "limit": 0.17}])
    assert p.constraints[-1].measure == "factor"
    toy([{"type": "risk_cap", "name": "iw", "factors": ["industry", "world"], "limit": 0.17,
          "soft": {"penalty": 0.2}},
         RiskCap(name="te", factors=["style"], active=True, limit=0.01, priority=1)])
    message = "share-of-risk caps cannot be combined with soft or prioritised constraints"
    assert message in error_of(lambda: toy([GroupRiskShareCap(name="s", attribute="sector", caps={"S1": 0.5}),
                                            RiskCap(name="c", factors=["industry"], limit=0.1,
                                                   soft=SoftSpec(penalty=1.0))]))


def test_g18_workspace(tmp_path):
    p = toy([RiskCap(name="iw", factors=["industry", "world"], limit=0.17),
             RiskCap(name="wr", weights={"factor": 2.0, "specific": 0.5}, limit=0.259),
             RiskCap(name="sws", measure="total", factors=["style"], weights={"factor": 1.0, "specific": 0.5},
                    limit=0.08)])
    constraints = [{"name": "iw", "type": "risk_cap", "measure": "factor", "active": False, "limit": 0.17,
                    "factors": ["industry", "world"]},
                   {"name": "wr", "type": "risk_cap", "measure": "total", "active": False, "limit": 0.259,
                    "weights": {"factor": 2.0, "specific": 0.5}},
                   {"name": "sws", "type": "risk_cap", "measure": "total", "active": False, "limit": 0.08,
                    "factors": ["style"], "weights": {"factor": 1.0, "specific": 0.5}}]
    for suffix in (".json", ".yaml"):
        path = tmp_path / f"grouped{suffix}"
        save_workspace(p, path)
        assert load_workspace(path) == p
        raw = yaml.safe_load(path.read_text())
        assert raw["schema_version"] == 2
        assert raw["problem"]["risk_model"]["factor_groups"] == GROUPS
        assert raw["problem"]["constraints"][1:] == constraints
