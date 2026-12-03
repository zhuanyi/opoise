"""Standard-deviation risk term (RiskStdTerm): closed forms, cone class, interactions, validation, workspace."""
import itertools
import json
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from scipy.optimize import brentq

import opoise
from opoise import (
    AlphaSignal,
    AlphaTerm,
    AlphaUncertaintyTerm,
    Asset,
    AssetBounds,
    Budget,
    Cardinality,
    FactorRiskModel,
    GroupRiskShareCap,
    MipSettings,
    PostTrade,
    Problem,
    RiskCap,
    RiskStdTerm,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    Universe,
    compile_problem,
    load_workspace,
    objective_types,
    save_workspace,
    solve,
)
from opoise.compiler import CompileContext
from opoise.errors import SolverCapabilityError

TIGHT = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
SCS_TIGHT = {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iters": 200000}
IDS = ["A", "B", "C", "D", "E", "F"]
FIDS = ["W", "I1", "I2", "ST"]
GROUPS = {"world": ["W"], "industry": ["I1", "I2"], "style": ["ST"]}
BX = np.array([[0.9, 1, 0, 1.0], [1.1, 1, 0, -0.5], [1.0, 1, 0, 0.3],
               [1.2, 0, 1, -1.0], [0.8, 0, 1, 0.6], [1.0, 0, 1, 0.2]])
VOL = np.sqrt(np.array([0.02, 0.01, 0.012, 0.004]))
CORR = np.array([[1.0, 0.3, 0.2, -0.2], [0.3, 1.0, 0.4, 0.1], [0.2, 0.4, 1.0, 0.25], [-0.2, 0.1, 0.25, 1.0]])
FX = CORR * np.outer(VOL, VOL)
DX = np.array([0.02, 0.025, 0.03, 0.025, 0.035, 0.045])
SIG = BX @ FX @ BX.T + np.diag(DX)
ALPHA = np.array([0.03, 0.01, 0.02, -0.01, 0.04, 0.0])
BENCH = np.full(6, 1 / 6)
ONE = np.ones(6)
LO = AssetBounds(name="long_only", lower=0.0, upper=1.0)
OSQP_MESSAGE = (
    "OSQP solves QPs only; this problem has cone rows "
    "(risk_cap, group_risk_cap, or a transaction_cost_cap with market impact) "
    "or a cone objective term (alpha_uncertainty, risk_std, or transaction_cost with impact_power 1.5); "
    "use CLARABEL, SCS or MOSEK"
)


def model(groups=GROUPS):
    return FactorRiskModel(asset_ids=IDS, factor_ids=FIDS, exposures=BX.tolist(), factor_covariance=FX.tolist(),
                           specific_variance=DX.tolist(), **({"factor_groups": groups} if groups is not None else {}))


def toy(objective, constraints=(), groups=GROUPS, solver="CLARABEL", options=TIGHT, alpha=True, settings=None,
        benchmark=True):
    universe = Universe(assets=[Asset(id=i, attributes={"sector": "S1" if i in "ABC" else "S2"}) for i in IDS])
    return Problem(universe=universe, risk_model=model(groups),
                   benchmark={i: 1 / 6 for i in IDS} if benchmark else None,
                   alpha=AlphaSignal(values=dict(zip(IDS, ALPHA.tolist()))) if alpha else None,
                   objective=objective, constraints=[Budget(name="budget"), *constraints],
                   settings=settings or SolverSettings(solver=solver, solver_options=options))


def w(result):
    return np.array([result.weights[i] for i in IDS])


def row(result, label):
    return next(r for r in result.diagnostics.constraints if r.row == label)


def sub_cov(entries):
    pos = sorted({FIDS.index(f) for e in entries for f in (GROUPS.get(e) or [e])})
    return BX[:, pos] @ FX[np.ix_(pos, pos)] @ BX[:, pos].T


def mv(M):
    """argmin w'Mw subject to 1'w = 1."""
    z = np.linalg.solve(M, ONE)
    return z / z.sum()


def mean_var(alpha, M, gamma):
    """argmin -alpha'w + gamma w'Mw subject to 1'w = 1."""
    m1, ma = np.linalg.solve(M, ONE), np.linalg.solve(M, alpha)
    nu = (ma.sum() - 2 * gamma) / m1.sum()
    return (ma - nu * m1) / (2 * gamma)


def mean_std(alpha, M, k):
    """argmin -alpha'w + k sqrt(w'Mw) subject to 1'w = 1: root of gamma = k / (2 sigma(w_gamma))."""
    def gap(g):
        x = mean_var(alpha, M, g)
        return g - k / (2 * np.sqrt(x @ M @ x))
    g = brentq(gap, 1e-6, 1e6, xtol=1e-15, rtol=1e-15, maxiter=500)
    return mean_var(alpha, M, g), g


def threshold(alpha, M):
    """sup alpha'd / sqrt(d'Md) over 1'd = 0."""
    Mi = np.linalg.inv(M)
    P = Mi - np.outer(Mi @ ONE, Mi @ ONE) / (ONE @ Mi @ ONE)
    return float(np.sqrt(alpha @ P @ alpha))


def std(x, M=SIG):
    return float(np.sqrt(x @ M @ x))


# ---------------------------------------------------------------- closed forms


def test_t1_min_std_is_min_variance():
    """T1 [C1]: min k*sigma(w) s.t. budget is the minimum-variance portfolio."""
    r = solve(toy([RiskStdTerm(aversion=0.7)], alpha=False))
    assert r.status == "optimal"
    np.testing.assert_allclose(w(r), mv(SIG), atol=1e-7)
    np.testing.assert_allclose(
        w(r), [0.2960896207, 0.1193944303, 0.1468294492, 0.0702177367, 0.2567346802, 0.1107340830], atol=1e-7)
    assert r.objective_value == pytest.approx(0.7 * std(mv(SIG)), abs=1e-9)
    assert r.objective_value == pytest.approx(0.137245432293, abs=1e-9)
    r_var = solve(toy([RiskTerm(aversion=1.0)], alpha=False))
    np.testing.assert_allclose(w(r), w(r_var), atol=1e-7)


def test_t2_mean_std_closed_form_and_motivation():
    """T2 [C2]: -alpha'w + k sigma(w) s.t. budget vs the 1-D root find; variance aversion is solution dependent."""
    k = 0.5
    ws, g = mean_std(ALPHA, SIG, k)
    assert g == pytest.approx(1.161059158011, abs=1e-9)
    assert std(ws) == pytest.approx(0.215320639155, abs=1e-9)
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=k)]))
    assert r.status == "optimal"
    np.testing.assert_allclose(w(r), ws, atol=5e-6)
    assert r.objective_value == pytest.approx(-ALPHA @ ws + k * std(ws), abs=1e-9)
    assert r.objective_value == pytest.approx(0.066685154793, abs=1e-9)
    # the variance term at the solution's own gamma = k / (2 sigma*) has the same optimum ...
    r_eq = solve(toy([AlphaTerm(), RiskTerm(aversion=g)]))
    np.testing.assert_allclose(w(r_eq), ws, atol=1e-7)
    # ... but the naive variance term with aversion k does not
    r_naive = solve(toy([AlphaTerm(), RiskTerm(aversion=k)]))
    assert np.max(np.abs(w(r_naive) - ws)) > 0.3
    # and gamma* moves with the inputs, so no fixed variance aversion reproduces the term
    assert mean_std(2 * ALPHA, SIG, k)[1] == pytest.approx(0.717415821286, abs=1e-9)
    assert mean_std(ALPHA, SIG, 0.4)[1] == pytest.approx(0.873357090109, abs=1e-9)


def test_t3_unbounded_below_threshold():
    """T3 [C2]: with a budget only, an aversion below sup alpha'd/sigma(d) leaves the problem unbounded."""
    thr = threshold(ALPHA, SIG)
    assert thr == pytest.approx(0.206675461788, abs=1e-9)
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.9 * thr)]))
    assert r.status == "unbounded" and r.weights is None


def test_t4_active_budget_only_is_benchmark_or_unbounded():
    """T4 [C3]: the active term is homogeneous in w - b: optimum at w = b above the threshold, unbounded below."""
    thr = threshold(ALPHA, SIG)
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=1.1 * thr, active=True)]))
    assert r.status == "optimal"
    np.testing.assert_allclose(w(r), BENCH, atol=1e-7)
    assert r.objective_value == pytest.approx(-ALPHA @ BENCH, abs=1e-8)
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.9 * thr, active=True)]))
    assert r.status == "unbounded"
    r = solve(toy([RiskStdTerm(aversion=1.0, active=True)], alpha=False))
    assert r.status == "optimal"
    np.testing.assert_allclose(w(r), BENCH, atol=1e-9)
    assert abs(r.objective_value) <= 1e-10


def test_t5_active_long_only_matches_variance_fixed_point():
    """T5 [C4]: -alpha'w + 0.1 TE(w), long-only: equals the variance problem at gamma* = k / (2 TE*)."""
    k = 0.1
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=k, active=True)], [LO]))
    assert r.status == "optimal"
    oracle = [0.3940130969, 0.0, 0.0160298645, 0.0, 0.5899570375, 0.0]
    np.testing.assert_allclose(w(r), oracle, atol=5e-5)
    assert r.objective_value == pytest.approx(-0.024137224608, abs=1e-9)
    te = std(w(r) - BENCH)
    assert te == pytest.approx(0.116020470940, abs=2e-5)
    r_eq = solve(toy([AlphaTerm(), RiskTerm(aversion=k / (2 * te), active=True)], [LO]))
    np.testing.assert_allclose(w(r_eq), w(r), atol=5e-5)
    assert [i for i, v in zip(IDS, w(r)) if v < 1e-7] == ["B", "D", "F"]


def test_t6_weighted_and_subblock_closed_forms():
    """T6 [C5]: weighted, sub-block + specific and factor sub-block terms against numpy closed forms."""
    M = 2 * BX @ FX @ BX.T + 0.5 * np.diag(DX)
    r = solve(toy([RiskStdTerm(aversion=1.0, weights={"factor": 2.0, "specific": 0.5})], alpha=False))
    np.testing.assert_allclose(w(r), mv(M), atol=1e-7)
    assert r.objective_value == pytest.approx(0.257462840344, abs=1e-9)
    M = sub_cov(["style"]) + np.diag(DX)
    r = solve(toy([RiskStdTerm(aversion=1.0, measure="total", factors=["style"])], alpha=False))
    np.testing.assert_allclose(w(r), mv(M), atol=1e-7)
    assert r.objective_value == pytest.approx(0.068543437375, abs=1e-9)
    # factor sub-block next to a variance term: 2 Sigma w + (k / s) M w = nu 1 with s = sqrt(w'Mw)
    M, k = sub_cov(["industry"]), 0.05
    def wfix(s):
        z = np.linalg.solve(2 * SIG + (k / s) * M, ONE)
        return z / z.sum()
    s = brentq(lambda s: s - std(wfix(s), M), 1e-4, 1.0, xtol=1e-15, rtol=1e-15)
    assert s == pytest.approx(0.087276557944, abs=1e-9)
    term = RiskStdTerm(aversion=k, factors=["industry"])
    assert term.measure == "factor"
    r = solve(toy([RiskTerm(aversion=1.0), term], alpha=False))
    np.testing.assert_allclose(w(r), wfix(s), atol=1e-6)
    assert r.objective_value == pytest.approx(wfix(s) @ SIG @ wfix(s) + k * s, abs=1e-10)
    # weighted mean-std: -alpha'w + k sqrt(w'(BFB' + 0.25 D)w)
    M = BX @ FX @ BX.T + 0.25 * np.diag(DX)
    k = 2.0 * threshold(ALPHA, M)
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=k, weights={"factor": 1.0, "specific": 0.25})]))
    wc, _ = mean_std(ALPHA, M, k)
    np.testing.assert_allclose(w(r), wc, atol=1e-5)
    assert r.objective_value == pytest.approx(-ALPHA @ wc + k * std(wc, M), abs=1e-9)


VARIANTS = [
    {},
    {"active": True},
    {"measure": "factor"},
    {"measure": "specific", "active": True},
    {"factors": ["industry", "world"]},
    {"measure": "total", "factors": ["style"]},
    {"weights": {"factor": 2.0, "specific": 0.5}},
    {"weights": {"factor": 1.0, "specific": 0.0}},
    {"measure": "total", "factors": ["style"], "weights": {"factor": 1.0, "specific": 0.5}},
]


def test_t7_term_equals_aversion_times_risk_cap_measure():
    """T7: for every field combination, term = aversion * the RiskCap row of the same fields, exactly."""
    rng = np.random.default_rng(7)
    for kw in VARIANTS:
        cap = RiskCap(name="c", limit=10.0, **kw)
        term = RiskStdTerm(aversion=0.37, **kw)
        assert term.measure == cap.measure
        ctx = CompileContext(toy([term], [cap]))
        expression, cap_row = term.build(ctx), cap.build(ctx)
        for _ in range(3):
            ctx.w.value = rng.normal(size=6)
            assert expression.value == 0.37 * cap_row.expr.value[0], kw


def test_t8_compiles_to_one_cone_and_osqp_refused():
    """T8 [I1, I2]: DCP, not QP, one SOC of the expected size; OSQP refused with the extended message."""
    soc = {0: [11], 1: [11], 2: [5], 3: [7], 4: [4], 5: [8], 6: [11], 7: [5], 8: [8]}
    for index, kw in enumerate(VARIANTS):
        cvx = compile_problem(toy([AlphaTerm(), RiskStdTerm(aversion=0.5, **kw)])).cvx
        assert cvx.is_dcp() and not cvx.is_qp(), kw
        assert cvx.get_problem_data("CLARABEL")[0]["dims"].soc == soc[index], kw
    assert compile_problem(toy([AlphaTerm(), RiskTerm(aversion=0.5)])).cvx.is_qp()
    with pytest.raises(SolverCapabilityError, match=re.escape(OSQP_MESSAGE)):
        solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.5)], solver="OSQP", options={}))
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.5)], solver="SCS", options=SCS_TIGHT))
    np.testing.assert_allclose(w(r), mean_std(ALPHA, SIG, 0.5)[0], atol=1e-6)


# ---------------------------------------------------------------- interactions


def _te_capped(limit, **kw):
    return solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.5)], [LO, RiskCap(name="te", active=True, limit=limit, **kw)]))


def test_t9_dual_and_soft():
    """T9 [I3, I4]: a TE cap's dual is the derivative of the std objective; the soft cap prices at the penalty."""
    r = _te_capped(0.05)
    te = row(r, "te")
    assert te.binding and te.value == pytest.approx(0.05, abs=1e-6)
    h = 1e-4
    fd = (_te_capped(0.05 + h).objective_value - _te_capped(0.05 - h).objective_value) / (2 * h)
    assert te.dual == pytest.approx(fd, abs=1e-5)
    assert te.dual == pytest.approx(-0.1745625023, abs=1e-5)
    assert r.objective_value == pytest.approx(0.073045029807, abs=1e-8)
    rs = _te_capped(0.05, soft=SoftSpec(penalty=0.05))
    te = row(rs, "te")
    assert te.mode == "soft" and rs.diagnostics.relaxed == ["te"]
    assert te.dual == pytest.approx(-0.05, abs=1e-5)
    assert te.value == pytest.approx(0.083070714764, abs=1e-5)
    assert te.violation == pytest.approx(te.value - 0.05, abs=1e-12)
    x = w(rs)
    assert rs.objective_value == pytest.approx(-ALPHA @ x + 0.5 * std(x) + rs.diagnostics.penalty, abs=1e-8)


def test_t10_priority():
    """T10 [I5]: the hierarchy relaxes a prioritised bound under a std objective; the value is the term sum."""
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.5)],
                  [LO, RiskCap(name="te", active=True, limit=0.02),
                   AssetBounds(name="a_min", per_asset={"A": {"lower": 0.6}}, priority=1)]))
    assert r.status == "optimal" and r.hierarchy.relaxed and r.hierarchy.solves == 3
    x = w(r)
    assert r.objective_value == pytest.approx(-ALPHA @ x + 0.5 * std(x), abs=1e-9)
    assert r.objective_value == pytest.approx(0.0829015506, abs=1e-6)


@pytest.mark.parametrize("mode,violated", [("drop", ["budget"]), ("nearest", []), ("resolve", [])])
def test_t11_post_trade(mode, violated):
    """T11 [I6]: the filter measures the std objective at the filtered weights."""
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.5)], [LO],
                  settings=SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.05, mode=mode))))
    pt = r.post_trade
    assert pt.status == "optimal" and pt.fixed == ["B", "D", "F"] and pt.violated == violated
    x = np.array([pt.weights[i] for i in IDS])
    assert pt.objective_after == pytest.approx(-ALPHA @ x + 0.5 * std(x), abs=1e-10)
    assert pt.objective_before == pytest.approx(0.069009249208, abs=1e-8)


def test_t12_share_cap():
    """T12 [I7]: sequential convex approximation with a std objective converges and meets the share cap."""
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.5)],
                  [LO, GroupRiskShareCap(name="share", attribute="sector", caps={"S2": 0.4})]))
    assert r.status == "optimal" and r.sca.converged
    assert r.sca.shares["share"]["S2"] <= 0.4 + 1e-6
    assert row(r, "share[S2]").dual is None
    assert r.objective_value == pytest.approx(0.069211166327, abs=1e-6)
    assert r.objective_value >= 0.069009249208 - 1e-9


@pytest.mark.parametrize("objective,alpha,support,value", [
    ([RiskStdTerm(aversion=1.0)], False, ["A", "C", "E"], 0.202043528130),
    ([RiskStdTerm(aversion=1.0, active=True)], False, ["A", "D", "F"], 0.069735525117),
    ([AlphaTerm(), RiskStdTerm(aversion=0.3, active=True)], True, ["A", "C", "E"], -0.006093081443),
])
def test_t13_mip_cardinality(objective, alpha, support, value):
    """T13 [I8b]: SCIP solves the std objective with a binding cardinality; equals enumeration of the supports."""
    best = None
    for names in itertools.combinations(IDS, 3):
        pins = AssetBounds(name="pins", per_asset={i: {"lower": 0.0, "upper": 0.0} for i in IDS if i not in names})
        rr = solve(toy(objective, [LO, pins], alpha=alpha))
        if rr.status == "optimal" and (best is None or rr.objective_value < best[0] - 1e-12):
            best = (rr.objective_value, list(names))
    assert best[1] == support and best[0] == pytest.approx(value, abs=1e-9)
    r = solve(toy(objective, [LO, Cardinality(name="card", upper=3)], alpha=alpha,
                  settings=SolverSettings(solver_options=TIGHT, mip=MipSettings(gap=0.0))))
    assert r.status == "optimal" and r.mip.held == support and r.mip.polished
    assert r.objective_value == pytest.approx(value, abs=1e-9)
    r = solve(toy([RiskStdTerm(aversion=1.0)], [LO, Cardinality(name="card", upper=3)], alpha=False,
                  settings=SolverSettings(solver_options=TIGHT, mip=MipSettings(method="heuristic"))))
    assert r.status == "optimal" and r.mip.stop == "converged" and r.mip.held == ["A", "C", "E"]


def test_t14_zero_risk_point():
    """T14 [I11]: at sigma = 0 (the norm's kink) Clarabel and SCS return the benchmark as optimal."""
    for solver, options in (("CLARABEL", TIGHT), ("SCS", SCS_TIGHT)):
        r = solve(toy([RiskStdTerm(aversion=1.0, active=True)], [LO], solver=solver, options=options, alpha=False))
        assert r.status == "optimal", solver
        np.testing.assert_allclose(w(r), BENCH, atol=1e-8)
        assert abs(r.objective_value) <= 1e-10
        assert r.diagnostics.active.total_risk <= 1e-10
    r = solve(toy([AlphaTerm(), RiskStdTerm(aversion=0.3, active=True)], [LO]))
    assert r.status == "optimal"
    np.testing.assert_allclose(w(r), BENCH, atol=1e-8)
    assert r.objective_value == pytest.approx(-0.015, abs=1e-9)


# ---------------------------------------------------------------- validation, workspace, registry


@pytest.mark.parametrize("kw,message", [
    ({"aversion": 0.0}, "Input should be greater than 0"),
    ({"aversion": 1.0, "factors": []}, "List should have at least 1 item after validation, not 0"),
    ({"aversion": 1.0, "measure": "specific", "factors": ["industry"]}, "factors requires measure 'factor' or 'total'"),
    ({"aversion": 1.0, "weights": {"factor": -1.0, "specific": 1.0}}, "Input should be greater than or equal to 0"),
    ({"aversion": 1.0, "weights": {"risk": 1.0, "specific": 1.0}}, "Input should be 'factor' or 'specific'"),
    ({"aversion": 1.0, "weights": {"factor": 1.0}}, "weights: expected the keys 'factor' and 'specific'"),
    ({"aversion": 1.0, "weights": {}}, "weights: expected the keys 'factor' and 'specific'"),
    ({"aversion": 1.0, "weights": {"factor": 0.0, "specific": 0.0}}, "weights: at least one weight must be positive"),
    ({"aversion": 1.0, "measure": "factor", "weights": {"factor": 1.0, "specific": 1.0}}, "weights requires measure 'total'"),
    ({"aversion": 1.0, "weights": {"factor": float("nan"), "specific": 1.0}}, "Input should be a finite number"),
    ({"aversion": 1.0, "factors": ["industry"], "weights": {"factor": 0.0, "specific": 1.0}},
     "factors has no effect with a factor weight of 0"),
    ({"aversion": 1.0, "factors": "industry"}, "Input should be a valid list"),
    ({"aversion": 1.0, "limit": 0.1}, "Extra inputs are not permitted"),
    ({}, "Field required"),
])
def test_t15_term_validation(kw, message):
    """T15 [I10]: the same field rules and messages as RiskCap."""
    with pytest.raises(ValidationError, match=re.escape(message)):
        RiskStdTerm(**kw)


def test_t16_measure_default_and_problem_validation():
    """T16 [I10]: measure default, the factor cross-check against the risk model, the benchmark check."""
    assert RiskStdTerm(aversion=1.0, factors=["industry"]).measure == "factor"
    assert RiskStdTerm(aversion=1.0, factors=["industry"], measure="total").measure == "total"
    assert RiskStdTerm(aversion=1.0, factors=["industry"], weights={"factor": 1.0, "specific": 1.0}).measure == "total"
    assert RiskStdTerm.model_validate({"type": "risk_std", "aversion": 1.0, "factors": ["industry"]}).measure == "factor"
    p = Problem.model_validate({**toy([RiskTerm(aversion=1.0)]).model_dump(exclude={"objective"}),
                                "objective": [{"type": "risk_std", "aversion": 1.0, "factors": ["industry"]}]})
    assert isinstance(p.objective[0], RiskStdTerm) and p.objective[0].measure == "factor"
    for objective, groups, message in (
        ([RiskStdTerm(aversion=1.0, factors=["industry", "growth"])], GROUPS,
         "objective term 0 (risk_std): unknown factor or factor group 'growth'"),
        ([RiskTerm(aversion=1.0), RiskStdTerm(aversion=1.0, factors=["industry", "I1"])], GROUPS,
         "objective term 1 (risk_std): factor 'I1' is selected twice"),
        ([RiskStdTerm(aversion=1.0, factors=["industry"])], None,
         "objective term 0 (risk_std): unknown factor or factor group 'industry'"),
    ):
        with pytest.raises(ValidationError, match=re.escape(message)):
            toy(objective, groups=groups)
    assert toy([RiskStdTerm(aversion=1.0, factors=["W", "ST"])], groups=None).objective[0].factors == ["W", "ST"]
    with pytest.raises(ValidationError, match=re.escape("objective term 0 (active risk) requires a benchmark")):
        toy([RiskStdTerm(aversion=1.0, active=True)], alpha=False, benchmark=False)


def test_t17_workspace_round_trip(tmp_path):
    """T17 [I9]: .json and .yaml round trips; the raw objective is the documented dump; schema stays 2."""
    p = toy([AlphaTerm(), RiskStdTerm(aversion=0.5), RiskStdTerm(aversion=0.2, active=True, factors=["industry", "world"]),
             RiskStdTerm(aversion=0.1, weights={"factor": 1.0, "specific": 0.25})], [LO])
    expected = [
        {"type": "alpha", "scale": 1.0, "active": False},
        {"type": "risk_std", "measure": "total", "active": False, "aversion": 0.5},
        {"type": "risk_std", "measure": "factor", "active": True, "aversion": 0.2, "factors": ["industry", "world"]},
        {"type": "risk_std", "measure": "total", "active": False, "aversion": 0.1,
         "weights": {"factor": 1.0, "specific": 0.25}},
    ]
    for ext, parse in ((".json", json.loads), (".yaml", yaml.safe_load)):
        path = tmp_path / f"p{ext}"
        save_workspace(p, path)
        assert load_workspace(path) == p
        raw = parse(path.read_text(encoding="utf-8"))
        assert raw["schema_version"] == 2 and raw["problem"]["objective"] == expected


def test_t18_registry_exports_and_unchanged_risk_term():
    """T18: registered under RISK, exported, cvxpy stays lazy, RiskTerm and its dump unchanged."""
    assert objective_types()["risk_std"] is RiskStdTerm
    assert objective_types("RISK") == {"risk": RiskTerm, "risk_std": RiskStdTerm}
    assert RiskStdTerm.category.name == "RISK" and RiskStdTerm.category is RiskTerm.category
    assert opoise.RiskStdTerm is opoise.objectives.RiskStdTerm
    assert "RiskStdTerm" in opoise.__all__ and "RiskStdTerm" in opoise.objectives.__all__
    assert not RiskStdTerm.requires_alpha and not RiskStdTerm.requires_transaction_costs
    assert RiskTerm(aversion=1.0).model_dump(mode="json") == {"type": "risk", "measure": "total", "active": False,
                                                             "aversion": 1.0}
    assert set(RiskTerm.model_fields) == {"type", "measure", "active", "aversion"}
    code = "import sys, opoise; opoise.RiskStdTerm(aversion=1.0); print('cvxpy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"
    with pytest.raises(ValidationError) as info:
        Problem.model_validate({**toy([RiskTerm(aversion=1.0)]).model_dump(exclude={"objective"}),
                                "objective": [{"type": "nope"}]})
    assert "risk_std" in str(info.value)


def test_t19_same_cone_as_alpha_uncertainty_with_risk_shape():
    """T19 [E1]: total-risk terms compile to the same conic data as AlphaUncertaintyTerm(omega="risk")."""
    def data(objective):
        d = compile_problem(toy(objective)).cvx.get_problem_data("CLARABEL")[0]
        return d["A"].toarray(), d["b"], d["c"], str(d["dims"])
    for active, anchor in ((False, "none"), (True, "benchmark")):
        mine = data([AlphaTerm(), RiskStdTerm(aversion=0.5, active=active)])
        theirs = data([AlphaTerm(), AlphaUncertaintyTerm(kappa=0.5, omega="risk", anchor=anchor)])
        assert all(np.array_equal(x, y) for x, y in zip(mine[:3], theirs[:3])) and mine[3] == theirs[3]
    with pytest.raises(ValidationError, match=re.escape("objective term 0 (alpha_uncertainty) requires problem.alpha")):
        toy([AlphaUncertaintyTerm(kappa=0.5, omega="risk")], alpha=False)
    assert solve(toy([RiskStdTerm(aversion=0.5)], alpha=False)).status == "optimal"
