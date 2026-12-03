"""Portfolio risk without a problem (portfolio_risk, portfolio_risk_report, FactorRisk): one formula for the
optimizer and the reports, checked against cvxpy values, solved optima, a dense covariance and risk_report."""
import re
import subprocess
import sys

import cvxpy as cp
import numpy as np
import pytest

import opoise
from opoise import (
    AlphaSignal,
    AlphaTerm,
    AlphaUncertaintyTerm,
    Asset,
    AssetBounds,
    Budget,
    FactorRiskModel,
    GroupRiskCap,
    Problem,
    RiskCap,
    RiskStdTerm,
    RiskTerm,
    SolverSettings,
    Universe,
    portfolio_risk,
    portfolio_risk_report,
    risk_report,
    solve,
)
from opoise.compiler import CompileContext
from opoise.risk import FactorRisk

TIGHT = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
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
BENCH_MAP = {i: 1 / 6 for i in IDS}
LO = AssetBounds(name="long_only", lower=0.0, upper=1.0)
# The field combinations RiskCap and RiskStdTerm accept (measure, factors, weights), as keyword arguments.
SELECTIONS = [
    {},
    {"measure": "factor"},
    {"measure": "specific"},
    {"factors": ["industry"]},
    {"factors": ["I2", "I1"]},
    {"measure": "total", "factors": ["style"]},
    {"weights": {"factor": 2.0, "specific": 0.5}},
    {"measure": "total", "factors": ["style"], "weights": {"factor": 1.0, "specific": 0.5}},
    {"weights": {"factor": 1.0, "specific": 0.0}},
    {"factors": ["world", "industry"]},
]
SEL_IDS = ["total", "factor", "specific", "industry", "raw_ids", "style_total", "weighted", "weighted_style",
           "weighted_no_specific", "world_industry"]


def model(extra=0):
    """The toy model, optionally with extra asset rows G, H, ... outside the toy universe."""
    ids = IDS + ["G", "H", "J"][:extra]
    b = np.vstack([BX, np.array([[1.0, 0.5, 0.5, 0.1], [0.7, 0.0, 1.0, -0.4], [1.3, 1.0, 0.0, 0.8]])[:extra]])
    d = np.concatenate([DX, np.array([0.03, 0.04, 0.05])[:extra]])
    return FactorRiskModel(asset_ids=ids, factor_ids=FIDS, exposures=b.tolist(), factor_covariance=FX.tolist(),
                           specific_variance=d.tolist(), factor_groups=GROUPS)


UNIVERSE = Universe(assets=[Asset(id=i, attributes={"sector": "S1" if i in "ABC" else "S2"}) for i in IDS])


def toy(objective, constraints=(), alpha=True, risk_model=None):
    return Problem(universe=UNIVERSE, risk_model=risk_model or model(), benchmark=dict(BENCH_MAP),
                   alpha=AlphaSignal(values=dict(zip(IDS, ALPHA.tolist()))) if alpha else None,
                   objective=objective, constraints=[Budget(name="budget"), *constraints],
                   settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT))


def resolved_measure(sel):
    return sel.get("measure", "factor" if "factors" in sel and "weights" not in sel else "total")


def dense(sel):
    """Independent oracle: a * B_S F_SS B_S' + b * D as a dense matrix."""
    measure = resolved_measure(sel)
    if "weights" in sel:
        a, b = sel["weights"]["factor"], sel["weights"]["specific"]
    else:
        a, b = {"total": (1.0, 1.0), "factor": (1.0, 0.0), "specific": (0.0, 1.0)}[measure]
    entries = sel.get("factors")
    pos = list(range(4)) if entries is None else sorted({FIDS.index(f) for e in entries for f in (GROUPS.get(e) or [e])})
    return a * BX[:, pos] @ FX[np.ix_(pos, pos)] @ BX[:, pos].T + b * np.diag(DX)


def weights_of(result):
    return np.array([result.weights[i] for i in IDS])


RNG_W = np.random.default_rng(11).normal(0.0, 0.3, (4, 6))


@pytest.mark.parametrize("active", [False, True], ids=["absolute", "active"])
@pytest.mark.parametrize("sel", SELECTIONS, ids=SEL_IDS)
def test_t1_numpy_and_cvxpy_parts_are_one_formula(sel, active):
    ctx = CompileContext(toy([RiskTerm(aversion=1.0)]))
    assert isinstance(ctx.risk, FactorRisk)
    for w in RNG_W:
        ctx.w.value = w
        x = w - BENCH if active else w
        numeric = ctx.risk.parts(x, resolved_measure(sel), sel.get("factors"), sel.get("weights"))
        assert isinstance(numeric, np.ndarray)
        expression = ctx.selected_risk_parts(ctx.x(active), resolved_measure(sel), sel.get("factors"), sel.get("weights"))
        assert isinstance(expression, cp.Expression)
        np.testing.assert_array_equal(numeric, expression.value)


@pytest.mark.parametrize("active", [False, True], ids=["absolute", "active"])
@pytest.mark.parametrize("sel", SELECTIONS, ids=SEL_IDS)
def test_t2_portfolio_risk_equals_cap_row_and_std_term(sel, active):
    ctx = CompileContext(toy([RiskTerm(aversion=1.0)]))
    cap = RiskCap(name="c", limit=1.0, active=active, **sel).build(ctx).expr
    term = RiskStdTerm(aversion=0.37, active=active, **sel).build(ctx)
    for w in RNG_W:
        ctx.w.value = w
        value = portfolio_risk(model(), dict(zip(IDS, w)), benchmark=BENCH_MAP if active else None,
                               universe=UNIVERSE, **sel)
        assert cap.value[0] == pytest.approx(value, rel=1e-14)
        assert term.value == pytest.approx(0.37 * value, rel=1e-14)
        x = w - BENCH if active else w
        assert value == pytest.approx(float(np.sqrt(x @ dense(sel) @ x)), rel=1e-12)


@pytest.mark.parametrize("measure", ["total", "factor", "specific"])
@pytest.mark.parametrize("active", [False, True], ids=["absolute", "active"])
def test_t3_risk_term_group_cap_and_robust_risk_shape(measure, active):
    ctx = CompileContext(toy([RiskTerm(aversion=1.0)]))
    term = RiskTerm(aversion=1.3, measure=measure, active=active).build(ctx)
    group = GroupRiskCap(name="g", attribute="sector", caps={"S1": 1.0, "S2": 1.0}, measure=measure,
                         active=active).build(ctx).expr
    robust = AlphaUncertaintyTerm(kappa=0.2, omega="risk", anchor="benchmark" if active else "none").build(ctx)
    bench = BENCH_MAP if active else None
    for w in RNG_W:
        ctx.w.value = w
        portfolio = dict(zip(IDS, w))
        value = portfolio_risk(model(), portfolio, benchmark=bench, measure=measure)
        assert term.value == pytest.approx(1.3 * value**2, rel=1e-14)
        for k, names in enumerate(("ABC", "DEF")):
            sub = {i: portfolio[i] for i in names}
            sub_bench = {i: BENCH_MAP[i] for i in names} if active else None
            assert group.value[k] == pytest.approx(portfolio_risk(model(), sub, benchmark=sub_bench, measure=measure),
                                                   rel=1e-14)
        assert robust.value == pytest.approx(0.2 * portfolio_risk(model(), portfolio, benchmark=bench), rel=1e-14)


CAP_CASES = [
    ("te", RiskCap(name="c", active=True, limit=0.05), {}, True),
    ("industry_te", RiskCap(name="c", active=True, factors=["industry"], limit=0.005), {"factors": ["industry"]}, True),
    ("weighted", RiskCap(name="c", weights={"factor": 2.0, "specific": 0.5}, limit=0.258),
     {"weights": {"factor": 2.0, "specific": 0.5}}, False),
    ("style_total_te", RiskCap(name="c", active=True, measure="total", factors=["style"], limit=0.03),
     {"measure": "total", "factors": ["style"]}, True),
]


@pytest.mark.parametrize(("cap", "sel", "active"), [c[1:] for c in CAP_CASES], ids=[c[0] for c in CAP_CASES])
def test_t4_binding_cap_at_the_optimum(cap, sel, active):
    result = solve(toy([AlphaTerm(), RiskTerm(aversion=0.5)], [LO, cap]))
    assert result.status == "optimal"
    row = next(r for r in result.diagnostics.constraints if r.row == "c")
    value = portfolio_risk(model(), result.weights, benchmark=BENCH_MAP if active else None, universe=UNIVERSE, **sel)
    assert row.binding
    assert row.value == pytest.approx(value, rel=1e-13)
    assert value == pytest.approx(cap.limit, abs=1e-7)
    assert result.diagnostics.portfolio.total_risk == pytest.approx(
        portfolio_risk(model(), result.weights), rel=1e-13)
    assert result.diagnostics.active.total_risk == pytest.approx(
        portfolio_risk(model(), result.weights, benchmark=BENCH_MAP), rel=1e-13)


OBJECTIVE_CASES = [
    ("min_std", [RiskStdTerm(aversion=0.7)], False, lambda w, r: 0.7 * r(w)),
    ("alpha_minus_style_te", [AlphaTerm(), RiskStdTerm(aversion=0.1, active=True, measure="total", factors=["style"])],
     True, lambda w, r: -ALPHA @ w + 0.1 * r(w, benchmark=BENCH_MAP, measure="total", factors=["style"])),
    ("min_factor_variance", [RiskTerm(aversion=2.0, measure="factor")], False,
     lambda w, r: 2.0 * r(w, measure="factor") ** 2),
    ("mean_variance_and_te_variance", [AlphaTerm(), RiskTerm(aversion=0.5), RiskTerm(aversion=2.0, active=True)], True,
     lambda w, r: -ALPHA @ w + 0.5 * r(w) ** 2 + 2.0 * r(w, benchmark=BENCH_MAP) ** 2),
]


@pytest.mark.parametrize(("objective", "alpha", "expected"), [c[1:] for c in OBJECTIVE_CASES],
                         ids=[c[0] for c in OBJECTIVE_CASES])
def test_t5_objective_value_is_the_numpy_evaluation(objective, alpha, expected):
    result = solve(toy(objective, [LO], alpha=alpha))
    assert result.status == "optimal"
    w = weights_of(result)

    def risk(vector, **kwargs):
        return portfolio_risk(model(), dict(zip(IDS, vector.tolist())), **kwargs)

    assert result.objective_value == pytest.approx(float(expected(w, risk)), rel=1e-12, abs=1e-15)


def drifted():
    """A solved portfolio left to drift for one period, never rebalanced."""
    result = solve(toy([AlphaTerm(), RiskTerm(aversion=0.5)], [LO, RiskCap(name="te", active=True, limit=0.05)]))
    growth = 1.0 + np.array([0.12, -0.08, 0.03, 0.2, -0.15, 0.05])
    w = weights_of(result) * growth
    return w / w.sum()


@pytest.mark.parametrize("active", [False, True], ids=["absolute", "active"])
def test_t6_drifted_portfolio_without_a_problem(active):
    w = drifted()
    portfolio = dict(zip(IDS, w.tolist()))
    bench = BENCH_MAP if active else None
    x = w - BENCH if active else w
    report = portfolio_risk_report(model(), portfolio, benchmark=bench, universe=UNIVERSE)
    legacy = risk_report(toy([RiskTerm(aversion=1.0)]), portfolio, active=active)
    assert report.model_dump() == legacy.model_dump()
    value = portfolio_risk(model(), portfolio, benchmark=bench)
    assert report.total_risk == pytest.approx(float(np.sqrt(x @ SIG @ x)), rel=1e-12)
    assert value == pytest.approx(float(np.sqrt(x @ SIG @ x)), rel=1e-12)
    assert value == pytest.approx(report.total_risk, rel=1e-14)
    bare = portfolio_risk_report(model(), portfolio, benchmark=bench)
    assert bare.by_group == {}
    assert list(bare.by_asset) == IDS
    assert bare.model_dump(exclude={"by_group"}) == report.model_dump(exclude={"by_group"})
    assert sum(bare.by_asset.values()) == pytest.approx(bare.total_risk, rel=1e-12)
    assert sum(bare.by_factor_group.values()) + bare.specific_contribution == pytest.approx(bare.total_risk, rel=1e-12)


def test_t7_model_larger_than_the_portfolio():
    big = model(extra=3)
    sub = {"E": 0.3, "B": 0.7}
    report = portfolio_risk_report(big, sub)
    assert list(report.by_asset) == ["B", "E"]
    xs = np.array([0.0, 0.7, 0.0, 0.0, 0.3, 0.0])
    assert portfolio_risk(big, sub) == pytest.approx(float(np.sqrt(xs @ SIG @ xs)), rel=1e-12)
    assert report.total_risk == pytest.approx(float(np.sqrt(xs @ SIG @ xs)), rel=1e-12)
    assert list(portfolio_risk_report(big, sub, benchmark={"H": 0.5, "A": 0.5}).by_asset) == ["A", "B", "E", "H"]
    w = drifted()
    portfolio = dict(zip(IDS, w.tolist()))
    in_universe = portfolio_risk(big, portfolio, benchmark=BENCH_MAP, universe=UNIVERSE)
    assert portfolio_risk(big, portfolio, benchmark=BENCH_MAP) == pytest.approx(in_universe, rel=1e-14)
    assert portfolio_risk(model(), portfolio, benchmark=BENCH_MAP) == pytest.approx(in_universe, rel=1e-14)
    ctx = CompileContext(toy([RiskTerm(aversion=1.0)], risk_model=big))
    ctx.w.value = w
    cap = RiskCap(name="c", limit=1.0, active=True, factors=["industry"]).build(ctx).expr.value[0]
    assert cap == pytest.approx(portfolio_risk(big, portfolio, benchmark=BENCH_MAP, universe=UNIVERSE,
                                               factors=["industry"]), rel=1e-14)


@pytest.mark.parametrize("sel", SELECTIONS, ids=SEL_IDS)
def test_t8_same_fields_as_the_models(sel):
    w = dict(zip(IDS, RNG_W[0].tolist()))
    for spec in (RiskCap(name="c", limit=1.0, **sel), RiskStdTerm(aversion=1.0, **sel)):
        assert spec.measure == resolved_measure(sel)
        assert portfolio_risk(model(), w, measure=spec.measure, factors=spec.factors, weights=spec.weights) == (
            portfolio_risk(model(), w, **sel))
    fields = RiskCap(name="c", limit=1.0, **sel).model_dump(include={"measure", "factors", "weights"})
    assert portfolio_risk(model(), w, **fields) == portfolio_risk(model(), w, **sel)


ERRORS = [
    ({"portfolio": {"Z": 1.0}}, "portfolio: unknown asset 'Z'"),
    ({"benchmark": {"Z": 1.0}}, "benchmark: unknown asset 'Z'"),
    ({"portfolio": {"A": float("nan")}}, "portfolio: weight of 'A' is not finite"),
    ({"benchmark": {"A": float("inf")}}, "benchmark: weight of 'A' is not finite"),
    ({"factors": []}, "factors: expected a non-empty list of group names or factor ids"),
    ({"factors": "industry"}, "factors: expected a non-empty list of group names or factor ids"),
    ({"weights": {"factor": -1.0, "specific": 1.0}}, "weights: 'factor' must be a finite number >= 0"),
    ({"weights": {"factor": 1.0, "specific": float("nan")}}, "weights: 'specific' must be a finite number >= 0"),
    ({"measure": "beta"}, "unknown measure 'beta'"),
    ({"measure": "factor", "weights": {"factor": 1.0, "specific": 1.0}}, "weights requires measure 'total'"),
    ({"weights": {"factor": 1.0}}, "weights: expected the keys 'factor' and 'specific'"),
    ({"weights": {"risk": 1.0, "specific": 1.0}}, "weights: expected the keys 'factor' and 'specific'"),
    ({"weights": {"factor": 0.0, "specific": 0.0}}, "weights: at least one weight must be positive"),
    ({"measure": "specific", "factors": ["industry"]}, "factors requires measure 'factor' or 'total'"),
    ({"factors": ["style"], "weights": {"factor": 0.0, "specific": 1.0}}, "factors has no effect with a factor weight of 0"),
    ({"factors": ["industry", "growth"]}, "unknown factor or factor group 'growth'"),
    ({"factors": ["industry", "I1"]}, "factor 'I1' is selected twice"),
]


@pytest.mark.parametrize(("kw", "message"), ERRORS, ids=[m for _, m in ERRORS])
def test_t9_validation(kw, message):
    kw = dict(kw)
    portfolio = kw.pop("portfolio", {"A": 0.5, "D": 0.5})
    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        portfolio_risk(model(), portfolio, **kw)
    if set(kw) <= {"benchmark"}:
        with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
            portfolio_risk_report(model(), portfolio, **kw)


def test_t10_universe_and_report_errors():
    with pytest.raises(ValueError, match="^risk_model: missing assets: X$"):
        portfolio_risk(model(), {"A": 1.0}, universe=Universe(assets=[Asset(id="A"), Asset(id="X")]))
    with pytest.raises(ValueError, match="^portfolio: unknown asset 'G'$"):
        portfolio_risk(model(extra=1), {"G": 1.0}, universe=UNIVERSE)
    with pytest.raises(ValueError, match="^risk_model: missing assets: Z$"):
        FactorRisk(model(), ["A", "Z"])
    with pytest.raises(ValueError, match="^unknown measure 'beta'$"):
        FactorRisk(model()).parts(np.ones(6), "beta")
    with pytest.raises(TypeError):
        portfolio_risk(model(), {"A": 1.0}, None)  # benchmark is keyword-only
    with pytest.raises(TypeError):
        portfolio_risk(model(), portfolio={"A": 1.0})  # portfolio is positional-only


def test_t11_zero_and_empty_portfolios():
    assert portfolio_risk(model(), {}) == 0.0
    empty = portfolio_risk_report(model(), {})
    assert empty.total_risk == 0.0 and empty.by_asset == {} and empty.by_group == {}
    assert portfolio_risk(model(), BENCH_MAP, benchmark=BENCH_MAP) == 0.0
    flat = portfolio_risk_report(model(), BENCH_MAP, benchmark=BENCH_MAP, universe=UNIVERSE)
    assert flat.total_risk == 0.0 and all(v == 0.0 for v in flat.by_asset.values())
    assert flat.by_group == {"sector": {"S1": 0.0, "S2": 0.0}}


def test_t12_factor_risk_algebra():
    risk = FactorRisk(model())
    assert risk.ids == IDS and risk.n == 6
    v = np.linspace(-1.0, 1.0, 6)
    np.testing.assert_allclose(risk.sigma_times(v), SIG @ v, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(risk.variance, np.diag(SIG), rtol=1e-13)
    np.testing.assert_allclose(risk.sqrt_d, np.sqrt(DX), rtol=0, atol=0)
    assert risk.factor_root(None) is risk.LtBt
    root = risk.factor_root(["industry"])
    assert root.shape == (2, 6)
    np.testing.assert_allclose(root.T @ root, dense({"factors": ["industry"]}), atol=1e-15)
    np.testing.assert_allclose(risk.LtBt.T @ risk.LtBt, BX @ FX @ BX.T, atol=1e-15)
    assert FactorRisk(model(), ["F", "A"]).ids == ["F", "A"]
    np.testing.assert_array_equal(FactorRisk(model(), ["F", "A"]).B, BX[[5, 0]])
    report = risk.report(v)
    assert report.by_group == {} and list(report.by_asset) == IDS
    ctx = CompileContext(toy([RiskTerm(aversion=1.0)]))
    assert ctx.B is ctx.risk.B and ctx.F is ctx.risk.F and ctx.d is ctx.risk.d
    assert ctx.LtBt is ctx.risk.LtBt and ctx.sqrt_d is ctx.risk.sqrt_d and ctx.variance is ctx.risk.variance


def test_t13_exports_and_cvxpy_stays_unloaded():
    assert opoise.portfolio_risk is opoise.risk.portfolio_risk
    assert opoise.portfolio_risk_report is opoise.risk.portfolio_risk_report
    assert {"portfolio_risk", "portfolio_risk_report"} <= set(opoise.__all__)
    assert set(opoise.risk.__all__) == {"FactorRisk", "portfolio_risk", "portfolio_risk_report"}
    code = ("import sys, opoise; from opoise import synthetic_data, portfolio_risk, portfolio_risk_report; "
            "d = synthetic_data(); portfolio_risk(d.risk_model, d.benchmark, factors=['STYLE1']); "
            "portfolio_risk_report(d.risk_model, d.benchmark, universe=d.universe); "
            "print('cvxpy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
