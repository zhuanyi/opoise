"""Acceptance tests for piecewise-linear cost curves and the convex envelope."""
import re
import time

import numpy as np
import pytest
from helpers import IDS, SIGMA, TIGHT, as_dict, problem, row
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    Asset,
    AssetBounds,
    AssetCost,
    Budget,
    FactorRiskModel,
    Problem,
    RiskTerm,
    SolverSettings,
    TransactionCostCap,
    TransactionCostModel,
    TransactionCostTerm,
    Universe,
    curve_cost,
    is_convex,
    lower_convex_envelope,
    solve,
)

N = len(IDS)
ALPHA = np.array([0.01 * (k % 5 - 2) for k in range(N)])
SIG = AlphaSignal(values=as_dict(ALPHA))
W0 = np.full(N, 1.0 / N)
HOLD = as_dict(W0)
LAM = 2.0
BUY = 0.002 + 0.001 * (np.arange(N) % 3)
SELL = 0.003 + 0.001 * (np.arange(N) % 2)
K = 0.01 + 0.01 * (np.arange(N) % 4)
CURVE = [(0.0, 0.0005), (0.02, 0.002), (0.05, 0.006)]
LIN = TransactionCostModel(per_asset={i: AssetCost(buy=float(b), sell=float(s)) for i, b, s in zip(IDS, BUY, SELL)})
IMP = TransactionCostModel(per_asset={i: AssetCost(buy=float(b), sell=float(s), impact=float(k))
                                       for i, b, s, k in zip(IDS, BUY, SELL, K)})
FULL = TransactionCostModel(per_asset={
    i: AssetCost(buy=float(b), sell=float(s), impact=float(k),
                 curve=CURVE if idx % 2 == 1 else None)
    for idx, (i, b, s, k) in enumerate(zip(IDS, BUY, SELL, K))
})
BASE = [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0)]


def weights(result):
    return np.array([result.weights[i] for i in IDS])


def one_asset(alpha, w0, costs, var=0.04, objective=None, **kw):
    """One asset with variance `var` (zero factor exposure) and the given AssetCost."""
    rm = FactorRiskModel(asset_ids=["A"], factor_ids=["F"], exposures=[[0.0]], factor_covariance=[[0.01]],
                         specific_variance=[var])
    return Problem(universe=Universe(assets=[Asset(id="A")]), risk_model=rm, alpha=AlphaSignal(values={"A": alpha}),
                   initial_holdings={"A": w0}, transaction_costs=TransactionCostModel(default=costs),
                   objective=objective or [AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                   settings=SolverSettings(solver_options=TIGHT), **kw)


# ---------------------------------------------------------------- P1: one asset, grid search
@pytest.mark.parametrize("alpha", [-0.02, 0.0005, 0.004, 0.012, 0.03, 0.06])
def test_p1_one_asset_grid(alpha):
    curve = [(0, 0.001), (0.02, 0.003), (0.05, 0.008), (0.1, 0.02)]
    p = one_asset(alpha, 0.05, AssetCost(curve=curve))
    r = solve(p)
    assert r.status == "optimal"
    w_grid = np.linspace(-0.4, 0.4, 1_600_001)
    t_grid = w_grid - 0.05
    obj_grid = -alpha * w_grid + LAM * 0.04 * w_grid**2 + curve_cost(curve, np.abs(t_grid))
    j = int(np.argmin(obj_grid))
    w_star = float(w_grid[j])
    w_solver = float(r.weights["A"])
    assert abs(w_solver - w_star) <= 1e-6, f"|{w_solver} - {w_star}| = {abs(w_solver - w_star)}"
    assert r.objective_value <= obj_grid[j] + 1e-10


# ---------------------------------------------------------------- P2: 8 separable assets
def test_p2_separable_eight():
    rng = np.random.default_rng(7)
    n = 8
    ids = [f"S{i}" for i in range(n)]
    curves = []
    for _ in range(n):
        npts = rng.integers(2, 5)
        sizes = np.concatenate([[0.0], np.sort(rng.uniform(0.01, 0.1, size=npts - 1))])
        marginals = rng.uniform(0.001, 0.02, size=npts)
        curves.append([(float(s), float(m)) for s, m in zip(sizes, marginals)])
    spec_var = rng.uniform(0.02, 0.09, size=n)
    rm = FactorRiskModel(asset_ids=ids, factor_ids=["F"], exposures=[[0.0]] * n,
                         factor_covariance=[[0.01]], specific_variance=spec_var.tolist())
    alphas = rng.uniform(-0.02, 0.05, size=n)
    w0 = np.full(n, 0.1)
    per_asset = {ids[i]: AssetCost(curve=curves[i]) for i in range(n)}
    model = TransactionCostModel(per_asset=per_asset)
    p = Problem(universe=Universe(assets=[Asset(id=i) for i in ids]), risk_model=rm,
                alpha=AlphaSignal(values={ids[i]: float(alphas[i]) for i in range(n)}),
                initial_holdings={ids[i]: float(w0[i]) for i in range(n)},
                transaction_costs=model,
                objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                settings=SolverSettings(solver_options=TIGHT))
    r = solve(p)
    assert r.status == "optimal"
    for i in range(n):
        curve = curves[i]
        env = lower_convex_envelope(curve)  # solver uses envelope
        grid = np.linspace(-0.4, 0.4, 800_001)
        t = grid - w0[i]
        obj = -alphas[i] * grid + LAM * spec_var[i] * grid**2 + curve_cost(env, np.abs(t))
        j = int(np.argmin(obj))
        w_star = float(grid[j])
        w_solver = float(r.weights[ids[i]])
        assert abs(w_solver - w_star) <= 2e-6, f"asset {ids[i]}: |{w_solver} - {w_star}| = {abs(w_solver - w_star)}"


# ---------------------------------------------------------------- P3: envelope vs brute force
def test_p3_envelope_vs_brute_force():
    def brute_envelope(curve, query, far=1e7):
        """Convex envelope at query points: min over chords of breakpoints plus a far point."""
        u, c, m = _curve_cumulative_local(curve)
        U = np.concatenate([u, [far]])
        C = np.concatenate([c, [c[-1] + m[-1] * (far - u[-1])]])
        out = np.empty_like(query)
        for q_i, q in enumerate(query):
            best = np.inf
            for i in range(len(U)):
                for j in range(i, len(U)):
                    if U[i] <= q <= U[j]:
                        val = C[i] if U[j] == U[i] else C[i] + (C[j] - C[i]) * (q - U[i]) / (U[j] - U[i])
                        best = min(best, val)
            out[q_i] = best
        return out

    def _curve_cumulative_local(curve):
        u = np.array([p[0] for p in curve], dtype=float)
        m = np.array([p[1] for p in curve], dtype=float)
        c = np.concatenate([[0.0], np.cumsum(m[:-1] * np.diff(u))])
        return u, c, m

    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(300):
        m_pts = int(rng.integers(1, 7))
        sizes = np.concatenate([[0.0], np.sort(rng.uniform(0.001, 0.3, m_pts - 1))]) if m_pts > 1 else np.array([0.0])
        if len(np.unique(sizes)) < len(sizes):
            continue
        marg = rng.uniform(0.0, 0.02, m_pts)
        if _ % 3 == 0:
            marg = np.sort(marg)
        curve = [(float(a), float(b)) for a, b in zip(sizes, marg)]
        env = lower_convex_envelope(curve)
        assert is_convex(env)
        if is_convex(curve):
            assert np.allclose(np.array(env), np.array(curve), atol=0, rtol=1e-15) or \
                   np.allclose(curve_cost(env, np.linspace(0, 1, 101)),
                               curve_cost(curve, np.linspace(0, 1, 101)), atol=1e-15)
        q = np.linspace(0.0, 2 * max(sizes.max(), 0.01), 61)
        ref = brute_envelope(curve, q)
        diff = float(np.max(np.abs(curve_cost(env, q) - ref)))
        worst = max(worst, diff)
        assert np.all(curve_cost(env, q) <= curve_cost(curve, q) + 1e-15)
    assert worst <= 1e-9, f"max diff {worst}"


# ---------------------------------------------------------------- P4: envelope special cases
def test_p4_convex_unchanged():
    # convex curve -> identical
    convex = [(0.0, 0.001), (0.02, 0.003), (0.05, 0.008)]
    assert lower_convex_envelope(convex) == convex

def test_p4_falling_marginal():
    # falling marginal -> envelope is the asymptotic slope
    env = lower_convex_envelope([(0, 0.002), (0.01, 0.001)])
    assert len(env) == 1
    assert abs(env[0][0] - 0.0) < 1e-15
    assert abs(env[0][1] - 0.001) < 1e-15

def test_p4_nonconvex_3point():
    # non-convex 3-point
    env = lower_convex_envelope([(0, 0.004), (0.02, 0.001), (0.06, 0.006)])
    assert len(env) == 2
    assert abs(env[0][0] - 0.0) < 1e-15
    assert abs(env[0][1] - 0.002) < 1e-15
    assert abs(env[1][0] - 0.06) < 1e-15
    assert abs(env[1][1] - 0.006) < 1e-15


# ---------------------------------------------------------------- P5: non-convex curve solve
# Measured |w - 0.06| = 1.31e-6, gap 1.31e-9 at helpers.TIGHT.
# Spec §4.5 allows ±1e-5 for kinked forms; we keep 2e-6 / 2e-9.
def test_p5_nonconvex_solve():
    curve = [(0, 0.004), (0.02, 0.001), (0.06, 0.006)]
    p = one_asset(0.012, 0.0, AssetCost(curve=curve))
    r = solve(p)
    assert r.status == "optimal"
    w = float(r.weights["A"])
    assert abs(w - 0.06) <= 2e-6, f"w = {w}"
    costs = r.diagnostics.costs
    assert costs is not None
    assert costs.convexified == ["A"]
    assert costs.envelope_gap is not None
    assert costs.envelope_gap >= 0
    assert costs.envelope_gap <= 2e-9
    # convex curve -> no convexified
    p2 = one_asset(0.012, 0.0, AssetCost(curve=[(0, 0.001), (0.02, 0.003), (0.05, 0.008)]))
    r2 = solve(p2)
    assert "convexified" not in r2.diagnostics.costs.model_dump()


# ---------------------------------------------------------------- P6: linear + impact + curve
@pytest.mark.parametrize("alpha", [-0.03, 0.002, 0.02, 0.05])
def test_p6_linear_impact_curve(alpha):
    curve = [(0, 0.0005), (0.03, 0.004)]
    costs = AssetCost(buy=0.001, sell=0.002, impact=0.02, curve=curve)
    p = one_asset(alpha, 0.05, costs)
    r = solve(p)
    assert r.status == "optimal"
    grid = np.linspace(-0.4, 0.4, 1_600_001)
    t = grid - 0.05
    obj = (-alpha * grid + LAM * 0.04 * grid**2
           + 0.001 * np.maximum(t, 0) + 0.002 * np.maximum(-t, 0)
           + 0.02 * np.abs(t)**1.5
           + curve_cost(curve, np.abs(t)))
    j = int(np.argmin(obj))
    w_star = float(grid[j])
    w_solver = float(r.weights["A"])
    assert abs(w_solver - w_star) <= 2e-6, f"|{w_solver} - {w_star}| = {abs(w_solver - w_star)}"


# ---------------------------------------------------------------- P7: curve validation
def test_p7_c1_empty():
    # C1: empty list
    with pytest.raises(ValidationError, match=re.escape("curve: needs at least one point")):
        AssetCost(curve=[])

def test_p7_c2_first_not_zero():
    # C2: first size not 0
    with pytest.raises(ValidationError, match=re.escape("curve: the first size must be 0")):
        AssetCost(curve=[(0.01, 0.001)])

def test_p7_c3_not_increasing():
    # C3: sizes not strictly increasing
    with pytest.raises(ValidationError, match=re.escape("curve: sizes must increase strictly (0.01 then 0.01)")):
        AssetCost(curve=[(0.0, 0.001), (0.01, 0.002), (0.01, 0.003)])

def test_p7_c4_negative_marginal():
    # C4: negative marginal
    with pytest.raises(ValidationError, match=re.escape("curve: marginal cost at size 0.02 is negative")):
        AssetCost(curve=[(0.0, 0.001), (0.02, -0.001)])

def test_p7_3tuple():
    # 3-tuple point
    with pytest.raises(ValidationError, match=re.escape("Tuple should have at most 2 items after validation, not 3")):
        AssetCost(curve=[(0.0, 0.001, 0.002)])


# ---------------------------------------------------------------- P8: OSQP
def test_p8_osqp_term():
    from opoise import compile_problem
    # curve term
    model_curve = TransactionCostModel(default=AssetCost(curve=CURVE))
    p1 = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], constraints=BASE, alpha=SIG, initial_holdings=HOLD,
                 transaction_costs=model_curve)
    cp1 = compile_problem(p1)
    assert cp1.cvx.is_qp()
    p1_osqp = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], constraints=BASE, alpha=SIG, initial_holdings=HOLD,
                        transaction_costs=model_curve,
                        settings=SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000}))
    r1_osqp = solve(p1_osqp)
    r1_clar = solve(p1)
    w_osqp = np.array([r1_osqp.weights[i] for i in IDS])
    w_clar = np.array([r1_clar.weights[i] for i in IDS])
    assert np.max(np.abs(w_osqp - w_clar)) <= 1e-5

def test_p8_osqp_cap():
    from opoise import compile_problem
    # curve cap
    model_curve = TransactionCostModel(default=AssetCost(curve=CURVE))
    p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD,
                 transaction_costs=model_curve,
                 constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)])
    cp2 = compile_problem(p2)
    assert cp2.cvx.is_qp()
    p2_osqp = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD,
                        transaction_costs=model_curve,
                        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
                        settings=SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000}))
    r2_osqp = solve(p2_osqp)
    r2_clar = solve(p2)
    w2_osqp = np.array([r2_osqp.weights[i] for i in IDS])
    w2_clar = np.array([r2_clar.weights[i] for i in IDS])
    assert np.max(np.abs(w2_osqp - w2_clar)) <= 1e-5


# ---------------------------------------------------------------- P9: engine vs direct cvxpy with FULL
def test_p9_full_vs_cvxpy():
    import cvxpy as cp
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], constraints=BASE, alpha=SIG,
                initial_holdings=HOLD, transaction_costs=FULL)
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    # Direct cvxpy solve (as in probe E1)
    wcvx = cp.Variable(N)
    t = wcvx - W0
    cost_expr = 0.0
    for idx, asset_id in enumerate(IDS):
        ac = FULL.per_asset.get(asset_id, FULL.default)
        ti = t[idx]
        if ac.buy > 0:
            cost_expr = cost_expr + ac.buy * cp.pos(ti)
        if ac.sell > 0:
            cost_expr = cost_expr + ac.sell * cp.neg(ti)
        if ac.impact > 0:
            cost_expr = cost_expr + ac.impact * cp.power(cp.abs(ti), 1.5, approx=False)
        if ac.curve is not None:
            from opoise.costs import _curve_cumulative as _cc
            from opoise.costs import lower_convex_envelope as _env
            curve = _env(ac.curve) if not is_convex(ac.curve) else ac.curve
            uu, _c_cum, mm = _cc(curve)
            m0_val = mm[0]
            cost_expr = cost_expr + m0_val * cp.abs(ti)
            breaks = uu[1:]
            deltas = np.diff(mm)
            for bi, di in zip(breaks, deltas):
                if di > 0:
                    cost_expr = cost_expr + float(di) * cp.pos(cp.abs(ti) - float(bi))
    ref_prob = cp.Problem(cp.Minimize(-ALPHA @ wcvx + LAM * cp.quad_form(wcvx, SIGMA) + cost_expr),
                          [cp.sum(wcvx) == 1, wcvx >= 0])
    ref_prob.solve(solver="CLARABEL", **TIGHT)
    # cross-platform solver numerics (aarch64 vs x86_64 Clarabel) differ ~1e-7
    assert abs(r.objective_value - 0.044128342545) <= 1e-6, f"obj = {r.objective_value}"
    costs = r.diagnostics.costs
    assert costs is not None
    # cross-platform solver numerics (aarch64 vs x86_64 Clarabel) differ ~1e-7
    assert abs(costs.total - 0.004473283120) <= 1e-6, f"costs.total = {costs.total}"
    assert abs(costs.total - (costs.linear + costs.impact + costs.curve)) <= 1e-15
    assert np.max(np.abs(w - wcvx.value)) <= 1e-5, f"max|w - wcvx| = {np.max(np.abs(w - wcvx.value))}"


# ---------------------------------------------------------------- P10: FULL cap
def test_p10_full_cap():
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=FULL, constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)])
    r = solve(p)
    assert r.status == "optimal"
    rc = row(r, "tc")
    assert rc.binding
    assert abs(rc.dual - (-2.67406220)) <= 1e-4
    # FD
    for delta in [1e-5]:
        r_up = solve(problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD,
                             transaction_costs=FULL,
                             constraints=BASE + [TransactionCostCap(name="tc", limit=0.002 + delta)]))
        r_dn = solve(problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD,
                             transaction_costs=FULL,
                             constraints=BASE + [TransactionCostCap(name="tc", limit=0.002 - delta)]))
        fd = (r_up.objective_value - r_dn.objective_value) / (2 * delta)
        assert abs(fd - rc.dual) / abs(rc.dual) <= 1e-4
    # soft
    from opoise import SoftSpec
    dual = rc.dual
    penalty = 0.5 * abs(dual)
    p_soft = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD,
                     transaction_costs=FULL,
                     constraints=BASE + [TransactionCostCap(name="tc", limit=0.002,
                                                            soft=SoftSpec(penalty=penalty))])
    r_soft = solve(p_soft)
    assert r_soft.status == "optimal"
    tc_soft = row(r_soft, "tc")
    assert tc_soft.violation > 0
    assert abs(tc_soft.violation - 1.759250e-3) <= 1e-6
    assert abs(r_soft.diagnostics.penalty - 2.352172e-3) <= 1e-6


# ---------------------------------------------------------------- P11: post-trade with FULL
@pytest.mark.parametrize("mode,expected_obj", [("drop", 0.0449583312), ("nearest", 0.0441764917),
                                                ("resolve", 0.0441757332)])
def test_p11_post_trade(mode, expected_obj):
    from opoise import PostTrade
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=FULL, constraints=BASE,
                settings=SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.01, mode=mode)))
    r = solve(p)
    assert r.status == "optimal"
    assert r.post_trade is not None
    assert r.post_trade.status == "optimal"
    fixed = r.post_trade.fixed
    assert len(fixed) == 6
    # objective_after matches numpy utility
    wp = np.array([r.post_trade.weights[i] for i in IDS])
    # compute numpy cost at wp
    from opoise import cost_report
    cr = cost_report(p, r.post_trade.weights)
    obj_np = float(-ALPHA @ wp + LAM * wp @ SIGMA @ wp + cr.total)
    # cross-platform solver numerics (aarch64 vs x86_64 Clarabel) differ ~1e-7
    assert abs(r.post_trade.objective_after - expected_obj) <= 1e-6
    assert abs(r.post_trade.objective_after - obj_np) <= 1e-6


# ---------------------------------------------------------------- P12: TradeBounds pinning with FULL (probe E10 setup)
def test_p12_trade_bounds_pinning():
    from opoise import TradeBounds
    per_asset_pin = {"A001": {"lower": 0.03, "upper": 0.03}, "A002": {"lower": -0.02, "upper": -0.02}}
    p = problem([RiskTerm(aversion=LAM), TransactionCostTerm()],
                [TradeBounds(name="fix", lower=0.0, upper=0.0, per_asset=per_asset_pin)],
                initial_holdings=HOLD, transaction_costs=FULL)
    r = solve(p)
    assert r.status == "optimal"
    costs = r.diagnostics.costs
    assert costs is not None
    # Closed form: A001 is odd (curve asset), A002 is even (no curve)
    k1, k2 = K[1], K[2]
    closed = (BUY[1] * 0.03 + k1 * 0.03**1.5 + (0.0005 * 0.02 + 0.002 * 0.01)) + (SELL[2] * 0.02 + k2 * 0.02**1.5)
    assert abs(costs.total - closed) <= 1e-10, f"costs.total = {costs.total}, closed = {closed}"


# ---------------------------------------------------------------- P13: workspace with curves
def test_p13_workspace(tmp_path):
    from opoise import load_workspace, save_workspace
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=FULL, constraints=BASE)
    # JSON
    path_json = tmp_path / "ws.json"
    save_workspace(p, path_json)
    p2 = load_workspace(path_json)
    assert p.model_dump() == p2.model_dump()
    # YAML
    path_yaml = tmp_path / "ws.yaml"
    save_workspace(p, path_yaml)
    p3 = load_workspace(path_yaml)
    assert p.model_dump() == p3.model_dump()
    # Check raw curve representation
    raw = p.model_dump(mode="json")
    # Find a curve asset
    curve_asset = IDS[1]  # odd index has curve
    found_curve = raw["transaction_costs"]["per_asset"][curve_asset]["curve"]
    assert found_curve == [[0.0, 0.0005], [0.02, 0.002], [0.05, 0.006]]


# ---------------------------------------------------------------- P14: scale (probe E13 setup)
def test_p14_scale():
    from opoise import RiskCap, synthetic_data
    big = synthetic_data(n_assets=2000, n_factors=40, n_sectors=10, seed=1)
    ids = [a.id for a in big.universe.assets]
    n = len(ids)
    alpha_vals = {i: 0.01 * (k % 7 - 3) for k, i in enumerate(ids)}
    hold = {i: 1.0 / n for i in ids}
    curve = [(0, 0), (0.002, 0.002), (0.005, 0.006)]
    costs = TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003, impact=0.02, curve=curve))
    # as term
    p_term = Problem(universe=big.universe, risk_model=big.risk_model,
                     alpha=AlphaSignal(values=alpha_vals),
                     objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                     constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                                  RiskCap(name="te", active=True, limit=0.03)],
                     benchmark=big.benchmark, initial_holdings=hold, transaction_costs=costs,
                     settings=SolverSettings(solver_options=TIGHT))
    t0 = time.perf_counter()
    r_term = solve(p_term)
    dt_term = time.perf_counter() - t0
    assert r_term.status == "optimal"
    assert dt_term < 30, f"term took {dt_term:.1f}s"
    # as cap
    p_cap = Problem(universe=big.universe, risk_model=big.risk_model,
                    alpha=AlphaSignal(values=alpha_vals),
                    objective=[AlphaTerm(), RiskTerm(aversion=LAM)],
                    constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                                 RiskCap(name="te", active=True, limit=0.03),
                                 TransactionCostCap(name="tc", limit=0.001)],
                    benchmark=big.benchmark, initial_holdings=hold, transaction_costs=costs,
                    settings=SolverSettings(solver_options=TIGHT))
    t0 = time.perf_counter()
    r_cap = solve(p_cap)
    dt_cap = time.perf_counter() - t0
    assert r_cap.status == "optimal"
    assert dt_cap < 30, f"cap took {dt_cap:.1f}s"
