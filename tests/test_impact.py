"""Market impact costs: k*|t|^p (p = 3/2 or 2) and square_root_impact."""
import re

import cvxpy as cp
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
    Bounds,
    Budget,
    FactorRiskModel,
    Problem,
    RiskTerm,
    SolverCapabilityError,
    SolverSettings,
    TransactionCostCap,
    TransactionCostModel,
    TransactionCostTerm,
    Universe,
    solve,
    square_root_impact,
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
IMP = TransactionCostModel(per_asset={i: AssetCost(buy=float(b), sell=float(s), impact=float(k))
                                      for i, b, s, k in zip(IDS, BUY, SELL, K)})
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


# I1: 6 parametrized cases
@pytest.mark.parametrize("alpha_val,k", [
    (-0.03, 0.01),
    (-0.004, 0.01),
    (0.0, 0.05),
    (0.01, 0.001),
    (0.03, 0.01),
    (0.08, 0.05),
])
def test_i1_analytic_32(alpha_val, k):
    """I1: 3/2 impact + linear + risk, one asset, analytic oracle [M3]."""
    buy_c = 0.004  # buy cost
    sell_c = 0.006  # sell cost
    costs = AssetCost(buy=buy_c, sell=sell_c, impact=k)
    p = one_asset(alpha_val, 0.05, costs)
    result = solve(p)
    assert result.status == "optimal"
    w = result.weights["A"]
    sigma2 = 0.04
    w0_val = 0.05
    # Buy: g = alpha - buy_c - 2*lam*sigma2*w0
    g_buy = alpha_val - buy_c - 2 * LAM * sigma2 * w0_val
    # Sell: g = alpha + sell_c - 2*lam*sigma2*w0
    g_sell = alpha_val + sell_c - 2 * LAM * sigma2 * w0_val
    if g_buy > 0:
        # Buy side
        sqrt_t = (-1.5 * k + np.sqrt(2.25 * k**2 + 8 * LAM * sigma2 * g_buy)) / (4 * LAM * sigma2)
        if sqrt_t > 0:
            w_analytic = w0_val + sqrt_t**2
        else:
            w_analytic = w0_val
    elif g_sell < 0:
        # Sell side: 2lam*sigma2*u^2 + 1.5k*u + g_sell = 0
        sqrt_u = (-1.5 * k + np.sqrt(2.25 * k**2 - 8 * LAM * sigma2 * g_sell)) / (4 * LAM * sigma2)
        if sqrt_u > 0:
            w_analytic = w0_val - sqrt_u**2
        else:
            w_analytic = w0_val
    else:
        # No trade
        w_analytic = w0_val
    assert abs(w - w_analytic) < 1e-5, f"alpha={alpha_val}, k={k}: w={w}, analytic={w_analytic}"
    # Objective gap
    t = w - w0_val
    if t > 0:
        lin = buy_c * t
    elif t < 0:
        lin = sell_c * (-t)
    else:
        lin = 0.0
    f_solver = -alpha_val * w + LAM * sigma2 * w**2 + lin + k * abs(t)**1.5
    t_a = w_analytic - w0_val
    if t_a > 0:
        lin_a = buy_c * t_a
    elif t_a < 0:
        lin_a = sell_c * (-t_a)
    else:
        lin_a = 0.0
    f_analytic = -alpha_val * w_analytic + LAM * sigma2 * w_analytic**2 + lin_a + k * abs(t_a)**1.5
    assert f_solver - f_analytic <= 1e-10


def test_i2_no_risk():
    """I2: no risk, alpha + linear + 3/2 impact [M3b]."""
    costs = AssetCost(buy=0.004, sell=0.004, impact=0.05)
    p = one_asset(0.03, 0.0, costs, objective=[AlphaTerm(), TransactionCostTerm()])
    result = solve(p)
    assert result.status == "optimal"
    w = result.weights["A"]
    expected = (2 * (0.03 - 0.004) / (3 * 0.05))**2
    assert abs(w - expected) < 5e-5
    t = w
    f_solver = -0.03 * w + 0.004 * abs(t) + 0.05 * abs(t)**1.5
    t_e = expected
    f_expected = -0.03 * t_e + 0.004 * abs(t_e) + 0.05 * abs(t_e)**1.5
    assert f_solver - f_expected <= 1e-10


def test_i3_quadratic_clarabel():
    """I3: quadratic impact, Clarabel [M4]."""
    costs = AssetCost(impact=0.02)
    model = TransactionCostModel(default=costs, impact_power=2.0)
    rm = FactorRiskModel(asset_ids=["A"], factor_ids=["F"], exposures=[[0.0]], factor_covariance=[[0.01]],
                         specific_variance=[0.04])
    p = Problem(universe=Universe(assets=[Asset(id="A")]), risk_model=rm, alpha=AlphaSignal(values={"A": 0.05}),
                initial_holdings={"A": 0.05}, transaction_costs=model,
                objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                settings=SolverSettings(solver_options=TIGHT))
    result = solve(p)
    assert result.status == "optimal"
    w = result.weights["A"]
    sigma2 = 0.04
    expected = 0.05 + (0.05 - 2 * LAM * sigma2 * 0.05) / (2 * (LAM * sigma2 + 0.02))
    assert abs(w - expected) < 1e-7


def test_i3_quadratic_osqp():
    """I3: quadratic impact, OSQP [M4]."""
    costs = AssetCost(impact=0.02)
    model = TransactionCostModel(default=costs, impact_power=2.0)
    rm = FactorRiskModel(asset_ids=["A"], factor_ids=["F"], exposures=[[0.0]], factor_covariance=[[0.01]],
                         specific_variance=[0.04])
    p = Problem(universe=Universe(assets=[Asset(id="A")]), risk_model=rm, alpha=AlphaSignal(values={"A": 0.05}),
                initial_holdings={"A": 0.05}, transaction_costs=model,
                objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                settings=SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000}))
    from opoise import compile_problem
    comp = compile_problem(p)
    assert comp.cvx.is_qp()
    result = solve(p)
    assert result.status == "optimal"
    w = result.weights["A"]
    sigma2 = 0.04
    expected = 0.05 + (0.05 - 2 * LAM * sigma2 * 0.05) / (2 * (LAM * sigma2 + 0.02))
    assert abs(w - expected) < 1e-6


def test_i4_kkt_residual():
    """I4: 20 assets, KKT residual [M5]."""
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                constraints=[Budget(name="budget")])
    result = solve(p)
    assert result.status == "optimal"
    w = weights(result)
    t = w - W0
    g = ALPHA - 2 * LAM * SIGMA @ w
    nu = -row(result, "budget").dual
    residual = 0.0
    for i in range(N):
        if abs(t[i]) < 1e-9:
            assert -SELL[i] - 1e-5 <= g[i] - nu <= BUY[i] + 1e-5
        else:
            if t[i] > 0:
                rhs = BUY[i] + 1.5 * K[i] * np.sqrt(t[i])
            else:
                rhs = -(SELL[i] + 1.5 * K[i] * np.sqrt(-t[i]))
            residual = max(residual, abs(g[i] - nu - rhs))
    assert residual <= 1e-5


def test_i5_square_root_impact_value():
    """I5: square_root_impact value [M11]."""
    k = square_root_impact(0.02, 5e7, 1e9, eta=0.8)
    assert abs(k - 0.0715541753) < 1e-10
    t = 2.5e6 / 1e9
    lhs = k * t**1.5
    rhs = 0.8 * 0.02 * np.sqrt(2.5e6 / 5e7) * 2.5e6 / 1e9
    assert abs(lhs - rhs) < 1e-15


def test_i5_square_root_impact_error():
    """I5: square_root_impact ValueError [M11]."""
    with pytest.raises(ValueError, match=re.escape("square_root_impact: sigma must be positive")):
        square_root_impact(0.0, 5e7, 1e9)


def test_i6_osqp_refusal_32():
    """I6: OSQP refusal for 3/2 impact term [E8]."""
    msg = ("OSQP solves QPs only; this problem has cone rows "
           "(risk_cap, group_risk_cap, or a transaction_cost_cap with market impact) "
           "or a cone objective term (alpha_uncertainty, risk_std, or transaction_cost with impact_power 1.5); "
           "use CLARABEL, SCS or MOSEK")
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                constraints=[Budget(name="budget")],
                settings=SolverSettings(solver="OSQP"))
    with pytest.raises(SolverCapabilityError, match=re.escape(msg)):
        solve(p)


def test_i6_osqp_refusal_cap():
    """I6: OSQP refusal for quadratic impact cap [E8]."""
    msg = ("OSQP solves QPs only; this problem has cone rows "
           "(risk_cap, group_risk_cap, or a transaction_cost_cap with market impact) "
           "or a cone objective term (alpha_uncertainty, risk_std, or transaction_cost with impact_power 1.5); "
           "use CLARABEL, SCS or MOSEK")
    imp2 = TransactionCostModel(per_asset={i: AssetCost(impact=float(k)) for i, k in zip(IDS, K)},
                                impact_power=2.0)
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM)],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=imp2,
                constraints=[Budget(name="budget"), TransactionCostCap(name="tc", limit=0.002)],
                settings=SolverSettings(solver="OSQP"))
    with pytest.raises(SolverCapabilityError, match=re.escape(msg)):
        solve(p)


def test_i7_cap_impact():
    """I7: cap with IMP, limit 0.002 [N-12c]."""
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM)],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                constraints=[*BASE, TransactionCostCap(name="tc", limit=0.002)])
    result = solve(p)
    assert result.status == "optimal"
    r = row(result, "tc")
    assert r.binding
    assert abs(r.dual - (-2.76789957)) < 1e-4
    delta = 1e-5
    p_up = problem([AlphaTerm(), RiskTerm(aversion=LAM)],
                   alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                   constraints=[*BASE, TransactionCostCap(name="tc", limit=0.002 + delta)])
    p_dn = problem([AlphaTerm(), RiskTerm(aversion=LAM)],
                   alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                   constraints=[*BASE, TransactionCostCap(name="tc", limit=0.002 - delta)])
    r_up = solve(p_up)
    r_dn = solve(p_dn)
    fd = (r_up.objective_value - r_dn.objective_value) / (2 * delta)
    assert abs(fd - r.dual) / abs(r.dual) < 1e-4
    from opoise import SoftSpec
    penalty = 0.5 * abs(r.dual)
    p_soft = problem([AlphaTerm(), RiskTerm(aversion=LAM)],
                     alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                     constraints=[*BASE,
                                  TransactionCostCap(name="tc", limit=0.002,
                                                     soft=SoftSpec(penalty=penalty))])
    r_soft = solve(p_soft)
    r_tc = row(r_soft, "tc")
    assert r_tc.violation > 0
    assert abs(r_tc.violation - 1.645257e-3) < 1e-6


def test_i8_class():
    """I8: problem class - 3/2 is cone, quadratic is QP [E15]."""
    # 3/2 impact
    costs_32 = TransactionCostModel(default=AssetCost(impact=0.02))
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=costs_32,
                constraints=[Budget(name="budget")])
    from opoise import compile_problem
    comp = compile_problem(p)
    assert comp.cvx.is_dcp()
    assert not comp.cvx.is_qp()
    data = comp.cvx.get_problem_data(cp.CLARABEL)
    dims = data[0]["dims"]
    assert len(dims.p3d) == 20
    assert len(dims.soc) == 0
    # Quadratic impact
    costs_2 = TransactionCostModel(default=AssetCost(impact=0.02), impact_power=2.0)
    p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                 alpha=SIG, initial_holdings=HOLD, transaction_costs=costs_2,
                 constraints=[Budget(name="budget")])
    comp2 = compile_problem(p2)
    assert comp2.cvx.is_qp()


@pytest.mark.parametrize("bad", ["1.5", 3.0])
def test_i9_impact_power_parsing(bad):
    """I9: impact_power Literal parsing [S1]."""
    with pytest.raises(ValidationError, match=re.escape("Input should be 1.5 or 2.0")):
        TransactionCostModel(default=AssetCost(), impact_power=bad)


def test_i9_impact_power_int():
    """I9: int 2 -> 2.0 [S1]."""
    m = TransactionCostModel(default=AssetCost(), impact_power=2)
    assert m.impact_power == 2.0


def test_i10_report():
    """I10: CostReport includes impact [N-12c]."""
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                constraints=BASE)
    result = solve(p)
    assert result.status == "optimal"
    costs = result.diagnostics.costs
    assert costs is not None
    w = weights(result)
    t = w - W0
    expected_impact = float(np.sum(K * np.abs(t)**1.5))
    assert abs(costs.impact - expected_impact) < 1e-12
    assert abs(costs.total - (costs.linear + costs.impact)) < 1e-15
    assert abs(result.objective_value - 0.043925520303) < 1e-9
    # cross-platform solver numerics (aarch64 vs x86_64 Clarabel) differ ~1e-7
    assert abs(costs.total - 0.004400884459) < 1e-6


def test_i11_scale():
    """I11: large scale, n=2000, k=40 [E13]."""
    import time
    data = __import__("opoise").synthetic_data(n_assets=2000, n_factors=40, n_sectors=10, seed=1)
    ids = [a.id for a in data.universe.assets]
    alpha_vals = {a.id: 0.01 * (k % 7 - 3) for k, a in enumerate(data.universe.assets)}
    sig = AlphaSignal(values=alpha_vals)
    costs = TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003, impact=0.02))
    from opoise import RiskCap
    p = Problem(universe=data.universe, risk_model=data.risk_model,
                alpha=sig,
                initial_holdings={a.id: 1.0 / len(ids) for a in data.universe.assets},
                transaction_costs=costs,
                objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                constraints=[Budget(name="budget"),
                             AssetBounds(name="long_only", lower=0.0),
                             RiskCap(name="te", active=True, limit=0.03)],
                benchmark=data.benchmark,
                settings=SolverSettings(solver_options=TIGHT))
    t0 = time.time()
    result = solve(p)
    elapsed = time.time() - t0
    assert result.status == "optimal"
    assert elapsed < 30


def test_i12_trade_bounds_pin():
    """I12: TradeBounds pinning, closed-form cost."""
    from opoise import TradeBounds
    pins = {"A001": Bounds(lower=0.03, upper=0.03), "A002": Bounds(lower=-0.02, upper=-0.02)}
    for i, asset_id in enumerate(IDS):
        if asset_id not in ("A001", "A002"):
            pins[asset_id] = Bounds(lower=0.0, upper=0.0)
    p = problem([RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD, transaction_costs=IMP,
                constraints=[TradeBounds(name="pins", per_asset=pins)])
    result = solve(p)
    assert result.status == "optimal"
    costs = result.diagnostics.costs
    expected = BUY[1] * 0.03 + K[1] * 0.03**1.5 + SELL[2] * 0.02 + K[2] * 0.02**1.5
    assert abs(costs.total - expected) < 1e-10
