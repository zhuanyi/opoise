import re

import numpy as np
import pytest
from helpers import BENCH, DATA, IDS, SIGMA, TIGHT, as_dict, problem, row
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    Asset,
    AssetBounds,
    AssetCost,
    BetaBounds,
    Budget,
    FactorRiskModel,
    PostTrade,
    Problem,
    RiskCap,
    RiskTerm,
    SolverSettings,
    TradeBounds,
    TransactionCostCap,
    TransactionCostModel,
    TransactionCostTerm,
    Turnover,
    Universe,
    compile_problem,
    solve,
)
from opoise.soft import SoftSpec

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


def _cost(w, w0=W0):
    """Numpy linear cost of a trade."""
    t = w - w0
    return float(np.sum(BUY * np.maximum(t, 0)) + np.sum(SELL * np.maximum(-t, 0)))


def test_k1_cap_binding_dual_and_fd():
    """K1: cap binding, objective, dual and central FD agree."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r = solve(p)
    assert r.status == "optimal"
    rr = row(r, "tc")
    assert rr.binding
    assert abs(rr.value - 0.002) < 1e-8
    assert abs(r.objective_value - 0.038823482843) < 1e-9
    assert abs(rr.dual - (-2.02564564)) < 1e-4
    # Central FD: limit ± 1e-5
    eps = 1e-5
    p_plus = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002 + eps)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    p_minus = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002 - eps)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    obj_plus = solve(p_plus).objective_value
    obj_minus = solve(p_minus).objective_value
    fd = (obj_plus - obj_minus) / (2 * eps)
    assert abs(fd - rr.dual) / max(abs(rr.dual), 1e-12) < 1e-4


def test_k2_soft_cap_high_penalty():
    """K2a: soft cap with high penalty (2*|dual|) - not relaxed."""
    # First solve hard to get the dual
    p_hard = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r_hard = solve(p_hard)
    dual = row(r_hard, "tc").dual
    w_hard = weights(r_hard)

    # High penalty: relaxed == [], weights = hard ±1e-5
    p_high = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002,
                                                soft=SoftSpec(penalty=2 * abs(dual)))],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r_high = solve(p_high)
    assert r_high.diagnostics.relaxed == []
    assert np.max(np.abs(weights(r_high) - w_hard)) < 1e-5


def test_k2_soft_cap_low_penalty():
    """K2b: soft cap with low penalty (0.5*|dual|) - relaxed."""
    # First solve hard to get the dual
    p_hard = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r_hard = solve(p_hard)
    dual = row(r_hard, "tc").dual

    # Low penalty: relaxed == ["tc"], violation and penalty
    p_low = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002,
                                                soft=SoftSpec(penalty=0.5 * abs(dual)))],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r_low = solve(p_low)
    assert r_low.diagnostics.relaxed == ["tc"]
    tc_val = row(r_low, "tc").value
    violation = tc_val - 0.002
    assert abs(violation - 4.195932e-4) < 1e-7
    assert abs(r_low.diagnostics.penalty - 4.249736e-4) < 1e-7


def test_k3_priority():
    """K3: priority with beta_min ≥ 1.3 (priority 1) vs cost cap 0.0002 (priority 2)."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
        constraints=BASE + [
            BetaBounds(name="beta_min", lower=1.3, priority=1),
            TransactionCostCap(name="tc", limit=0.0002, priority=2),
        ],
        alpha=SIG,
        initial_holdings=as_dict(BENCH),
        transaction_costs=LIN,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.hierarchy.relaxed
    assert r.hierarchy.solves == 4
    assert r.diagnostics.relaxed == ["tc"]
    tc_val = row(r, "tc").value
    assert abs(tc_val - 0.00323405) < 1e-7
    assert abs(r.diagnostics.beta - 1.3) < 1e-5


def test_k4_iis():
    """K4: infeasibility with forced trade + cap 0."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
        constraints=BASE + [
            TradeBounds(name="force", per_asset={"A000": {"lower": 0.01}}),
            TransactionCostCap(name="tc", limit=0),
            RiskCap(name="te", active=True, limit=0.5),
        ],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
        settings=SolverSettings(solver_options=TIGHT, diagnose_infeasibility=True),
    )
    r = solve(p)
    assert r.status == "infeasible"
    assert r.infeasibility is not None
    assert r.infeasibility.conflict_set == ["force", "tc"]
    assert r.infeasibility.solves == 6


def test_k5_turnover_equivalence():
    """K5: cap with buy=sell=1, limit 0.3 ≡ Turnover(limit=0.3)."""
    costs_unit = TransactionCostModel(default=AssetCost(buy=1.0, sell=1.0))
    p_cap = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.3)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=costs_unit,
    )
    p_to = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [Turnover(name="to", limit=0.3)],
        alpha=SIG, initial_holdings=HOLD,
    )
    r_cap = solve(p_cap)
    r_to = solve(p_to)
    assert np.max(np.abs(weights(r_cap) - weights(r_to))) < 1e-6
    assert abs(row(r_cap, "tc").dual - (-0.02156463)) < 1e-6
    assert abs(row(r_cap, "tc").dual - row(r_to, "to").dual) < 1e-6


def test_k6_osqp():
    """K6: OSQP accepts the linear cost cap."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    compiled = compile_problem(p)
    assert compiled.cvx.is_qp()
    # Solve with Clarabel for reference
    r_clarabel = solve(p)
    # Solve with OSQP
    p_osqp = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
        settings=SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000}),
    )
    r_osqp = solve(p_osqp)
    assert np.max(np.abs(weights(r_osqp) - weights(r_clarabel))) < 1e-5


def test_k7_validation_negative_limit():
    """K7a: validation of negative limit."""
    with pytest.raises(ValidationError, match=re.escape("Input should be greater than or equal to 0")):
        TransactionCostCap(name="tc", limit=-1.0)


def test_k7_validation_missing_model():
    """K7b: cap without a model."""
    with pytest.raises(ValidationError, match=re.escape("constraint 'tc' requires problem.transaction_costs")):
        Problem(
            universe=DATA.universe, risk_model=DATA.risk_model,
            alpha=SIG,
            objective=[AlphaTerm(), RiskTerm(aversion=LAM)],
            constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
            initial_holdings=HOLD,
            settings=SolverSettings(solver_options=TIGHT),
        )


def test_k8_dispatch_and_dump():
    """K8: dispatch from dict and dump."""
    d = {"type": "transaction_cost_cap", "name": "tc", "limit": 0.002}
    cap = TransactionCostCap.model_validate(d)
    assert isinstance(cap, TransactionCostCap)
    dumped = cap.model_dump()
    assert dumped == {"name": "tc", "type": "transaction_cost_cap", "limit": 0.002}
    # Dispatch through problem() with the dict in the constraints list
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [d],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    assert isinstance(p.constraints[-1], TransactionCostCap)
    assert p.constraints[-1].model_dump() == {"name": "tc", "type": "transaction_cost_cap", "limit": 0.002}


def test_k9_cap_and_term_together():
    """K9: cap + term together, cap binding."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.0015)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r = solve(p)
    assert r.status == "optimal"
    rr = row(r, "tc")
    assert rr.binding
    cost_total = r.diagnostics.costs.total
    expected_obj = -ALPHA @ weights(r) + LAM * weights(r) @ SIGMA @ weights(r) + cost_total
    assert abs(r.objective_value - expected_obj) < 1e-9


def test_k10_cap_zero():
    """K10: cap 0 means do not trade."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=[Budget(name="budget"), TransactionCostCap(name="tc", limit=0)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    assert np.max(np.abs(w - W0)) <= 1e-6
    assert r.diagnostics.costs.total <= 1e-8


def test_k11_post_trade_nearest():
    """K11: post-trade nearest with the cap."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        constraints=BASE + [TransactionCostCap(name="tc", limit=0.002)],
        alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN,
        settings=SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.01, mode="nearest")),
    )
    r = solve(p)
    assert r.post_trade.status == "optimal"
    # The tc report in post_trade diagnostics constraints is not violated
    pt_diag = r.post_trade.diagnostics
    assert pt_diag is not None
    pt_constraints = {rep.row: rep for rep in pt_diag.constraints}
    assert "tc" in pt_constraints
    tc_rep = pt_constraints["tc"]
    # Not violated: value <= upper (limit=0.002)
    assert not tc_rep.violated
    assert tc_rep.value <= 0.002 + 1e-8
