import re

import cvxpy as cp
import numpy as np
import pytest
from helpers import DATA, IDS, SIGMA, TIGHT, as_dict, problem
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
    TransactionCostModel,
    TransactionCostTerm,
    Universe,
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


# ---------------------------------------------------------------- C1: one-asset band
@pytest.mark.parametrize("alpha,expected", [
    (-0.02, -0.0875),
    (0.004, 0.05),
    (0.008, 0.05),
    (0.011, 0.05),
    (0.03, 0.1625),
])
def test_c1_one_asset_band(alpha, expected):
    p = one_asset(alpha, 0.05, AssetCost(buy=0.004, sell=0.006))
    r = solve(p)
    assert r.status == "optimal"
    w = r.weights["A"]
    assert abs(w - expected) < 1e-6


# ---------------------------------------------------------------- C2: KKT band on 20 assets
def test_c2_kkt_band():
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN)
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    t = w - W0
    g = ALPHA - 2 * LAM * SIGMA @ w
    untraded = 0
    for i in range(N):
        if abs(t[i]) <= 1e-7:
            assert -SELL[i] - 1e-6 <= g[i] <= BUY[i] + 1e-6
            untraded += 1
        elif t[i] > 0:
            assert abs(g[i] - BUY[i]) < 1e-6
        else:
            assert abs(g[i] + SELL[i]) < 1e-6
    assert untraded >= 1


# ---------------------------------------------------------------- C3: cost report consistency
def test_c3_cost_report():
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN)
    r = solve(p)
    w = weights(r)
    t = w - W0
    expected_total = float(np.sum(BUY * np.maximum(t, 0) + SELL * np.maximum(-t, 0)))
    costs = r.diagnostics.costs
    assert costs is not None
    assert abs(costs.total - expected_total) < 1e-12
    assert costs.linear == costs.total
    assert abs(sum(costs.by_asset.values()) - costs.total) < 1e-12
    assert list(costs.by_asset) == IDS
    expected_obj = float(-ALPHA @ w + LAM * w @ SIGMA @ w + expected_total)
    assert abs(r.objective_value - expected_obj) < 1e-9


# ---------------------------------------------------------------- C4: scale=2.0 vs doubled costs
def test_c4_scale():
    p1 = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm(scale=2.0)], alpha=SIG,
                 initial_holdings=HOLD, transaction_costs=LIN, constraints=BASE)
    LIN2 = TransactionCostModel(per_asset={i: AssetCost(buy=float(2 * b), sell=float(2 * s))
                                           for i, b, s in zip(IDS, BUY, SELL)})
    p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG,
                 initial_holdings=HOLD, transaction_costs=LIN2, constraints=BASE)
    r1 = solve(p1)
    r2 = solve(p2)
    assert r1.status == "optimal" and r2.status == "optimal"
    assert np.max(np.abs(weights(r1) - weights(r2))) < 1e-6
    assert abs(r1.objective_value - r2.objective_value) < 1e-9


# ---------------------------------------------------------------- C5: cost_report standalone
def test_c5_cost_report_standalone():
    from opoise import cost_report
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN)
    # At initial holdings, cost is zero
    rep = cost_report(p, HOLD)
    assert rep is not None
    assert rep.total == 0.0

    # All weight on A000
    w_a000 = {IDS[0]: 1.0}
    rep2 = cost_report(p, w_a000)
    t = np.zeros(N)
    t[0] = 1.0 - 1.0 / N
    t[1:] = -1.0 / N
    expected = float(np.sum(BUY * np.maximum(t, 0) + SELL * np.maximum(-t, 0)))
    assert abs(rep2.total - expected) < 1e-12

    # Problem without costs
    p_nc = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD)
    assert cost_report(p_nc, HOLD) is None

    # Unknown asset
    with pytest.raises(ValueError, match=re.escape("weights: unknown asset 'ZZZ'")):
        cost_report(p, {"ZZZ": 1.0})


# ---------------------------------------------------------------- C6: engine vs direct cvxpy
def test_c6_engine_vs_direct():
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN, constraints=BASE)
    r = solve(p)
    assert r.status == "optimal"

    # Direct cvxpy solve
    w_cvx = cp.Variable(N)
    obj = -ALPHA @ w_cvx + LAM * cp.quad_form(w_cvx, SIGMA)
    obj += BUY @ cp.pos(w_cvx - W0) + SELL @ cp.neg(w_cvx - W0)
    constraints = [cp.sum(w_cvx) == 1, w_cvx >= 0]
    prob = cp.Problem(cp.Minimize(obj), constraints)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    w_direct = np.array(w_cvx.value)

    assert np.max(np.abs(weights(r) - w_direct)) < 1e-6
    assert abs(r.objective_value - 0.040609286517) < 1e-9
    assert abs(r.diagnostics.costs.total - 0.002425012357) < 1e-9
    assert abs(r.diagnostics.turnover - 0.7941691941) < 1e-8


# ---------------------------------------------------------------- C7: post-trade
@pytest.mark.parametrize("mode,expected_obj", [
    ("drop", 0.0399235977),
    ("nearest", 0.0406508960),
    ("resolve", 0.0406265282),
])
def test_c7_post_trade(mode, expected_obj):
    from opoise import PostTrade
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN, constraints=BASE,
                settings=SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.01, mode=mode)))
    r = solve(p)
    assert r.status == "optimal"
    pt = r.post_trade
    assert pt.status == "optimal"
    assert len(pt.fixed) == 3
    assert abs(pt.objective_before - 0.0406092865) < 1e-9
    assert abs(pt.objective_after - expected_obj) < 1e-8

    # Verify objective_after = numpy utility
    wp = np.array([pt.weights[i] for i in IDS])
    t_wp = wp - W0
    cost_wp = float(np.sum(BUY * np.maximum(t_wp, 0) + SELL * np.maximum(-t_wp, 0)))
    numpy_obj = float(-ALPHA @ wp + LAM * wp @ SIGMA @ wp + cost_wp)
    assert abs(pt.objective_after - numpy_obj) < 1e-9
    assert abs(pt.diagnostics.costs.total - cost_wp) < 1e-12


# ---------------------------------------------------------------- C8: SCA
def test_c8_sca():
    from opoise import GroupRiskShareCap
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN, constraints=BASE + [GroupRiskShareCap(name="share", attribute="sector",
                                                                            caps={"S0": 0.2})])
    r = solve(p)
    assert r.status == "optimal"
    assert r.sca.converged
    assert r.sca.iterations == 6
    # Check S0 share
    s0_mask = np.array([1.0 if a.attributes.get("sector") == "S0" else 0.0 for a in DATA.universe.assets])
    w = weights(r)
    exposures, factor_cov, spec_var = DATA.risk_model.arrays()
    row_of = {aid: row for row, aid in enumerate(DATA.risk_model.asset_ids)}
    rows = np.array([row_of[i] for i in IDS])
    B_sub = exposures[rows]
    F_sub = factor_cov
    Sigma = B_sub @ F_sub @ B_sub.T + np.diag(spec_var[rows])
    s0_var = float(w * s0_mask @ Sigma @ (w * s0_mask))
    total_var = float(w @ Sigma @ w)
    s0_share = s0_var / total_var if total_var > 0 else 0.0
    assert s0_share <= 0.2 + 1e-6
    assert r.diagnostics.costs is not None


# ---------------------------------------------------------------- C9: no-trade assets
def test_c9_no_trade():
    # Without cost term
    p_no = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD, constraints=BASE)
    r_no = solve(p_no)
    t_no = weights(r_no) - W0
    untraded_no = int(np.sum(np.abs(t_no) < 1e-7))

    # With cost term
    p_yes = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                    transaction_costs=LIN, constraints=BASE)
    r_yes = solve(p_yes)
    t_yes = weights(r_yes) - W0
    untraded_yes = int(np.sum(np.abs(t_yes) < 1e-7))

    assert untraded_no == 0
    assert untraded_yes == 2
    assert abs(r_no.diagnostics.turnover - 0.9509) < 1e-4
    assert abs(r_yes.diagnostics.turnover - 0.7942) < 1e-4


# ---------------------------------------------------------------- C10: OSQP
def test_c10_osqp():
    from opoise import compile_problem
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN, constraints=BASE)
    compiled = compile_problem(p)
    assert compiled.cvx.is_qp()

    settings_osqp = SolverSettings(solver="OSQP", solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000})
    p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                 transaction_costs=LIN, constraints=BASE, settings=settings_osqp)
    r_osqp = solve(p2)
    r_clarabel = solve(p)
    assert np.max(np.abs(weights(r_osqp) - weights(r_clarabel))) < 1e-5


# ---------------------------------------------------------------- C11: validation
@pytest.mark.parametrize("constructor,match", [
    (lambda: AssetCost(buy=-0.001), "Input should be greater than or equal to 0"),
    (lambda: AssetCost(sell=float("nan")), "Input should be a finite number"),
    (lambda: AssetCost(buy=None), "Input should be a valid number"),
    (lambda: AssetCost(spread=0.001), "Extra inputs are not permitted"),
])
def test_c11_validation_pydantic(constructor, match):
    with pytest.raises(ValidationError, match=re.escape(match)):
        constructor()


def test_c11_validation_unknown_asset():
    with pytest.raises(ValidationError, match=re.escape("transaction_costs: unknown asset 'ZZZ'")):
        Problem(universe=DATA.universe, risk_model=DATA.risk_model,
                objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD,
                transaction_costs=TransactionCostModel(per_asset={"ZZZ": AssetCost()}))


def test_c11_validation_missing_assets():
    partial = {IDS[i]: AssetCost(buy=0.001) for i in range(13)}
    with pytest.raises(ValidationError, match=re.escape(
            "transaction_costs: missing assets: A013, A014, A015, A016, A017 (+2 more)")):
        Problem(universe=DATA.universe, risk_model=DATA.risk_model,
                objective=[AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()],
                alpha=SIG, initial_holdings=HOLD,
                transaction_costs=TransactionCostModel(per_asset=partial))


def test_c11_validation_requires_costs():
    with pytest.raises(ValidationError, match=re.escape(
            "objective term 2 (transaction_cost) requires problem.transaction_costs")):
        problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD)


# ---------------------------------------------------------------- C12: schema
def test_c12_schema(tmp_path):
    import json

    import yaml

    from opoise import load_workspace, save_workspace
    # Without costs
    p_nc = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG, initial_holdings=HOLD)
    dump_nc = p_nc.model_dump()
    assert "transaction_costs" not in dump_nc
    r_nc = solve(p_nc)
    assert "costs" not in r_nc.diagnostics.model_dump()

    # With LIN
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=LIN)
    term_dump = p.objective[2].model_dump(mode="json")
    assert term_dump == {"type": "transaction_cost", "scale": 1.0}

    # default excluded when None
    model_dump = LIN.model_dump(mode="json")
    assert "default" not in model_dump

    # Workspace round trip
    for ext in (".json", ".yaml"):
        path = tmp_path / f"ws{ext}"
        save_workspace(p, path)
        p2 = load_workspace(path)
        assert p.model_dump() == p2.model_dump()

    # schema_version == 2 in the raw file
    json_path = tmp_path / "ws.json"
    save_workspace(p, json_path)
    raw_json = json.loads(json_path.read_text())
    assert raw_json["schema_version"] == 2

    yaml_path = tmp_path / "ws.yaml"
    save_workspace(p, yaml_path)
    raw_yaml = yaml.safe_load(yaml_path.read_text())
    assert raw_yaml["schema_version"] == 2

    # Problem round-trip through JSON
    p_rt = Problem.model_validate(p.model_dump(mode="json"))
    assert isinstance(p_rt.objective[2], TransactionCostTerm)


# ---------------------------------------------------------------- C13: provider
def test_c13_provider():
    from opoise import TransactionCostProvider

    class GoodProvider:
        def transaction_costs(self, asset_ids, as_of):
            return TransactionCostModel(default=AssetCost())

    assert isinstance(GoodProvider(), TransactionCostProvider)

    class BadProvider:
        pass

    assert not isinstance(BadProvider(), TransactionCostProvider)


# ---------------------------------------------------------------- C14: spread_commission
def test_c14_spread_commission():
    from opoise import spread_commission
    sc = spread_commission(0.0005, 0.0002, sell_fee=0.001)
    assert sc.buy == pytest.approx(0.0007)
    assert sc.sell == pytest.approx(0.0017)

    with pytest.raises(ValueError, match="spread_commission: half_spread is negative"):
        spread_commission(-0.1)


# ---------------------------------------------------------------- C15: default + override
def test_c15_default_override():
    from opoise import compile_problem
    model = TransactionCostModel(
        default=AssetCost(buy=0.001, sell=0.001),
        per_asset={"A003": AssetCost(buy=0.01)}
    )
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm()], alpha=SIG, initial_holdings=HOLD,
                transaction_costs=model, constraints=BASE)
    ctx = compile_problem(p).context
    assert ctx.cost_buy[3] == 0.01
    assert ctx.cost_sell[3] == 0.0
    for i in range(N):
        if i != 3:
            assert ctx.cost_buy[i] == 0.001
            assert ctx.cost_sell[i] == 0.001


# ---------------------------------------------------------------- C16: project term
def test_c16_project_term():
    from typing import ClassVar, Literal

    from opoise import (
        objectives,
        register_objective,
        unregister_objective,
    )
    from opoise.objectives.base import ObjectiveBase

    @register_objective
    class HalfCost(ObjectiveBase):
        category: ClassVar = objectives.cost.CATEGORY
        requires_transaction_costs: ClassVar[bool] = True
        type: Literal["half_cost"] = "half_cost"

        def build(self, ctx):
            return 0.5 * ctx.transaction_cost()

    try:
        # Without model
        with pytest.raises(ValidationError, match=re.escape("objective term 2 (half_cost) requires problem.transaction_costs")):
            problem([AlphaTerm(), RiskTerm(aversion=LAM), HalfCost()], alpha=SIG, initial_holdings=HOLD, constraints=BASE)

        # With LIN
        p1 = problem([AlphaTerm(), RiskTerm(aversion=LAM), HalfCost()], alpha=SIG, initial_holdings=HOLD,
                     transaction_costs=LIN, constraints=BASE)
        p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM), TransactionCostTerm(scale=0.5)], alpha=SIG, initial_holdings=HOLD,
                     transaction_costs=LIN, constraints=BASE)
        r1 = solve(p1)
        r2 = solve(p2)
        assert np.max(np.abs(weights(r1) - weights(r2))) < 1e-7
    finally:
        unregister_objective("half_cost")


# ---------------------------------------------------------------- C17: existing objective terms with cost
def test_c17_existing_terms_with_cost():
    from opoise import AlphaUncertaintyTerm, EpoTerm
    # EpoTerm + cost
    p1 = problem([EpoTerm(aversion=LAM, shrinkage=0.5, anchor="initial"), TransactionCostTerm()],
                 alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN, constraints=BASE)
    r1 = solve(p1)
    assert r1.status == "optimal"

    # AlphaUncertaintyTerm + cost
    p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM), AlphaUncertaintyTerm(kappa=0.05), TransactionCostTerm()],
                 alpha=SIG, initial_holdings=HOLD, transaction_costs=LIN, constraints=BASE)
    r2 = solve(p2)
    assert r2.status == "optimal"
