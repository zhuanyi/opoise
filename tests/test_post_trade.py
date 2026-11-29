"""Acceptance tests of the post-solve minimum-trade filter (settings.post_trade)."""
import json

import numpy as np
import pytest
import yaml
from helpers import DATA, TIGHT, problem
from pydantic import ValidationError

from opoise import (
    Asset,
    AssetBounds,
    BetaBounds,
    Bounds,
    Budget,
    FactorRiskModel,
    GroupBounds,
    GroupRiskShareCap,
    PostTrade,
    Problem,
    Result,
    RiskCap,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    Universe,
    load_workspace,
    save_workspace,
    solve,
)
from opoise.post_trade import apply_post_trade

IDS = ["A", "B", "C", "D", "E", "F"]
D6 = np.array([0.04, 0.05, 0.06, 0.05, 0.07, 0.09])
W0 = {"A": 0.14, "B": 0.165, "C": 0.15, "D": 0.20, "E": 0.17, "F": 0.175}
OSQP = {"eps_abs": 1e-10, "eps_rel": 1e-10, "max_iter": 200000, "polish": True}
SCS = {"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iters": 200000}

W_STAR = np.array([0.1824324324, 0.1459459459, 0.1216216216, 0.2423076923, 0.1730769231,
                   0.1346153846])
NEAREST = np.array([0.1729054054, 0.165, 0.1120945946, 0.2438461538, 0.17, 0.1361538462])
RESOLVE = np.array([0.171, 0.165, 0.114, 0.2442857143, 0.17, 0.1357142857])
W0_VECTOR = np.array([W0[asset_id] for asset_id in IDS])
MODES = ("drop", "nearest", "resolve")


def toy(post=None, solver="CLARABEL", options=TIGHT, w0=W0, sectors=None, extra=()):
    universe = Universe(assets=[Asset(id=i, attributes={"sector": "S1" if i in "ABC" else "S2"}) for i in IDS])
    risk = FactorRiskModel(asset_ids=IDS, factor_ids=["F"], exposures=[[0.0]] * 6,
                           factor_covariance=[[0.01]], specific_variance=D6.tolist())
    sectors = sectors or {}
    constraints = [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                   GroupBounds(name="sectors", attribute="sector", bounds={"S1": Bounds(upper=0.45)}, **sectors),
                   *extra]
    return Problem(universe=universe, risk_model=risk, objective=[RiskTerm(aversion=1.0)],
                   constraints=constraints, initial_holdings=w0,
                   settings=SolverSettings(solver=solver, solver_options=options, post_trade=post))


def w(result_or_report):
    return np.array([result_or_report.weights[i] for i in result_or_report.weights])


def row(report, label):
    return next(r for r in report.diagnostics.constraints if r.row == label)


def synth(min_trade, mode, max_iter=10):
    return problem([RiskTerm(aversion=1.0)],
                   [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                    RiskCap(name="te", active=True, limit=0.05),
                    GroupBounds(name="sectors", attribute="sector", bounds={"S0": Bounds(upper=0.25)})],
                   initial_holdings=DATA.benchmark,
                   settings=SolverSettings(solver_options=TIGHT,
                                           post_trade=PostTrade(min_trade=min_trade, mode=mode,
                                                                max_iter=max_iter)))


def test_p1_drop_toy():
    result = solve(toy(PostTrade(min_trade=0.02, mode="drop")))
    post = result.post_trade
    assert w(result) == pytest.approx(W_STAR, abs=1e-7)
    assert result.objective_value == pytest.approx(0.00994724532, abs=1e-8)
    assert post.status == "optimal" and post.passes == 0 and post.converged
    assert post.fixed == post.dropped == ["B", "E"]
    expected = np.array([W_STAR[0], 0.165, W_STAR[2], W_STAR[3], 0.17, W_STAR[5]])
    assert w(post) == pytest.approx(expected, abs=1e-7)
    assert post.trades["B"] == 0.0 and post.trades["E"] == 0.0
    assert post.budget_gap == pytest.approx(0.0159771310, abs=1e-7)
    assert post.turnover_dropped == pytest.approx(0.0221309772, abs=1e-7)
    assert post.distance == pytest.approx(0.0193008975, abs=1e-7)
    assert post.violated == ["budget", "sectors[S1]"]
    assert row(post, "sectors[S1]").value == pytest.approx(0.4690540541, abs=1e-7)
    assert row(post, "sectors[S1]").violation == pytest.approx(0.0190540541, abs=1e-7)
    assert row(post, "budget").violation == pytest.approx(0.0159771310, abs=1e-7)
    assert post.objective_before == pytest.approx(0.00994724532, abs=1e-8)
    assert post.objective_after == pytest.approx(0.0101695908742, abs=1e-8)
    assert all(report.dual is None for report in post.diagnostics.constraints)
    assert post.message.startswith("drop: held 2 asset(s) at the initial holding; 2 row(s) violated")
    assert [asset.asset for asset in post.assets] == IDS
    assert post.assets[1].original_trade == pytest.approx(-0.0190540541, abs=1e-7)
    assert post.assets[1].trade == 0.0 and post.assets[1].fixed


def test_p2_nearest_toy():
    post = solve(toy(PostTrade(min_trade=0.02, mode="nearest"))).post_trade
    assert post.status == "optimal"
    assert post.passes == 1 and post.converged
    assert w(post) == pytest.approx(NEAREST, abs=1e-7)
    assert post.objective_after == pytest.approx(0.00997546868, abs=1e-8)
    assert post.distance == pytest.approx(0.02363866848, abs=1e-7)
    assert post.violated == []
    assert abs(post.budget_gap) <= 1e-9
    assert row(post, "sectors[S1]").value <= 0.45 + 1e-8
    assert all(report.dual is None for report in post.diagnostics.constraints)
    assert post.fixed == ["B", "E"]
    assert post.message == "nearest: held 2 asset(s) at the initial holding in 1 pass(es)"


def test_p3_resolve_toy():
    post = solve(toy(PostTrade(min_trade=0.02, mode="resolve"))).post_trade
    assert post.status == "optimal" and post.passes == 1
    assert w(post) == pytest.approx(RESOLVE, abs=1e-7)
    assert post.objective_after == pytest.approx(0.00997507857, abs=1e-8)
    assert post.distance == pytest.approx(0.02379987844, abs=1e-7)
    assert post.violated == []
    assert row(post, "budget").dual == pytest.approx(0.02442857143, abs=1e-6)
    assert row(post, "sectors[S1]").dual == pytest.approx(-0.01074857143, abs=1e-6)
    assert post.solve_seconds > 0


def test_p4_mode_ordering():
    posts = {mode: solve(toy(PostTrade(min_trade=0.02, mode=mode))).post_trade for mode in MODES}
    assert posts["resolve"].objective_after < posts["nearest"].objective_after < posts["drop"].objective_after
    assert posts["drop"].distance < posts["nearest"].distance < posts["resolve"].distance
    assert posts["drop"].violated
    assert posts["nearest"].violated == [] and posts["resolve"].violated == []


@pytest.mark.parametrize("solver", ["OSQP", "SCS"])
def test_p5_other_solvers(solver):
    options = {"OSQP": OSQP, "SCS": SCS}[solver]
    for mode, expected, objective in (("nearest", NEAREST, 0.00997546868),
                                      ("resolve", RESOLVE, 0.00997507857)):
        post = solve(toy(PostTrade(min_trade=0.02, mode=mode), solver=solver, options=options)).post_trade
        assert post.status == "optimal"
        assert w(post) == pytest.approx(expected, abs=1e-6)
        assert post.objective_after == pytest.approx(objective, abs=1e-8)


def test_p6_every_trade_small():
    results = {mode: solve(toy(PostTrade(min_trade=0.05, mode=mode))) for mode in MODES}
    drop = results["drop"].post_trade
    assert w(drop) == pytest.approx(W0_VECTOR, abs=1e-12)
    assert drop.fixed == IDS
    assert drop.violated == ["sectors[S1]"]
    assert row(drop, "sectors[S1]").value == pytest.approx(0.455, abs=1e-12)
    assert drop.objective_after == pytest.approx(0.0102745, abs=1e-12)
    for mode in ("nearest", "resolve"):
        post = results[mode].post_trade
        assert post.status == "infeasible"
        assert post.weights is None and post.diagnostics is None and post.objective_after is None
        assert post.infeasibility.conflict_set == ["sectors", "post_trade_fixed"]
        assert post.infeasibility.solves == 5
        assert post.message.startswith(
            f"{mode}: holding 6 asset(s) at the initial holding gives status infeasible"
        )
        assert results[mode].status == "optimal"
        assert w(results[mode]) == pytest.approx(W_STAR, abs=1e-7)


@pytest.mark.parametrize("mode", MODES)
def test_p7_nothing_to_drop(mode):
    result = solve(toy(PostTrade(min_trade=0.001, mode=mode)))
    post = result.post_trade
    assert post.passes == 0 and post.fixed == [] and post.dropped == []
    assert post.weights == result.weights
    assert post.diagnostics == result.diagnostics
    assert post.objective_after == post.objective_before
    assert post.budget_gap == 0.0
    assert post.message == "no trade below min_trade 0.001"


def test_p8_soft_constraint():
    results = {
        mode: solve(toy(PostTrade(min_trade=0.02, mode=mode), sectors={"soft": SoftSpec(penalty=0.005)}))
        for mode in MODES
    }
    main = results["drop"]
    assert main.objective_value == pytest.approx(0.00980673956, abs=1e-8)
    assert main.diagnostics.penalty == pytest.approx(0.000303064, abs=1e-8)
    for mode in MODES:
        assert results[mode].post_trade.fixed == ["B", "C", "D", "E"]
    drop = results["drop"].post_trade
    assert drop.objective_after == pytest.approx(0.01009957604, abs=1e-8)
    assert drop.diagnostics.penalty == pytest.approx(0.0003600259, abs=1e-9)
    assert drop.violated == ["budget", "sectors[S1]"]
    nearest = results["nearest"].post_trade
    assert w(nearest) == pytest.approx(
        np.array([0.2011125524, 0.165, 0.15, 0.2, 0.17, 0.1138874476]), abs=1e-7
    )
    assert nearest.objective_after == pytest.approx(0.00984999468, abs=1e-8)
    assert nearest.violated == ["sectors[S1]"]
    assert row(nearest, "sectors[S1]").violation == pytest.approx(0.0661125524, abs=1e-7)
    resolve = results["resolve"].post_trade
    assert resolve.weights["A"] == pytest.approx(0.1988461538, abs=1e-7)
    assert resolve.weights["F"] == pytest.approx(0.1161538462, abs=1e-7)
    assert resolve.objective_after == pytest.approx(0.00984932692, abs=1e-8)
    assert row(resolve, "sectors[S1]").dual == pytest.approx(-0.005, abs=1e-6)
    assert row(resolve, "budget").dual == pytest.approx(0.0209076923, abs=1e-6)
    assert resolve.objective_after < nearest.objective_after


def test_p9_priority_hierarchy():
    def build(post):
        return toy(post, sectors={"priority": 1},
                   extra=[AssetBounds(name="a_floor", per_asset={"A": Bounds(lower=0.5)}, priority=2)])

    results = {mode: solve(build(PostTrade(min_trade=0.02, mode=mode))) for mode in MODES}
    assert results["drop"].hierarchy.relaxed and results["drop"].hierarchy.solves == 4
    for mode in MODES:
        assert results[mode].post_trade.fixed == ["E"]
    drop = results["drop"].post_trade
    assert drop.violated == ["budget", "a_floor[A]"]
    assert drop.budget_gap == pytest.approx(-0.0030766, abs=1e-6)
    assert drop.hierarchy is None
    for mode in ("nearest", "resolve"):
        post = results[mode].post_trade
        assert post.hierarchy.relaxed and post.hierarchy.solves == 4
        assert post.violated == ["a_floor[A]"]
        assert row(post, "a_floor[A]").violation == pytest.approx(0.05, abs=1e-5)
        assert row(post, "sectors[S1]").value <= 0.45 + 2e-6
        report = row(post, "a_floor[A]")
        assert report.mode == "priority" and report.priority == 2
    assert results["nearest"].post_trade.objective_after == pytest.approx(0.0147644612, abs=1e-7)
    assert results["resolve"].post_trade.objective_after == pytest.approx(0.0147644046, abs=1e-7)


def test_p10_no_initial_holdings():
    results = {mode: solve(toy(PostTrade(min_trade=0.15, mode=mode), w0={})) for mode in MODES}
    for mode in MODES:
        assert results[mode].post_trade.fixed == ["B", "C", "F"]
    drop = results["drop"].post_trade
    assert w(drop) == pytest.approx(np.array([W_STAR[0], 0, 0, W_STAR[3], W_STAR[4], 0]), abs=1e-7)
    assert row(drop, "budget").value == pytest.approx(0.5978170508, abs=1e-7)
    assert drop.violated == ["budget"]
    assert drop.objective_after == pytest.approx(0.00636380821, abs=1e-8)
    nearest = results["nearest"].post_trade
    assert w(nearest) == pytest.approx(
        np.array([0.3164934087, 0, 0, 0.3763686803, 0.307137911, 0]), abs=1e-7
    )
    assert nearest.objective_after == pytest.approx(0.0176927510, abs=1e-8)
    resolve = results["resolve"].post_trade
    assert w(resolve) == pytest.approx(
        np.array([0.421686747, 0, 0, 0.3373493976, 0.2409638554, 0]), abs=1e-7
    )
    assert resolve.objective_after == pytest.approx(0.0168674699, abs=1e-8)
    assert row(resolve, "budget").dual == pytest.approx(0.0337349398, abs=1e-6)


def test_p11_passes():
    nearest = solve(synth(0.015, "nearest")).post_trade
    assert nearest.passes == 3 and nearest.converged
    assert nearest.fixed == ["A005", "A006", "A014", "A016", "A017", "A018", "A019"]
    free = [nearest.trades[asset_id] for asset_id in nearest.trades if asset_id not in nearest.fixed]
    assert min(abs(trade) for trade in free) == pytest.approx(0.01707485, abs=1e-6)
    assert min(abs(trade) for trade in free) >= 0.015
    assert nearest.objective_after == pytest.approx(0.0254221768, abs=1e-7)
    assert nearest.violated == []
    resolve = solve(synth(0.015, "resolve")).post_trade
    assert resolve.passes == 2
    assert resolve.fixed == ["A005", "A016", "A017", "A018", "A019"]
    free = [resolve.trades[asset_id] for asset_id in resolve.trades if asset_id not in resolve.fixed]
    assert min(abs(trade) for trade in free) == pytest.approx(0.0153297, abs=1e-6)
    assert resolve.objective_after == pytest.approx(0.0251759671, abs=1e-7)
    assert row(resolve, "te").dual == pytest.approx(-0.1219430817, abs=1e-5)
    nearest_one = solve(synth(0.015, "nearest", max_iter=1)).post_trade
    assert nearest_one.converged is False
    assert nearest_one.small_trades == ["A006", "A019"]
    assert nearest_one.fixed == ["A005", "A016", "A017", "A018"]
    assert nearest_one.objective_after == pytest.approx(0.0251589168, abs=1e-7)
    resolve_one = solve(synth(0.015, "resolve", max_iter=1)).post_trade
    assert resolve_one.small_trades == ["A019"]
    assert resolve_one.objective_after == pytest.approx(0.0251576369, abs=1e-7)
    for post in (nearest_one, resolve_one):
        assert "still below min_trade after max_iter 1 pass(es)" in post.message


def test_p12_later_pass_fails(monkeypatch):
    import opoise.post_trade

    real = opoise.post_trade.solve
    calls = {"count": 0}

    def wrapper(inner):
        calls["count"] += 1
        if calls["count"] == 2:
            return Result(status="error", solver="CLARABEL", solve_seconds=0.0, message="boom")
        return real(inner)

    monkeypatch.setattr(opoise.post_trade, "solve", wrapper)
    post = solve(synth(0.015, "resolve")).post_trade
    assert post.status == "optimal"
    assert post.passes == 2
    assert post.converged is False
    assert post.small_trades == ["A019"]
    assert post.objective_after == pytest.approx(0.0251576369, abs=1e-7)
    assert "pass 2 gave status error (boom); kept pass 1, which has 1 trade(s) below min_trade" in post.message


def test_p13_share_cap():
    def build(post):
        return problem([RiskTerm(aversion=1.0)],
                       [Budget(name="budget"),
                        GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.3})],
                       initial_holdings=DATA.benchmark,
                       settings=SolverSettings(solver_options=TIGHT, post_trade=post))

    results = {mode: solve(build(PostTrade(min_trade=0.01, mode=mode))) for mode in MODES}
    main = results["drop"]
    assert main.sca.converged
    assert main.objective_value == pytest.approx(0.0212762859, abs=1e-7)
    for mode in MODES:
        assert len(results[mode].post_trade.fixed) == 2
    drop = results["drop"].post_trade
    assert drop.violated == ["budget", "share[S0]"]
    assert row(drop, "share[S0]").value == pytest.approx(0.3052534876, abs=1e-6)
    nearest = results["nearest"].post_trade
    assert nearest.sca.converged
    assert row(nearest, "share[S0]").value <= 0.3 + 1e-6
    assert nearest.objective_after == pytest.approx(0.0212874083, abs=1e-6)
    resolve = results["resolve"].post_trade
    assert resolve.sca.converged
    assert resolve.objective_after == pytest.approx(0.0212871464, abs=1e-6)
    assert resolve.objective_after < nearest.objective_after
    assert row(resolve, "budget").dual == pytest.approx(0.0426113571, abs=1e-5)
    assert row(resolve, "share[S0]").dual is None


def test_p14_validation_and_workspace(tmp_path):
    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        PostTrade(min_trade=0, mode="drop")
    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        PostTrade(min_trade=-0.01, mode="drop")
    with pytest.raises(ValidationError, match="Input should be a finite number"):
        PostTrade(min_trade=float("nan"), mode="drop")
    with pytest.raises(ValidationError, match="Input should be a finite number"):
        PostTrade(min_trade=float("inf"), mode="drop")
    with pytest.raises(ValidationError, match="Input should be 'drop', 'nearest' or 'resolve'"):
        PostTrade(min_trade=0.01, mode="round")
    with pytest.raises(ValidationError, match="Field required"):
        PostTrade(min_trade=0.01)
    with pytest.raises(ValidationError, match="Input should be greater than or equal to 1"):
        PostTrade(min_trade=0.01, mode="drop", max_iter=0)
    with pytest.raises(ValidationError, match="Input should be a valid integer"):
        PostTrade(min_trade=0.01, mode="drop", max_iter=2.0)
    with pytest.raises(ValidationError, match="Input should be a valid integer"):
        PostTrade(min_trade=0.01, mode="drop", max_iter=True)
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        PostTrade(min_trade=0.01, mode="drop", bogus=1)
    assert PostTrade.model_validate_json('{"min_trade": 0.01, "mode": "drop", "max_iter": 3}').max_iter == 3

    reserved = AssetBounds(name="post_trade_fixed", lower=0.0)
    base = {"universe": DATA.universe, "risk_model": DATA.risk_model,
                "objective": [RiskTerm(aversion=1.0)], "constraints": [reserved]}
    with pytest.raises(ValidationError,
                       match="constraint name 'post_trade_fixed' is reserved for the post-trade filter"):
        Problem(**base, settings=SolverSettings(post_trade=PostTrade(min_trade=0.01, mode="drop")))
    assert Problem(**base).constraints[0].name == "post_trade_fixed"

    assert "post_trade" not in SolverSettings().model_dump(mode="json")
    dumped = SolverSettings(post_trade=PostTrade(min_trade=0.01, mode="nearest")).model_dump(mode="json")
    assert dumped["post_trade"] == {"min_trade": 0.01, "mode": "nearest", "max_iter": 10}

    saved = Problem(universe=DATA.universe, risk_model=DATA.risk_model, benchmark=DATA.benchmark,
                    objective=[RiskTerm(aversion=1.0)], constraints=[Budget(name="budget")],
                    settings=SolverSettings(post_trade=PostTrade(min_trade=0.01, mode="nearest")))
    for suffix in (".json", ".yaml"):
        path = tmp_path / f"ws{suffix}"
        save_workspace(saved, path)
        assert load_workspace(path) == saved
    raw = json.loads((tmp_path / "ws.json").read_text())
    assert raw["schema_version"] == 2
    assert yaml.safe_load((tmp_path / "ws.yaml").read_text())["problem"]["settings"]["post_trade"] == {
        "min_trade": 0.01, "mode": "nearest", "max_iter": 10
    }


def test_p15_solve_equals_apply():
    r0 = solve(toy())
    assert r0.post_trade is None
    for mode in MODES:
        spec = PostTrade(min_trade=0.02, mode=mode)
        r1 = solve(toy(spec))
        assert r1.weights == r0.weights
        assert r1.objective_value == r0.objective_value
        assert r1.diagnostics == r0.diagnostics
        applied = apply_post_trade(toy(spec), r0, spec)
        assert applied.post_trade.weights == pytest.approx(r1.post_trade.weights, abs=1e-12)
    with pytest.raises(ValueError, match="no post-trade specification"):
        apply_post_trade(toy(), r0)


def test_p16_original_not_optimal():
    result = solve(problem([RiskTerm(aversion=1.0)],
                           [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                            BetaBounds(name="beta_min", lower=5.0)],
                           settings=SolverSettings(solver_options=TIGHT,
                                                   post_trade=PostTrade(min_trade=0.01, mode="resolve"))))
    assert result.status == "infeasible"
    assert result.post_trade is None
    assert result.infeasibility.conflict_set == ["budget", "long_only", "beta_min"]


def test_p17_missing_diagnostics_message():
    r0 = solve(toy())
    spec = PostTrade(min_trade=0.02, mode="drop")
    stripped = r0.model_copy(update={"diagnostics": None, "objective_value": None})
    with pytest.raises(ValueError,
                       match="result has no diagnostics or objective value; pass a result returned by solve"):
        apply_post_trade(toy(spec), stripped, spec)
