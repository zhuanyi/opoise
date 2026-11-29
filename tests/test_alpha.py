"""Alpha signal, AlphaTerm and alpha report (WP11a)."""
import re

import numpy as np
import pytest
from helpers import BENCH, DATA, IDS, SIGMA, TIGHT, as_dict, problem, row
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    Budget,
    Problem,
    RiskTerm,
    SolverSettings,
    solve,
)

N = len(IDS)
ALPHA = np.array([0.01 * (k % 5 - 2) for k in range(N)])
SD = np.array([0.005 + 0.0025 * (k % 3) for k in range(N)])
SIG = AlphaSignal(values=as_dict(ALPHA), uncertainty=as_dict(SD))
V = np.diag(SIGMA).copy()
W0 = np.full(N, 1.0 / N)
LAM = 2.0


def weights(result):
    return np.array([result.weights[i] for i in IDS])


def shrunk(theta):
    return (1 - theta) * SIGMA + theta * np.diag(V)


def budget_form(Q, g):
    """argmin x'Qx - g'x subject to sum(x) = 1."""
    Qi = np.linalg.inv(2 * Q)
    one = np.ones(N)
    nu = (1 - one @ Qi @ g) / (one @ Qi @ one)
    return Qi @ (g + nu * one)


def test_A1_unconstrained_mvo():
    """AlphaTerm + RiskTerm: unconstrained MVO closed form."""
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG)
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    expected = np.linalg.solve(2 * LAM * SIGMA, ALPHA)
    assert np.max(np.abs(w - expected)) < 1e-6
    expected_obj = -(ALPHA @ np.linalg.solve(SIGMA, ALPHA)) / (4 * LAM)
    assert abs(r.objective_value - expected_obj) < 1e-9


def test_A2_with_budget():
    """AlphaTerm + RiskTerm + Budget: budget closed form."""
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM)], [Budget(name="budget")], alpha=SIG)
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    expected = budget_form(LAM * SIGMA, ALPHA)
    assert np.max(np.abs(w - expected)) < 1e-6


def test_A3_scale():
    """AlphaTerm(scale=12): 12x alpha scales the signal."""
    p = problem([AlphaTerm(scale=12.0), RiskTerm(aversion=LAM)], alpha=SIG)
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    expected = np.linalg.solve(2 * LAM * SIGMA, 12 * ALPHA)
    assert np.max(np.abs(w - expected)) < 1e-5


def test_A4_active():
    """AlphaTerm(active=True) vs AlphaTerm(): same weights, objective differs by s'b."""
    p1 = problem([AlphaTerm(), RiskTerm(aversion=LAM)], [Budget(name="budget")], alpha=SIG)
    p2 = problem([AlphaTerm(active=True), RiskTerm(aversion=LAM)], [Budget(name="budget")], alpha=SIG)
    r1 = solve(p1)
    r2 = solve(p2)
    assert r1.status == "optimal" and r2.status == "optimal"
    w1, w2 = weights(r1), weights(r2)
    assert np.max(np.abs(w1 - w2)) < 1e-7
    expected_diff = ALPHA @ BENCH
    assert abs((r2.objective_value - r1.objective_value) - expected_diff) < 1e-9


def test_A5_alpha_report_fields():
    """Diagnostics.alpha: expected_return, active_expected_return, uncertainty, by_asset."""
    p = problem([AlphaTerm(), RiskTerm(aversion=LAM)], [Budget(name="budget")], alpha=SIG)
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    alpha_diag = r.diagnostics.alpha
    assert alpha_diag is not None
    assert abs(alpha_diag.expected_return - (ALPHA @ w)) < 1e-9
    assert abs(alpha_diag.active_expected_return - (ALPHA @ (w - BENCH))) < 1e-9
    assert abs(alpha_diag.uncertainty - np.linalg.norm(SD * w)) < 1e-9
    assert abs(sum(alpha_diag.by_asset.values()) - alpha_diag.expected_return) < 1e-12
    assert list(alpha_diag.by_asset.keys()) == IDS


def test_A6_alpha_report_standalone():
    """alpha_report standalone: on any portfolio, None without alpha, unknown asset error."""
    from opoise import alpha_report

    p = problem([RiskTerm(aversion=1.0)], [Budget(name="budget")], alpha=SIG)
    r = solve(p)
    assert r.status == "optimal"
    w_dict = {"A000": 0.5, "A004": 0.5}
    rep = alpha_report(p, w_dict)
    assert rep is not None
    ALPHA_vec = np.array([0.01 * (k % 5 - 2) for k in range(N)])
    w_vec = np.zeros(N)
    w_vec[0] = 0.5
    w_vec[4] = 0.5
    assert abs(rep.expected_return - (ALPHA_vec @ w_vec)) < 1e-12
    assert abs(rep.active_expected_return - (ALPHA_vec @ (w_vec - BENCH))) < 1e-9
    assert abs(rep.uncertainty - np.linalg.norm(SD * w_vec)) < 1e-9

    p_no_alpha = problem([RiskTerm(aversion=1.0)], [Budget(name="budget")])
    assert alpha_report(p_no_alpha, {"A000": 1.0}) is None

    with pytest.raises(ValueError, match=re.escape("weights: unknown asset 'ZZZ'")):
        alpha_report(p, {"ZZZ": 1.0})

    r2 = solve(problem([RiskTerm(aversion=1.0)], [Budget(name="budget")], alpha=SIG))
    assert r2.diagnostics.alpha is not None
    w2 = weights(r2)
    assert abs(r2.diagnostics.alpha.expected_return - (ALPHA @ w2)) < 1e-9


def test_A7_alpha_only_lp():
    """AlphaTerm alone + bounds: LP, top-5 assets at upper bound."""
    p = problem(
        [AlphaTerm()],
        [Budget(name="budget"), AssetBounds(name="lo", lower=0.0, upper=0.2)],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert abs(r.objective_value - (-0.018)) < 1e-8
    w = weights(r)
    top_assets = ["A004", "A009", "A014", "A019"]
    for asset_id in top_assets:
        assert abs(w[IDS.index(asset_id)] - 0.2) < 1e-6


def test_A8_unbounded():
    """AlphaTerm alone without bounds: unbounded status."""
    p = problem([AlphaTerm()], [Budget(name="budget")], alpha=SIG)
    r = solve(p)
    assert r.status == "unbounded"
    assert r.weights is None


@pytest.mark.parametrize(
    "data,msg",
    [
        ({"values": {"A000": float("nan")}}, "Input should be a finite number"),
        ({"values": {"A000": float("inf")}}, "Input should be a finite number"),
        (None, "Input should be a finite number"),
        ({"values": {"A000": None}}, "Input should be a valid number"),
        ({"values": {"A000": 0.01}, "missing": "skip"}, "Input should be 'error' or 'zero'"),
        ({"values": {"A000": 0.01}, "uncertainty": {"A000": -1.0}}, "alpha: uncertainty of 'A000' is negative"),
        ({"values": {"A000": 0.01, "A001": 0.01}, "uncertainty": {"A000": 0.005}}, "alpha: uncertainty missing for assets: A001"),
        ({"values": {"A000": 0.01}, "uncertainty": {"A000": 0.005, "A009": 0.005}}, "alpha: uncertainty for asset 'A009' has no alpha"),
        ({"values": {}, "horizon": "annual"}, "Extra inputs are not permitted"),
    ],
)
def test_A9_validation_alpha_signal(data, msg):
    """AlphaSignal validation messages."""
    if data is None:
        with pytest.raises(ValidationError, match=re.escape(msg)):
            AlphaSignal.model_validate_json('{"values": {"A000": NaN}}')
    else:
        with pytest.raises(ValidationError, match=re.escape(msg)):
            AlphaSignal(**data)


@pytest.mark.parametrize(
    "make_problem,msg",
    [
        (lambda: problem([AlphaTerm(scale=0.0), RiskTerm(aversion=1.0)]), "Input should be greater than 0"),
        (lambda: problem([AlphaTerm(), RiskTerm(aversion=1.0)]), "objective term 0 (alpha) requires problem.alpha"),
        (lambda: problem([AlphaTerm(active=True)], benchmark=None), "objective term 0 (active risk) requires a benchmark"),
    ],
)
def test_A9_validation_problem(make_problem, msg):
    """Problem validation messages for alpha."""
    with pytest.raises(ValidationError, match=re.escape(msg)):
        make_problem()


@pytest.mark.parametrize(
    "msg,make_problem",
    [
        ("alpha: missing assets: A013, A014, A015, A016, A017 (+2 more)", lambda: problem([RiskTerm(aversion=1.0)], alpha=AlphaSignal(values={f"A{str(k).zfill(3)}": 0.01 for k in range(13)}))),
        ("alpha: unknown asset 'ZZZ'", lambda: problem([RiskTerm(aversion=1.0)], alpha=AlphaSignal(values={"A000": 0.01, "A001": 0.01, "ZZZ": 0.01}))),
    ],
)
def test_A9_validation_alpha_problem(msg, make_problem):
    """Problem-level alpha validation messages."""
    with pytest.raises(ValidationError, match=re.escape(msg)):
        make_problem()


def test_A10_lax_and_zero():
    """Lax float parsing and missing='zero'."""
    sig = AlphaSignal(values={"A000": "0.1"})
    assert sig.values["A000"] == 0.1

    partial_alpha = {f"A{str(k).zfill(3)}": 0.01 for k in range(13)}
    sig_zero = AlphaSignal(values=partial_alpha, missing="zero")
    p = problem([RiskTerm(aversion=1.0)], alpha=sig_zero)
    from opoise import compile_problem

    ctx = compile_problem(p).context
    assert np.all(ctx.alpha[13:] == 0.0)

    sig_empty = AlphaSignal(values={}, missing="zero")
    p_empty = problem([RiskTerm(aversion=1.0)], alpha=sig_empty)
    assert p_empty.alpha is not None


def test_A11_schema_without_alpha():
    """Problem without alpha: 'alpha' not in dumps, round-trip byte-identical."""
    p = problem([RiskTerm(aversion=1.0)])
    dump = p.model_dump()
    assert "alpha" not in dump

    r = solve(problem([RiskTerm(aversion=1.0)], [Budget(name="budget")]))
    diag_dump = r.diagnostics.model_dump()
    assert "alpha" not in diag_dump

    json_str = p.model_dump_json()
    p2 = Problem.model_validate_json(json_str)
    assert p2.model_dump_json() == json_str


def test_A12_schema_with_alpha():
    """Problem with alpha: schema keys, objective dump, workspace round-trip."""
    p = problem([AlphaTerm(), RiskTerm(aversion=1.0)], alpha=SIG)
    dump = p.model_dump(mode="json")
    assert sorted(dump["alpha"].keys()) == ["missing", "uncertainty", "values"]

    sig_no_unc = AlphaSignal(values=as_dict(ALPHA))
    p_no_unc = problem([AlphaTerm(), RiskTerm(aversion=1.0)], alpha=sig_no_unc)
    dump_no_unc = p_no_unc.model_dump(mode="json")
    assert sorted(dump_no_unc["alpha"].keys()) == ["missing", "values"]

    obj_dump = p.model_dump(mode="json")["objective"]
    assert obj_dump[0] == {"type": "alpha", "scale": 1.0, "active": False}

    import json
    import tempfile
    from pathlib import Path

    from opoise import load_workspace, save_workspace

    with tempfile.TemporaryDirectory() as tmp:
        path_json = Path(tmp) / "ws.json"
        save_workspace(p, path_json)
        with open(path_json) as f:
            raw = json.load(f)
        assert raw["schema_version"] == 2
        p_loaded = load_workspace(path_json)
        assert p_loaded.model_dump(mode="json") == p.model_dump(mode="json")

        path_yaml = Path(tmp) / "ws.yaml"
        save_workspace(p, path_yaml)
        p_loaded_yaml = load_workspace(path_yaml)
        assert p_loaded_yaml.model_dump(mode="json") == p.model_dump(mode="json")

    p_validated = Problem.model_validate(p.model_dump(mode="json"))
    assert isinstance(p_validated.objective[0], AlphaTerm)


def test_A13_duals():
    """Duals with alpha objective: TE cap binding, dual matches FD."""
    from opoise import RiskCap

    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03),
        ],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert abs(r.objective_value - 0.049163716660) < 1e-9
    te_row = row(r, "te")
    assert te_row.binding
    assert abs(te_row.dual - (-0.3160468593)) < 1e-6

    budget_row = row(r, "budget")
    assert abs(budget_row.dual - 0.0867821974) < 1e-6

    p_plus = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03 + 1e-5),
        ],
        alpha=SIG,
    )
    p_minus = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03 - 1e-5),
        ],
        alpha=SIG,
    )
    r_plus = solve(p_plus)
    r_minus = solve(p_minus)
    fd_dual = (r_plus.objective_value - r_minus.objective_value) / (2e-5)
    assert abs(fd_dual - te_row.dual) < 1e-5


def test_A14_soft_te():
    """Soft TE: exact penalty rule holds."""
    from opoise import RiskCap, SoftSpec

    p_hard = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03),
        ],
        alpha=SIG,
    )
    r_hard = solve(p_hard)
    dual_te = row(r_hard, "te").dual

    p_soft_high = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03, soft=SoftSpec(penalty=2 * abs(dual_te))),
        ],
        alpha=SIG,
    )
    r_soft_high = solve(p_soft_high)
    assert r_soft_high.diagnostics.relaxed == []
    te_row_high = row(r_soft_high, "te")
    assert te_row_high.violation <= 1e-8
    assert np.max(np.abs(weights(r_hard) - weights(r_soft_high))) < 1e-6

    p_soft_low = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03, soft=SoftSpec(penalty=0.5 * abs(dual_te))),
        ],
        alpha=SIG,
    )
    r_soft_low = solve(p_soft_low)
    assert r_soft_low.diagnostics.relaxed == ["te"]
    te_row_low = row(r_soft_low, "te")
    assert abs(te_row_low.violation - 0.03639) < 1e-4
    assert abs(r_soft_low.diagnostics.penalty - 0.005750) < 1e-5


def test_A15_hierarchy():
    """Hierarchy: beta_min priority 1, TE priority 2."""
    from opoise import BetaBounds, RiskCap

    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            BetaBounds(name="beta_min", lower=1.3, priority=1),
            RiskCap(name="te", active=True, limit=0.01, priority=2),
        ],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.hierarchy.relaxed
    assert r.hierarchy.solves == 4
    w = weights(r)
    expected_obj = -ALPHA @ w + LAM * w @ SIGMA @ w
    assert abs(r.objective_value - 0.1336708122) < 1e-8
    assert abs(r.objective_value - expected_obj) < 1e-9


@pytest.mark.parametrize("mode,expected_obj", [("drop", 0.0395034708), ("nearest", 0.0379667301), ("resolve", 0.0379661606)])
def test_A16_post_trade(mode, expected_obj):
    """Post-trade filter with alpha objective."""
    from opoise import PostTrade

    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0)],
        alpha=SIG,
        initial_holdings=DATA.benchmark,
        settings=SolverSettings(solver_options=TIGHT, post_trade=PostTrade(min_trade=0.01, mode=mode)),
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.post_trade is not None
    assert r.post_trade.status == "optimal"
    assert len(r.post_trade.fixed) == 2
    assert abs(r.post_trade.objective_before - 0.0379365436) < 1e-8
    assert abs(r.post_trade.objective_after - expected_obj) < 1e-8
    w_after = np.array([r.post_trade.weights[i] for i in IDS])
    expected_obj_check = -ALPHA @ w_after + LAM * w_after @ SIGMA @ w_after
    assert abs(r.post_trade.objective_after - expected_obj_check) < 1e-9
    assert abs(r.post_trade.diagnostics.alpha.expected_return - (ALPHA @ w_after)) < 1e-12


def test_A17_sca():
    """SCA: GroupRiskShareCap with alpha objective."""
    from opoise import GroupRiskShareCap

    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.2}),
        ],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.sca.converged
    assert r.sca.iterations == 6
    assert r.sca.shares["share"]["S0"] <= 0.2 + 1e-6
    assert r.diagnostics.alpha is not None


def test_A18_iis():
    """IIS: infeasible with beta_min too high."""
    from opoise import BetaBounds

    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            BetaBounds(name="beta_min", lower=5.0),
        ],
        alpha=SIG,
        settings=SolverSettings(solver_options=TIGHT, diagnose_infeasibility=True),
    )
    r = solve(p)
    assert r.status == "infeasible"
    assert r.infeasibility is not None
    assert r.infeasibility.conflict_set == ["budget", "long_only", "beta_min"]
    assert r.infeasibility.solves == 4


def test_A19_provider():
    """AlphaProvider protocol."""
    from opoise import AlphaProvider

    class GoodProvider:
        def alpha(self, asset_ids, as_of):
            from opoise import AlphaSignal

            return AlphaSignal(values={i: 0.0 for i in asset_ids})

    class BadProvider:
        pass

    assert isinstance(GoodProvider(), AlphaProvider)
    assert not isinstance(BadProvider(), AlphaProvider)


def test_A20_project_term():
    """Project term with requires_alpha=True."""
    from typing import ClassVar, Literal

    from opoise import register_objective, unregister_objective
    from opoise.objectives.alpha import CATEGORY
    from opoise.objectives.base import ObjectiveBase

    @register_objective
    class HalfAlpha(ObjectiveBase):
        category = CATEGORY
        requires_alpha: ClassVar[bool] = True
        type: Literal["half_alpha"] = "half_alpha"

        def build(self, ctx):
            return -0.5 * (ctx.alpha @ ctx.w)

    try:
        with pytest.raises(ValidationError, match=re.escape("objective term 0 (half_alpha) requires problem.alpha")):
            problem([HalfAlpha(), RiskTerm(aversion=LAM)])

        p2 = problem([HalfAlpha(), RiskTerm(aversion=LAM)], alpha=SIG)
        r = solve(p2)
        assert r.status == "optimal"
        w = weights(r)
        expected = np.linalg.solve(4 * LAM * SIGMA, ALPHA)
        assert np.max(np.abs(w - expected)) < 1e-6
    finally:
        unregister_objective("half_alpha", missing_ok=True)
