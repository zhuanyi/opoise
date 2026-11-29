"""Tests for EpoTerm (enhanced portfolio optimisation)."""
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
    EpoTerm,
    FactorRiskModel,
    Problem,
    RiskCap,
    RiskTerm,
    SolverSettings,
    solve,
)

N = len(IDS)
ALPHA = np.array([0.01 * (k % 5 - 2) for k in range(N)])
SD = np.array([0.005 + 0.0025 * (k % 3) for k in range(N)])
SIG = AlphaSignal(values=as_dict(ALPHA), uncertainty=as_dict(SD))
V = np.diag(np.diag(SIGMA).copy())
W0 = np.full(N, 1.0 / N)
LAM = 2.0


def weights(result):
    return np.array([result.weights[i] for i in IDS])


def shrunk(theta):
    return (1 - theta) * SIGMA + theta * V


def budget_form(Q, g):
    """argmin x'Qx - g'x subject to sum(x) = 1."""
    Qi = np.linalg.inv(2 * Q)
    one = np.ones(N)
    nu = (1 - one @ Qi @ g) / (one @ Qi @ one)
    return Qi @ (g + nu * one)


@pytest.mark.parametrize("t", [0, 0.25, 0.75, 1])
def test_epo_simple(t):
    """E1: simple EPO (anchor none) matches closed form."""
    p = problem([EpoTerm(aversion=LAM, shrinkage=t)], alpha=SIG)
    r = solve(p)
    assert r.status == "optimal"
    expected = np.linalg.solve(2 * LAM * shrunk(t), ALPHA)
    np.testing.assert_allclose(weights(r), expected, atol=1e-6)


def test_epo_theta0_vs_mvo():
    """E2: theta=0 equals AlphaTerm + RiskTerm."""
    p1 = problem([EpoTerm(aversion=LAM, shrinkage=0)], alpha=SIG)
    p2 = problem([AlphaTerm(), RiskTerm(aversion=LAM)], alpha=SIG)
    r1 = solve(p1)
    r2 = solve(p2)
    np.testing.assert_allclose(weights(r1), weights(r2), atol=1e-7)


def test_epo_theta1_signal_weighted():
    """E3: theta=1, anchor none is signal-weighted portfolio."""
    p = problem([EpoTerm(aversion=LAM, shrinkage=1)], alpha=SIG)
    r = solve(p)
    v_diag = np.diag(V)
    expected = ALPHA / (2 * LAM * v_diag)
    np.testing.assert_allclose(weights(r), expected, atol=1e-6)


@pytest.mark.parametrize("anchor,a", [("benchmark", BENCH), ("initial", W0)])
@pytest.mark.parametrize("t", [0, 0.5, 0.75, 1])
def test_epo_anchored(anchor, a, t):
    """E4: anchored EPO matches closed form."""
    kwargs = {"initial_holdings": as_dict(W0)} if anchor == "initial" else {}
    p = problem([EpoTerm(aversion=LAM, shrinkage=t, anchor=anchor)], alpha=SIG, **kwargs)
    r = solve(p)
    expected = np.linalg.solve(shrunk(t), (1 - t) * ALPHA / (2 * LAM) + t * V @ a)
    np.testing.assert_allclose(weights(r), expected, atol=1e-6)


@pytest.mark.parametrize("anchor,a", [("benchmark", BENCH), ("initial", W0)])
@pytest.mark.parametrize("t", [0, 0.5, 0.75, 1])
def test_epo_anchored_with_budget(anchor, a, t):
    """E5: anchored EPO with budget matches Lagrange closed form."""
    kwargs = {"initial_holdings": as_dict(W0)} if anchor == "initial" else {}
    p = problem(
        [EpoTerm(aversion=LAM, shrinkage=t, anchor=anchor)],
        [Budget(name="budget")],
        alpha=SIG,
        **kwargs,
    )
    r = solve(p)
    g = (1 - t) * ALPHA + 2 * t * LAM * V @ a
    expected = budget_form(LAM * shrunk(t), g)
    np.testing.assert_allclose(weights(r), expected, atol=1e-6)


def test_epo_osqp():
    """E6: EPO is a QP, OSQP solves it."""
    settings = SolverSettings(
        solver="OSQP", solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000}
    )
    p = problem(
        [EpoTerm(aversion=LAM, shrinkage=0.5, anchor="benchmark")],
        [Budget(name="budget")],
        alpha=SIG,
        settings=settings,
    )
    from opoise import compile_problem

    compiled = compile_problem(p)
    assert compiled.cvx.is_qp()
    r = solve(p)
    g = 0.5 * ALPHA + 2 * 0.5 * LAM * V @ BENCH
    expected = budget_form(LAM * shrunk(0.5), g)
    np.testing.assert_allclose(weights(r), expected, atol=1e-5)


def test_epo_objective_value():
    """E7: objective value matches the formula."""
    p = problem(
        [EpoTerm(aversion=LAM, shrinkage=0.5, anchor="benchmark")],
        [Budget(name="budget")],
        alpha=SIG,
    )
    r = solve(p)
    w = weights(r)
    expected = 0.5 * (LAM * w @ SIGMA @ w - ALPHA @ w) + 0.5 * LAM * (w - BENCH) @ V @ (w - BENCH)
    assert abs(r.objective_value - 0.024518758707) < 1e-9
    assert abs(r.objective_value - expected) < 1e-9


def test_epo_risk_unchanged():
    """E8: total_risk uses Sigma, not shrunk Sigma."""
    p = problem(
        [EpoTerm(aversion=LAM, shrinkage=0.5, anchor="benchmark")],
        [Budget(name="budget")],
        alpha=SIG,
    )
    r = solve(p)
    w = weights(r)
    expected_risk = np.sqrt(w @ SIGMA @ w)
    assert abs(r.diagnostics.portfolio.total_risk - 0.159094904195) < 1e-9
    assert abs(r.diagnostics.portfolio.total_risk - expected_risk) < 1e-9


@pytest.mark.parametrize(
    "terms,alpha,kwargs,msg",
    [
        (
            lambda: [EpoTerm(aversion=LAM, shrinkage=0.5), AlphaTerm(), RiskTerm(aversion=LAM)],
            SIG,
            {},
            "objective term 0 (epo) already contains the alpha; remove the alpha term",
        ),
        (
            lambda: [EpoTerm(aversion=LAM, shrinkage=0.5, anchor="benchmark")],
            SIG,
            {"benchmark": None},
            "objective term 0 (epo) anchor 'benchmark' requires a benchmark",
        ),
        (
            lambda: [EpoTerm(aversion=LAM, shrinkage=0.5)],
            None,
            {},
            "objective term 0 (epo) requires problem.alpha",
        ),
        (
            lambda: [EpoTerm(aversion=LAM, shrinkage=1.5)],
            SIG,
            {},
            "Input should be less than or equal to 1",
        ),
        (
            lambda: [EpoTerm(aversion=LAM, shrinkage=-0.1)],
            SIG,
            {},
            "Input should be greater than or equal to 0",
        ),
        (
            lambda: [EpoTerm(aversion=0.0, shrinkage=0.5)],
            SIG,
            {},
            "Input should be greater than 0",
        ),
        (
            lambda: [EpoTerm(aversion=LAM, shrinkage=0.5, anchor="market")],
            SIG,
            {},
            "Input should be 'none', 'benchmark' or 'initial'",
        ),
    ],
)
def test_epo_validation(terms, alpha, kwargs, msg):
    """E9: validation messages."""
    with pytest.raises(ValidationError, match=re.escape(msg)):
        problem(terms(), alpha=alpha, **kwargs)


def test_epo_factor_groups():
    """E10: factor groups with EPO."""
    rm = DATA.risk_model.model_copy(update={"factor_groups": {"market": ["MARKET"], "style": ["STYLE1", "STYLE2"]}})
    rm = FactorRiskModel.model_validate(rm.model_dump())
    p = Problem(
        universe=DATA.universe,
        risk_model=rm,
        benchmark=DATA.benchmark,
        alpha=SIG,
        objective=[EpoTerm(aversion=LAM, shrinkage=0.5, anchor="benchmark")],
        constraints=[Budget(name="budget"), RiskCap(name="style", active=True, factors=["style"], limit=0.005)],
        settings=SolverSettings(solver_options=TIGHT),
    )
    r = solve(p)
    assert r.status == "optimal"
    style_row = row(r, "style")
    assert style_row.binding
    assert abs(style_row.value - 0.005) < 1e-6
    assert abs(style_row.dual - (-0.01557854)) < 1e-6


def test_epo_plus_risk_term():
    """E11: EPO + RiskTerm together."""
    p = problem([EpoTerm(aversion=LAM, shrinkage=0.5), RiskTerm(aversion=1.0)], alpha=SIG)
    r = solve(p)
    expected = np.linalg.solve(2 * (LAM * shrunk(0.5) + 1.0 * SIGMA), ALPHA)
    np.testing.assert_allclose(weights(r), expected, atol=1e-6)


def test_epo_scale():
    """E12: large-scale EPO solves quickly."""
    from opoise import synthetic_data

    data = synthetic_data(n_assets=2000, n_factors=40, n_sectors=10, seed=1)
    asset_ids = [a.id for a in data.universe.assets]
    alpha_vals = np.array([0.01 * (k % 7 - 3) for k in range(2000)])
    sig = AlphaSignal(values={asset_ids[i]: alpha_vals[i] for i in range(2000)})
    p = Problem(
        universe=data.universe,
        risk_model=data.risk_model,
        objective=[EpoTerm(aversion=LAM, shrinkage=0.75, anchor="benchmark")],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0),
            RiskCap(name="te", active=True, limit=0.03),
        ],
        alpha=sig,
        benchmark=data.benchmark,
    )
    import time

    t0 = time.time()
    r = solve(p)
    elapsed = time.time() - t0
    assert r.status == "optimal"
    assert elapsed < 30


def test_epo_dispatch():
    """E13: dict dispatch to EpoTerm."""
    p = problem(
        [{"type": "epo", "aversion": 2.0, "shrinkage": 0.75, "anchor": "initial"}],
        alpha=SIG,
        initial_holdings=as_dict(W0),
    )
    assert isinstance(p.objective[0], EpoTerm)
    dump = p.objective[0].model_dump(mode="json")
    assert dump == {
        "type": "epo",
        "aversion": 2.0,
        "shrinkage": 0.75,
        "anchor": "initial",
        "scale": 1.0,
    }
