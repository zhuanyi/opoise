"""Tests for AlphaUncertaintyTerm (robust alpha)."""
import re

import numpy as np
import pytest
from helpers import BENCH, IDS, SIGMA, TIGHT, as_dict, problem
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    AlphaUncertaintyTerm,
    AssetBounds,
    BetaBounds,
    Budget,
    EpoTerm,
    GroupRiskShareCap,
    Problem,
    RiskCap,
    RiskTerm,
    SolverCapabilityError,
    SolverSettings,
    compile_problem,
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


@pytest.mark.parametrize("k", [0.02, 0.05, 0.1])
def test_robust_diagonal_benchmark_equivalence(k):
    """R1: robust with omega=diagonal, anchor=benchmark matches EPO closed form."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=k, omega="diagonal", anchor="benchmark")],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    rho = k / np.linalg.norm(np.sqrt(V) * (w - BENCH))
    t = rho / (rho + 2 * LAM)
    expected = np.linalg.solve(shrunk(t), (1 - t) * ALPHA / (2 * LAM) + t * V * BENCH)
    np.testing.assert_allclose(w, expected, atol=1e-5)


@pytest.mark.parametrize("k", [0.02, 0.05, 0.1])
def test_robust_constrained_matches_epo(k):
    """R2: constrained robust matches constrained EPO at the implied theta*."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=k, omega="diagonal", anchor="benchmark")],
        [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0)],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    rho = k / np.linalg.norm(np.sqrt(V) * (w - BENCH))
    t = rho / (rho + 2 * LAM)
    p_epo = problem(
        [EpoTerm(aversion=LAM, shrinkage=t, anchor="benchmark")],
        [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0)],
        alpha=SIG,
    )
    r_epo = solve(p_epo)
    np.testing.assert_allclose(weights(r_epo), w, atol=1e-5)


def test_robust_dead_zone_above():
    """R3 (case 1): kappa = 1.1*kstar, TIGHT → w ≈ benchmark."""
    kstar = np.linalg.norm((ALPHA - 2 * LAM * SIGMA @ BENCH) / np.sqrt(V))
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=1.1 * kstar, omega="diagonal", anchor="benchmark")],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert np.max(np.abs(weights(r) - BENCH)) < 1e-6


def test_robust_dead_zone_far_above():
    """R3 (case 2): kappa = 2.0*kstar, TIGHT → w ≈ benchmark."""
    kstar = np.linalg.norm((ALPHA - 2 * LAM * SIGMA @ BENCH) / np.sqrt(V))
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=2.0 * kstar, omega="diagonal", anchor="benchmark")],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert np.max(np.abs(weights(r) - BENCH)) < 1e-6


def test_robust_dead_zone_below():
    """R3 (case 3): kappa = 0.5*kstar, default settings → away from benchmark."""
    kstar = np.linalg.norm((ALPHA - 2 * LAM * SIGMA @ BENCH) / np.sqrt(V))
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.5 * kstar, omega="diagonal", anchor="benchmark")],
        alpha=SIG,
        settings=SolverSettings(),
    )
    r = solve(p)
    assert r.status == "optimal"
    assert np.max(np.abs(weights(r) - BENCH)) == pytest.approx(0.06128, abs=1e-4)


@pytest.mark.parametrize("k_mult,expected_mult", [(0.25, 0.75), (0.5, 0.5), (1.2, 0.0)])
def test_robust_risk_omega(k_mult, expected_mult):
    """R4: omega=risk, anchor none, unconstrained closed form."""
    s0 = np.sqrt(ALPHA @ np.linalg.solve(SIGMA, ALPHA))
    k = k_mult * s0
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=k, omega="risk")],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    mvo = np.linalg.solve(SIGMA, ALPHA)
    expected = max(0.0, 1.0 - k / s0) / (2 * LAM) * mvo
    np.testing.assert_allclose(weights(r), expected, atol=1e-6)


def test_robust_signal_omega():
    """R5: omega=signal, kappa=0.5, anchor none, TIGHT → KKT and objective."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.5, omega="signal")],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    sd_w = np.linalg.norm(SD * w)
    residual = 2 * LAM * SIGMA @ w - ALPHA + 0.5 * SD**2 * w / sd_w
    assert np.max(np.abs(residual)) < 1e-6
    obj_expected = -ALPHA @ w + LAM * w @ SIGMA @ w + 0.5 * sd_w
    assert r.objective_value == pytest.approx(obj_expected, abs=1e-9)
    assert r.objective_value == pytest.approx(-0.007448232559521, abs=1e-9)
    assert 0.5 * r.diagnostics.alpha.uncertainty == pytest.approx(0.000957990876, abs=1e-9)


def test_robust_osqp_refused():
    """R6: OSQP with a robust term raises SolverCapabilityError."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.1, omega="diagonal")],
        [Budget(name="budget")],
        alpha=SIG,
        settings=SolverSettings(solver="OSQP"),
    )
    msg = (
        "OSQP solves QPs only; this problem has cone rows "
        "(risk_cap, group_risk_cap, or a transaction_cost_cap with market impact) "
        "or a cone objective term (alpha_uncertainty, risk_std, or transaction_cost with impact_power 1.5); "
        "use CLARABEL, SCS or MOSEK"
    )
    with pytest.raises(SolverCapabilityError, match=re.escape(msg)):
        solve(p)


def test_robust_class():
    """R7: robust problem is DCP but not QP; without robust it is QP."""
    p_robust = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.1, omega="diagonal")],
        alpha=SIG,
    )
    compiled = compile_problem(p_robust)
    assert compiled.cvx.is_dcp()
    assert not compiled.cvx.is_qp()
    p_no_robust = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM)],
        alpha=SIG,
    )
    compiled2 = compile_problem(p_no_robust)
    assert compiled2.cvx.is_qp()


def test_robust_omega_signal_requires_uncertainty():
    """R8 (case 1): omega=signal without uncertainty → error."""
    sig_no_unc = AlphaSignal(values=as_dict(ALPHA))
    msg = (
        "objective term 2 (alpha_uncertainty) omega 'signal' requires alpha.uncertainty; "
        'use omega="diagonal" or "risk" if the signal has no standard errors'
    )
    with pytest.raises(ValidationError, match=re.escape(msg)):
        problem(
            [AlphaTerm(), RiskTerm(aversion=LAM),
             AlphaUncertaintyTerm(kappa=0.1, omega="signal")],
            alpha=sig_no_unc,
        )


def test_robust_kappa_positive():
    """R8 (case 2): kappa=0 → error."""
    with pytest.raises(ValidationError, match=re.escape("Input should be greater than 0")):
        AlphaUncertaintyTerm(kappa=0.0)


def test_robust_omega_valid():
    """R8 (case 3): omega='full' → error."""
    with pytest.raises(ValidationError, match=re.escape("Input should be 'signal', 'diagonal' or 'risk'")):
        AlphaUncertaintyTerm(kappa=0.1, omega="full")


def test_robust_anchor_benchmark_requires_benchmark():
    """R8 (case 4): anchor=benchmark without benchmark → error."""
    msg = "objective term 0 (alpha_uncertainty) anchor 'benchmark' requires a benchmark"
    with pytest.raises(ValidationError, match=re.escape(msg)):
        problem(
            [AlphaUncertaintyTerm(kappa=0.1, omega="diagonal", anchor="benchmark"),
             AlphaTerm(), RiskTerm(aversion=LAM)],
            alpha=SIG,
            benchmark=None,
        )


def test_robust_requires_alpha():
    """R8 (case 5): robust term without alpha → error."""
    msg = "objective term 0 (alpha_uncertainty) requires problem.alpha"
    with pytest.raises(ValidationError, match=re.escape(msg)):
        problem(
            [AlphaUncertaintyTerm(kappa=0.1, omega="diagonal")],
        )


def test_robust_sca():
    """R9: SCA + robust converges."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.05, omega="signal")],
        [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
         GroupRiskShareCap(name="share", attribute="sector", caps={"S0": 0.2})],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.sca.converged
    assert r.sca.iterations == 6


def test_robust_iis():
    """R10: IIS with a robust term."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.05, omega="signal")],
        [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
         BetaBounds(name="beta_min", lower=5.0)],
        alpha=SIG,
        settings=SolverSettings(solver_options=TIGHT, diagnose_infeasibility=True),
    )
    r = solve(p)
    assert r.status == "infeasible"
    assert r.infeasibility.conflict_set == ["budget", "long_only", "beta_min"]
    assert r.infeasibility.solves == 4


def test_robust_scale():
    """R11: scale test with n=2000."""
    from opoise import synthetic_data
    data = synthetic_data(n_assets=2000, n_factors=40, n_sectors=10, seed=1)
    ids = [a.id for a in data.universe.assets]
    alpha_vals = {ids[k]: 0.01 * (k % 7 - 3) for k in range(2000)}
    unc_vals = {ids[k]: 0.005 + 0.0025 * (k % 3) for k in range(2000)}
    sig = AlphaSignal(values=alpha_vals, uncertainty=unc_vals)
    p = Problem(
        universe=data.universe, risk_model=data.risk_model,
        objective=[AlphaTerm(), RiskTerm(aversion=LAM),
                   AlphaUncertaintyTerm(kappa=1.0, omega="signal")],
        constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                     RiskCap(name="te", active=True, limit=0.03)],
        benchmark=data.benchmark, alpha=sig,
    )
    r = solve(p)
    assert r.status == "optimal"


def test_robust_dispatch_and_dump():
    """R12: dispatch and dump."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         {"type": "alpha_uncertainty", "kappa": 0.5, "omega": "signal"}],
        alpha=SIG,
    )
    assert isinstance(p.objective[2], AlphaUncertaintyTerm)
    dump = p.objective[2].model_dump(mode="json")
    assert dump == {"type": "alpha_uncertainty", "kappa": 0.5, "omega": "signal", "anchor": "none"}


def test_robust_signal_benchmark():
    """R13: omega=signal, anchor=benchmark, TIGHT → KKT and active_uncertainty."""
    p = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.5, omega="signal", anchor="benchmark")],
        alpha=SIG,
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    sd_wb = np.linalg.norm(SD * (w - BENCH))
    residual = 2 * LAM * SIGMA @ w - ALPHA + 0.5 * SD**2 * (w - BENCH) / sd_wb
    assert np.max(np.abs(residual)) < 1e-6
    assert r.diagnostics.alpha.active_uncertainty == pytest.approx(0.003067759442, abs=1e-9)


def test_robust_default_omega_is_diagonal():
    """R14 (WP11d): AlphaUncertaintyTerm default omega is 'diagonal'."""
    t = AlphaUncertaintyTerm(kappa=0.1)
    assert t.omega == "diagonal"


def test_robust_default_omega_bare_alpha_solves():
    """R14 (WP11d): default omega works on a bare alpha (no uncertainty) and matches explicit."""
    sig_bare = AlphaSignal(values=as_dict(ALPHA))
    p_default = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.1)],
        alpha=sig_bare,
    )
    r = solve(p_default)
    assert r.status == "optimal"
    p_explicit = problem(
        [AlphaTerm(), RiskTerm(aversion=LAM),
         AlphaUncertaintyTerm(kappa=0.1, omega="diagonal")],
        alpha=sig_bare,
    )
    r_explicit = solve(p_explicit)
    assert r_explicit.status == "optimal"
    np.testing.assert_allclose(weights(r), weights(r_explicit), atol=1e-8)


def test_robust_omega_signal_error_message_has_hint():
    """R14 (WP11d): omega='signal' error message hints at diagonal/risk alternatives."""
    sig_no_unc = AlphaSignal(values=as_dict(ALPHA))
    msg = (
        "objective term 2 (alpha_uncertainty) omega 'signal' requires alpha.uncertainty; "
        'use omega="diagonal" or "risk" if the signal has no standard errors'
    )
    with pytest.raises(ValidationError, match=re.escape(msg)):
        problem(
            [AlphaTerm(), RiskTerm(aversion=LAM),
             AlphaUncertaintyTerm(kappa=0.1, omega="signal")],
            alpha=sig_no_unc,
        )
