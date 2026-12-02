"""Acceptance tests for RoundLots and lot_size (WP13d)."""
import numpy as np
import pytest
from helpers import TIGHT
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    Bounds,
    Budget,
    Cardinality,
    MinTradeSize,
    MipSettings,
    Problem,
    RiskTerm,
    RoundLots,
    SoftSpec,
    SolverSettings,
    lot_size,
    solve,
    synthetic_data,
)

SMALL = synthetic_data(8, 2, 3, seed=1)
S_IDS = SMALL.universe.ids()
ALPHA8 = np.array([0.01 * (k % 4) - 0.01 for k in range(8)])
W0 = np.full(8, 1.0 / 8)
EXACT = MipSettings(gap=0.0)


def small(constraints, alpha_scale=1.0, lower=0.0, upper=0.6, mip=EXACT, solver="CLARABEL", **kw):
    """The 8-asset oracle problem of probe_oracle.py: -a'w + 2 w'Sigma w, budget 1, lower <= w <= upper."""
    return Problem(universe=SMALL.universe, risk_model=SMALL.risk_model,
                   alpha=AlphaSignal(values={i: float(alpha_scale * a) for i, a in zip(S_IDS, ALPHA8)}),
                   objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                   constraints=[Budget(name="budget"), AssetBounds(name="bounds", lower=lower, upper=upper), *constraints],
                   settings=SolverSettings(solver=solver, solver_options=TIGHT if solver == "CLARABEL" else {}, mip=mip),
                   **kw)


def weights(result):
    return np.array([result.weights[i] for i in S_IDS])


def pinned(problem, per_asset):
    """The continuous problem with per-asset bounds pinned (the in-test enumeration oracle)."""
    extra = AssetBounds(name="pin", per_asset={i: Bounds(lower=lo, upper=hi) for i, (lo, hi) in per_asset.items()})
    kept = [c for c in problem.constraints if not getattr(c, "requires_integer", False)]
    return solve(problem.model_copy(update={"constraints": kept + [extra]}))


# ---- D1: RoundLots lot=0.125 [O8] ----
def test_d1_round_lots_uniform():
    p = small([RoundLots(name="lots", lot=0.125)], upper=0.5,
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.064592129741, abs=1e-9)
    w = weights(r)
    t = w - W0
    # k = (w - W0) / 0.125 = [-1, 0, 0, 0, -1, 0, 1, 1]
    expected_k = [-1, 0, 0, 0, -1, 0, 1, 1]
    for i, k_expected in enumerate(expected_k):
        k_actual = t[i] / 0.125
        assert k_actual == pytest.approx(k_expected, abs=1e-9), f"A{i:03d} k={k_actual}"


# ---- D2: RoundLots per_asset [O9] ----
def test_d2_round_lots_per_asset():
    per_asset = {S_IDS[i]: 0.04 for i in range(4)}
    p = small([RoundLots(name="lots", per_asset=per_asset)],
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062617437853, abs=1e-7)
    w = weights(r)
    t = w - W0
    # k on A000-A003 = [-2, -1, 1, 1]
    expected_k = [-2, -1, 1, 1]
    for i, k_expected in enumerate(expected_k):
        k_actual = t[i] / 0.04
        assert k_actual == pytest.approx(k_expected, abs=1e-9), f"A{i:03d} k={k_actual}"


# ---- D3: RoundLots allow_close=False [O12] ----
def test_d3_round_lots_no_close():
    p = small(
        [RoundLots(name="lots", per_asset={"A000": 0.05, "A004": 0.05}, allow_close=False)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062658942609, abs=1e-7)
    w = weights(r)
    # A000 and A004 at 0.025 ±1e-9
    assert w[0] == pytest.approx(0.025, abs=1e-9)
    assert w[4] == pytest.approx(0.025, abs=1e-9)


# ---- D4: RoundLots allow_close=True [O12] ----
def test_d4_round_lots_close_out():
    p = small(
        [RoundLots(name="lots", per_asset={"A000": 0.05, "A004": 0.05}, allow_close=True)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062616551249, abs=1e-7)
    w = weights(r)
    # A000 at 0.025, A004 at 0
    assert w[0] == pytest.approx(0.025, abs=1e-9)
    assert w[4] == pytest.approx(0.0, abs=1e-9)


# ---- D5: lot_size ----
def test_d5_lot_size_value():
    assert lot_size(100, 50.0, 1e6) == pytest.approx(0.005)


def test_d5_lot_size_error():
    with pytest.raises(ValueError, match="lot_size: shares must be positive"):
        lot_size(0, 50.0, 1e6)


# ---- D6: validation (3 items) ----
def test_d6_validation_lot_zero():
    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        RoundLots(name="lots", lot=0)


def test_d6_validation_unknown_asset():
    with pytest.raises(ValidationError, match="constraint 'lots': unknown asset 'ZZZ'"):
        small([RoundLots(name="lots", per_asset={"ZZZ": 0.01})])


def test_d6_validation_soft():
    with pytest.raises(ValidationError, match="cannot be soft or prioritised"):
        RoundLots(name="lots", lot=0.01, soft=SoftSpec(penalty=1.0))


# ---- D7: lots + MinTradeSize ----
def test_d7_lots_with_min_trade():
    per_asset_lots = {S_IDS[i]: 0.04 for i in range(4)}
    p = small(
        [RoundLots(name="lots", per_asset=per_asset_lots),
         MinTradeSize(name="mt", size=0.05)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    t = w - W0
    # For lotted assets (A000-A003): every traded one has |t| >= 0.05 - 1e-7 and t/0.04 integral
    for i in range(4):
        ti = t[i]
        if abs(ti) > 1e-6:
            assert abs(ti) >= 0.05 - 1e-7, f"A{i:03d} |t|={abs(ti)}"
            k = ti / 0.04
            assert k == pytest.approx(round(k), abs=1e-9), f"A{i:03d} k={k}"


# ---- D8: close-out needed [X2] ----
def test_d8_strict_close_infeasible():
    """With allow_close=False, W0=1/8 and lot=0.03: no position is a whole number of lots → infeasible."""
    p = small(
        [RoundLots(name="lots", lot=0.03, allow_close=False),
         Cardinality(name="card", upper=4)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "infeasible"
    assert r.infeasibility is not None
    assert sorted(r.infeasibility.conflict_set) == sorted(["bounds", "card", "lots"])
    assert r.infeasibility.solves == 4


def test_d8_close_out_feasible():
    """With allow_close=True: optimal, held A006 and A007, k=10 and 15."""
    p = small(
        [RoundLots(name="lots", lot=0.03, allow_close=True),
         Cardinality(name="card", upper=4)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "optimal"
    assert sorted(r.mip.held) == sorted(["A006", "A007"])
    w = weights(r)
    t = w - W0
    # k for A006 = 10, A007 = 15
    assert t[6] / 0.03 == pytest.approx(10, abs=1e-9)
    assert t[7] / 0.03 == pytest.approx(15, abs=1e-9)


# ---- RF1a: w0 outside bounds → k box widened to include 0 (item 2) ----
def test_rf1_k_box_widened():
    """w0 = 0.125 on A000 with bounds [0, 0.1] (outside), lot 0.3 on A000, allow_close=True."""
    from opoise import TradeBounds
    holdings = dict(zip(S_IDS, W0))
    holdings["A000"] = 0.125  # w0 outside [0, 0.1]
    p = small(
        [RoundLots(name="lots", per_asset={"A000": 0.3}, allow_close=True),
         TradeBounds(name="tb", per_asset={"A000": Bounds(lower=-0.125, upper=-0.025)})],
        initial_holdings=holdings,
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    # A000 closed (w0=0.125 outside [0,0.1] → must sell all)
    assert w[0] == pytest.approx(0.0, abs=1e-9)


# ---- RF1b: spurious polish conflict on untraded lotted asset (item 3) ----
def test_rf1_polish_no_spurious_conflict():
    """A held lotted asset with |w - w0| = 5e-7 (untraded) must not raise _PolishConflict."""
    from opoise.mip import _build_polish_bounds
    # Build a problem with a RoundLots on A000
    p = small(
        [RoundLots(name="lots", per_asset={"A000": 0.05})],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    # Construct weights where A000 is "held" but untraded (|w - w0| < PATTERN_TOL)
    w_vec = np.array(W0, dtype=float)
    w_vec[0] = W0[0] + 5e-7  # |w - w0| = 5e-7 < PATTERN_TOL (1e-6) → untraded
    # Should NOT raise _PolishConflict
    per_asset = _build_polish_bounds(p, w_vec)
    assert "A000" in per_asset


# ---- RF1c: two RoundLots on same asset → ValidationError (item 4) ----
def test_rf1_duplicate_round_lots():
    with pytest.raises(ValidationError, match="more than one round_lots constraint"):
        small([
            RoundLots(name="lots1", per_asset={"A000": 0.05}),
            RoundLots(name="lots2", per_asset={"A000": 0.03}),
        ])
