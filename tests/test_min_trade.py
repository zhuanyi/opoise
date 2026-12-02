"""Acceptance tests for MinTradeSize and TradeCount (WP13c)."""
import itertools

import numpy as np
import pytest
from helpers import TIGHT
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    AssetCost,
    Bounds,
    Budget,
    Cardinality,
    MinHolding,
    MinTradeSize,
    MipSettings,
    PostTrade,
    Problem,
    RiskTerm,
    SoftSpec,
    SolverNotAvailableError,
    SolverSettings,
    TradeCount,
    TransactionCostModel,
    TransactionCostTerm,
    cost_report,
    solve,
    synthetic_data,
)

SMALL = synthetic_data(8, 2, 3, seed=1)
S_IDS = SMALL.universe.ids()
ALPHA8 = np.array([0.01 * (k % 4) - 0.01 for k in range(8)])
W0 = np.full(8, 1.0 / 8)
EXACT = MipSettings(gap=0.0)
HEUR = MipSettings(method="heuristic")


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


# ---- C1: MinTradeSize [O5] ----
def test_c1_min_trade_size():
    p = small([MinTradeSize(name="mt", size=0.05)], initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062595651314, abs=1e-7)
    w = weights(r)
    t = w - W0
    # Trade signs: (-, -, +, +, -, -, +, +)
    expected_signs = [-1, -1, 1, 1, -1, -1, 1, 1]
    for i, s in enumerate(expected_signs):
        if s < 0:
            assert t[i] < -1e-7, f"A{i:03d} should be sold"
        else:
            assert t[i] > 1e-7, f"A{i:03d} should be bought"
    # A001 = 0.075, A002 = 0.175
    assert w[1] == pytest.approx(0.075, abs=1e-7)
    assert w[2] == pytest.approx(0.175, abs=1e-7)
    # Every |t| >= 0.05 - 1e-7 or t == 0
    for i in range(8):
        assert abs(t[i]) < 1e-6 or abs(t[i]) >= 0.05 - 1e-7


# ---- C2: TradeCount [O6] ----
def test_c2_trade_count():
    p = small([TradeCount(name="tc", upper=2)], initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.066343159023, abs=1e-7)
    assert r.mip is not None
    assert sorted(r.mip.traded) == sorted(["A004", "A006"])
    # Row tc: value 2, binding, dual None
    tc_rows = [rr for rr in r.diagnostics.constraints if rr.row == "tc"]
    assert len(tc_rows) == 1
    tc = tc_rows[0]
    assert tc.value == pytest.approx(2.0, abs=1e-9)
    assert tc.binding
    assert tc.dual is None


# ---- C3: MIP vs WP9 ----
def test_c3_mip_vs_wp9():
    costs = TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003))
    # Exact: MinTradeSize in the solve
    p_exact = small(
        [MinTradeSize(name="mt", size=0.05)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    p_exact = p_exact.model_copy(update={"transaction_costs": costs})
    p_exact = p_exact.model_copy(update={
        "objective": [AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
    })
    r_exact = solve(p_exact)
    # Post-trade: WP9 filter
    p_wp9 = small(
        [],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    p_wp9 = p_wp9.model_copy(update={"transaction_costs": costs})
    p_wp9 = p_wp9.model_copy(update={
        "objective": [AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
        "settings": SolverSettings(
            solver="CLARABEL", solver_options=TIGHT, mip=EXACT,
            post_trade=PostTrade(min_trade=0.05, mode="resolve"),
        ),
    })
    r_wp9 = solve(p_wp9)
    # Exact objective <= post-trade objective
    assert r_exact.objective_value <= r_wp9.post_trade.objective_after + 1e-9
    # No exact trade in (1e-6, 0.05 - 1e-7)
    w_exact = weights(r_exact)
    t_exact = w_exact - W0
    for i in range(8):
        at = abs(t_exact[i])
        assert at < 1e-6 or at >= 0.05 - 1e-7


# ---- C4: per_asset exemption ----
def test_c4_per_asset_exemption():
    p = small(
        [MinTradeSize(name="mt", size=0.05, per_asset={"A004": 0.0})],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    t = w - W0
    # Every trade except A004's is 0 or >= 0.05 - 1e-7
    for i in range(8):
        if S_IDS[i] == "A004":
            continue
        at = abs(t[i])
        assert at < 1e-6 or at >= 0.05 - 1e-7


# ---- C5: new buys enumeration ----
def test_c5_new_buys_enumeration():
    p = small([MinTradeSize(name="mt", size=0.25)], upper=0.6)
    r = solve(p)
    # Enumerate supports of size 1-4 with [0.25, 0.6]
    best = np.inf
    for size in range(1, 5):
        for support in itertools.combinations(range(8), size):
            per_asset = {}
            for i in range(8):
                if i in support:
                    per_asset[S_IDS[i]] = (0.25, 0.6)
                else:
                    per_asset[S_IDS[i]] = (0.0, 0.0)
            try:
                sub = pinned(p, per_asset)
            except Exception:  # noqa: BLE001, S112
                continue
            if sub.status in ("optimal", "optimal_inaccurate") and sub.objective_value < best:
                best = sub.objective_value
    assert r.objective_value == pytest.approx(best, abs=1e-7)


# ---- C6: V8 validation ----
def test_c6_post_trade_with_min_trade_size():
    p = small(
        [MinTradeSize(name="mt", size=0.05)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    data = p.model_dump(mode="python")
    data["settings"] = SolverSettings(
        solver="CLARABEL", solver_options=TIGHT, mip=EXACT,
        post_trade=PostTrade(min_trade=0.01, mode="resolve"),
    )
    with pytest.raises(ValidationError, match="settings.post_trade cannot be combined with a min_trade_size constraint"):
        Problem.model_validate(data)


# ---- C7: validation (4 items) ----
@pytest.mark.parametrize("make", [
    lambda: MinTradeSize(name="mt", size=0),
    lambda: TradeCount(name="tc", upper=-1),
    lambda: TradeCount(name="tc", upper=1.5),
    lambda: MinTradeSize(name="mt", size=0.05, priority=1),
], ids=["size_0", "upper_neg", "upper_float", "priority"])
def test_c7_validation(make):
    with pytest.raises(ValidationError):
        make()


# ---- C8: soft TradeCount ----
def test_c8_soft_trade_count():
    p_c2 = small([TradeCount(name="tc", upper=2)], initial_holdings=dict(zip(S_IDS, W0)))
    r_c2 = solve(p_c2)
    p_soft = small(
        [TradeCount(name="tc", upper=2, soft=SoftSpec(penalty=1.0))],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r_soft = solve(p_soft)
    # Same weights as C2 (penalty is high enough that the constraint is not relaxed)
    w_c2 = weights(r_c2)
    w_soft = weights(r_soft)
    assert np.allclose(w_c2, w_soft, atol=1e-7)
    assert r_soft.diagnostics.relaxed == []


# ---- C9: costs with impact ----
def test_c9_costs_with_impact():
    costs = TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003, impact=0.02))
    p = small(
        [MinTradeSize(name="mt", size=0.05)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    p = p.model_copy(update={"transaction_costs": costs})
    p = p.model_copy(update={
        "objective": [AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
    })
    r = solve(p)
    assert r.status == "optimal"
    cr = cost_report(p, r.weights)
    assert r.diagnostics.costs.total == pytest.approx(cr.total, abs=1e-12)


# ---- C10: schema (2 items) ----
def test_c10_dump():
    mt = MinTradeSize(name="mt", size=0.0025)
    assert mt.model_dump(mode="json") == {"name": "mt", "type": "min_trade_size", "size": 0.0025}
    tc = TradeCount(name="tc", upper=40)
    assert tc.model_dump(mode="json") == {"name": "tc", "type": "trade_count", "upper": 40}


def test_c10_dispatch():
    p = small([MinTradeSize(name="mt", size=0.05)], initial_holdings=dict(zip(S_IDS, W0)))
    data = p.model_dump(mode="python")
    loaded = Problem.model_validate(data)
    assert isinstance(loaded.constraints[-1], MinTradeSize)
    p2 = small([TradeCount(name="tc", upper=2)], initial_holdings=dict(zip(S_IDS, W0)))
    data2 = p2.model_dump(mode="python")
    loaded2 = Problem.model_validate(data2)
    assert isinstance(loaded2.constraints[-1], TradeCount)


# ---- Review-fix round 1 tests (test_rf1_*) ----

def test_rf1_a_largest_min_trade_wins():
    """Two MinTradeSize constraints: the largest size wins for every asset."""
    p = small(
        [MinTradeSize(name="mt1", size=0.05), MinTradeSize(name="mt2", size=0.08)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    t = w - W0
    # Every non-zero trade >= 0.08 - 1e-7 (largest wins)
    for i in range(8):
        at = abs(t[i])
        assert at < 1e-6 or at >= 0.08 - 1e-7, f"trade {i} = {t[i]:.6f}"
    # Reverse order: same result
    p2 = small(
        [MinTradeSize(name="mt2", size=0.08), MinTradeSize(name="mt1", size=0.05)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r2 = solve(p2)
    assert r2.objective_value == pytest.approx(r.objective_value, abs=1e-9)


def test_rf1_b_polish_pin_conflict():
    """An asset with w0 = 5e-7 ends unheld and untraded: no exception, status optimal."""
    # Test the _build_polish_bounds function directly with the problematic scenario
    from opoise.mip import _build_polish_bounds
    # Construct a problem where one asset has a tiny initial holding
    w0_tiny = dict(zip(S_IDS, W0))
    w0_tiny["A000"] = 5e-7  # Below PATTERN_TOL
    p = small(
        [MinHolding(name="mh", size=0.01), MinTradeSize(name="mt", size=0.05)],
        initial_holdings=w0_tiny,
    )
    # Construct weights where A000 is at 0 (unheld and untraded from w0=5e-7)
    weights_vec = np.zeros(8)
    weights_vec[0] = 0.0  # A000: w=0, w0=5e-7, so |w|=0 < PATTERN_TOL (unheld), |w-w0|=5e-7 < PATTERN_TOL (untraded)
    weights_vec[1] = 0.2
    weights_vec[2] = 0.2
    weights_vec[3] = 0.2
    weights_vec[4] = 0.2
    weights_vec[5] = 0.0
    weights_vec[6] = 0.0
    weights_vec[7] = 0.0
    # This should not raise
    per_asset = _build_polish_bounds(p, weights_vec)
    # A000 should be pinned to w0 = 5e-7
    assert per_asset["A000"].lower == pytest.approx(5e-7, abs=1e-12)
    assert per_asset["A000"].upper == pytest.approx(5e-7, abs=1e-12)
    # Also solve the full problem
    r = solve(p)
    assert r.status == "optimal"


def test_rf1_c_unbounded_exempt_asset():
    """MinTradeSize with per_asset={asset: 0.0} on an unbounded asset solves optimal."""
    # 6-asset problem with A005 unbounded
    data6 = synthetic_data(6, 2, 3, seed=2)
    ids6 = data6.universe.ids()
    w0_6 = dict(zip(ids6, [1/6] * 6))
    # A005 has no upper bound
    p = Problem(
        universe=data6.universe,
        risk_model=data6.risk_model,
        alpha=AlphaSignal(values={i: 0.01 for i in ids6}),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="bounds", per_asset={aid: Bounds(lower=0, upper=0.6) for aid in ids6[:5]}),
            MinTradeSize(name="mt", size=0.05, per_asset={"A005": 0.0}),
        ],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
        initial_holdings=w0_6,
    )
    r = solve(p)
    assert r.status == "optimal"

    # MinHolding exemption on unbounded asset
    p2 = Problem(
        universe=data6.universe,
        risk_model=data6.risk_model,
        alpha=AlphaSignal(values={i: 0.01 for i in ids6}),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="bounds", per_asset={aid: Bounds(lower=0, upper=0.6) for aid in ids6[:5]}),
            MinHolding(name="mh", size=0.01, per_asset={"A005": 0.0}),
        ],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
        initial_holdings=w0_6,
    )
    r2 = solve(p2)
    assert r2.status == "optimal"

    # Cardinality exclude on unbounded asset
    p3 = Problem(
        universe=data6.universe,
        risk_model=data6.risk_model,
        alpha=AlphaSignal(values={i: 0.01 for i in ids6}),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="bounds", per_asset={aid: Bounds(lower=0, upper=0.6) for aid in ids6[:5]}),
            Cardinality(name="card", upper=3, exclude=["A005"]),
        ],
        settings=SolverSettings(solver="CLARABEL", solver_options=TIGHT, mip=EXACT),
        initial_holdings=w0_6,
    )
    r3 = solve(p3)
    assert r3.status == "optimal"


def test_rf1_d_negative_per_asset_validation():
    """Negative per_asset on MinTradeSize and MinHolding raises pydantic.ValidationError."""
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        MinTradeSize(name="mt", size=0.05, per_asset={"A000": -1.0})
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        MinHolding(name="mh", size=0.01, per_asset={"A000": -1.0})


def test_rf1_e_prioritised_trade_count():
    """Prioritised TradeCount: r.mip is not None and solver is SCIP."""
    p = small(
        [TradeCount(name="tc", upper=2, priority=1)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    r = solve(p)
    assert r.mip is not None
    assert r.mip.solver == "SCIP"


def test_rf1_f_c7_priority_match_and_c1_mip():
    """C7 priority case: add match= with V5 message. C1: assert r.mip is not None."""
    # C7 priority case with match
    with pytest.raises(ValidationError, match="constraint 'mt' of type 'min_trade_size' cannot be soft or prioritised"):
        MinTradeSize(name="mt", size=0.05, priority=1)
    # C1: assert r.mip is not None
    p = small([MinTradeSize(name="mt", size=0.05)], initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.mip is not None


def test_rf2_polish_conflict_message():
    """A held+sold asset whose MinHolding exceeds the sold bound produces a conflict.

    Setup: asset A000 has w0≈0.054, MinHolding size=0.10, MinTradeSize size=0.01.
    The weights vector has w_A000 = 0.02 (held, |w| > PATTERN_TOL; traded/sold,
    |w - w0| = 0.034 > PATTERN_TOL). The held pin sets lo=0.10; the traded/sold
    pin sets hi=w0-s=0.044. lo > hi → _PolishConflict.
    """
    from opoise.mip import _build_polish_bounds, _PolishConflict

    # Build w0 with A000 = 0.05
    w0_dict = dict(zip(S_IDS, W0))
    w0_dict["A000"] = 0.05
    # Renormalize so budget still sums to 1
    total = sum(w0_dict.values())
    w0_dict = {k: v / total for k, v in w0_dict.items()}

    p = small(
        [MinHolding(name="mh", size=0.10), MinTradeSize(name="mt", size=0.01)],
        initial_holdings=w0_dict,
    )

    # Construct weights where A000 is held and sold
    weights_vec = np.array([w0_dict[i] for i in S_IDS])
    # Set A000 to 0.02: held (|0.02| > 1e-6), sold (|0.02 - 0.054| = 0.034 > 1e-6)
    weights_vec[0] = 0.02

    # Direct test: _build_polish_bounds raises _PolishConflict
    with pytest.raises(_PolishConflict) as exc_info:
        _build_polish_bounds(p, weights_vec)
    assert exc_info.value.asset_id == "A000"

    # Verify test_rf1_b still passes: the tolerance-window case polishes normally
    # (no conflict message). Re-run the rf1_b scenario.
    w0_tiny = dict(zip(S_IDS, W0))
    w0_tiny["A000"] = 5e-7  # Below PATTERN_TOL
    p_rf1b = small(
        [MinHolding(name="mh", size=0.01), MinTradeSize(name="mt", size=0.05)],
        initial_holdings=w0_tiny,
    )
    r_rf1b = solve(p_rf1b)
    assert r_rf1b.status == "optimal"
    # The tolerance-window case should polish normally (no conflict message)
    assert "polish skipped" not in (r_rf1b.message or "")


def test_rf2_exact_min_trade_no_rows():
    """MinTradeSize produces no diagnostics rows in exact or heuristic mode.

    Spec §3.2: MinTradeSize produces no report rows. The exact path and the
    heuristic path must both have no diagnostics row whose constraint == "mt".
    """
    # Exact mode (skip if SCIP absent)
    try:
        p_exact = small(
            [MinTradeSize(name="mt", size=0.04)],
            initial_holdings=dict(zip(S_IDS, W0)),
            mip=EXACT,
        )
        r_exact = solve(p_exact)
        assert r_exact.status == "optimal"
        mt_rows_exact = [
            rr for rr in r_exact.diagnostics.constraints
            if rr.constraint == "mt"
        ]
        assert len(mt_rows_exact) == 0, (
            f"exact mode has {len(mt_rows_exact)} mt rows, expected 0"
        )
    except SolverNotAvailableError:
        pass  # SCIP not available

    # Heuristic mode
    p_heur = small(
        [MinTradeSize(name="mt", size=0.04)],
        initial_holdings=dict(zip(S_IDS, W0)),
        mip=HEUR,
    )
    r_heur = solve(p_heur)
    assert r_heur.status in ("optimal", "optimal_inaccurate")
    mt_rows_heur = [
        rr for rr in r_heur.diagnostics.constraints
        if rr.constraint == "mt"
    ]
    assert len(mt_rows_heur) == 0, (
        f"heuristic mode has {len(mt_rows_heur)} mt rows, expected 0"
    )
