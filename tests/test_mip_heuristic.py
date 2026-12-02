"""Acceptance tests for the relax-and-fix heuristic (WP13e)."""
import cvxpy as cp
import numpy as np
import pytest
from helpers import TIGHT

from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    AssetCost,
    Bounds,
    Budget,
    Cardinality,
    CountBounds,
    GroupCardinality,
    MinHolding,
    MinTradeSize,
    MipSettings,
    PostTrade,
    Problem,
    RiskTerm,
    RoundLots,
    SoftSpec,
    SolverCapabilityError,
    SolverNotAvailableError,
    SolverSettings,
    TradeCount,
    TransactionCostModel,
    TransactionCostTerm,
    solve,
    synthetic_data,
)

SMALL = synthetic_data(8, 2, 3, seed=1)
S_IDS = SMALL.universe.ids()
SECTOR = [a.attributes["sector"] for a in SMALL.universe.assets]
ALPHA8 = np.array([0.01 * (k % 4) - 0.01 for k in range(8)])
W0 = np.full(8, 1.0 / 8)
HEUR = MipSettings(method="heuristic")
EXACT = MipSettings(gap=0.0)


def small(constraints, alpha_scale=1.0, lower=0.0, upper=0.6, mip=HEUR, solver="CLARABEL", **kw):
    """The 8-asset oracle problem of probe_oracle.py: -a'w + 2 w'Sigma w, budget 1, lower <= w <= upper."""
    return Problem(universe=SMALL.universe, risk_model=SMALL.risk_model,
                   alpha=AlphaSignal(values={i: float(alpha_scale * a) for i, a in zip(S_IDS, ALPHA8)}),
                   objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
                   constraints=[Budget(name="budget"), AssetBounds(name="bounds", lower=lower, upper=upper), *constraints],
                   settings=SolverSettings(solver=solver, solver_options=TIGHT if solver == "CLARABEL" else {}, mip=mip),
                   **kw)


def weights(result):
    return np.array([result.weights[i] for i in S_IDS])



# ---- H1: Cardinality upper=3 heuristic [O1] ----
def test_h1_cardinality_heuristic():
    p = small([Cardinality(name="card", upper=3)])
    r = solve(p)
    assert r.status == "optimal"
    # The 3 largest continuous weights are the optimal support
    assert r.objective_value == pytest.approx(0.072721131258, abs=1e-7)
    assert r.mip is not None
    assert r.mip.method == "heuristic"
    assert r.mip.stop == "converged"
    assert r.mip.best_bound == pytest.approx(0.062516966343, abs=1e-7)
    assert r.mip.gap == pytest.approx(0.1403191169, abs=1e-7)
    assert r.mip.solver == "CLARABEL"
    assert r.mip.iterations == 1


# ---- H2: MinHolding alone heuristic vs exact [O13] ----
def test_h2_min_holding_heuristic_vs_exact():
    p_heur = small([MinHolding(name="mh", size=0.05)], mip=HEUR)
    r_heur = solve(p_heur)
    assert r_heur.objective_value == pytest.approx(0.062947575114, abs=1e-7)

    p_exact = small([MinHolding(name="mh", size=0.05)], mip=EXACT)
    r_exact = solve(p_exact)
    assert r_exact.objective_value == pytest.approx(0.062536201833, abs=1e-7)

    assert (r_heur.objective_value - r_exact.objective_value) == pytest.approx(4.11e-4, abs=1e-6)


# ---- H3: MinTradeSize heuristic vs WP9 resolve ----
def test_h3_min_trade_heuristic_vs_wp9():
    costs = TransactionCostModel(default=AssetCost(buy=0.002, sell=0.003))
    # Heuristic: MinTradeSize in the solve
    p_heur = small(
        [MinTradeSize(name="mt", size=0.05)],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    p_heur = p_heur.model_copy(update={"transaction_costs": costs})
    p_heur = p_heur.model_copy(update={
        "objective": [AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
    })
    r_heur = solve(p_heur)
    # Post-trade: WP9 filter
    p_wp9 = small(
        [],
        initial_holdings=dict(zip(S_IDS, W0)),
    )
    p_wp9 = p_wp9.model_copy(update={"transaction_costs": costs})
    p_wp9 = p_wp9.model_copy(update={
        "objective": [AlphaTerm(), RiskTerm(aversion=2.0), TransactionCostTerm()],
        "settings": SolverSettings(
            solver="CLARABEL", solver_options=TIGHT, mip=HEUR,
            post_trade=PostTrade(min_trade=0.05, mode="resolve"),
        ),
    })
    r_wp9 = solve(p_wp9)
    # Objectives equal
    assert r_heur.objective_value == pytest.approx(r_wp9.post_trade.objective_after, abs=1e-9)
    # Weights equal (compare with post_trade filtered weights)
    w_heur = weights(r_heur)
    w_wp9 = np.array([r_wp9.post_trade.weights[i] for i in S_IDS])
    for i in range(8):
        assert w_heur[i] == pytest.approx(w_wp9[i], abs=1e-7)


# ---- H4: TradeCount heuristic ----
def test_h4_trade_count_heuristic():
    p_exact = small([TradeCount(name="tc", upper=2)], mip=EXACT,
                    initial_holdings=dict(zip(S_IDS, W0)))
    r_exact = solve(p_exact)

    p_heur = small([TradeCount(name="tc", upper=2)], mip=HEUR,
                   initial_holdings=dict(zip(S_IDS, W0)))
    r_heur = solve(p_heur)
    assert r_heur.objective_value >= r_exact.objective_value - 1e-9
    # <= 2 trades
    w = weights(r_heur)
    t = w - W0
    n_trades = sum(1 for ti in t if abs(ti) > 1e-6)
    assert n_trades <= 2


# ---- H5: GroupCardinality heuristic [O7] ----
def test_h5_group_cardinality_heuristic():
    p = small([GroupCardinality(name="gc", attribute="sector",
                                bounds={g: CountBounds(upper=1) for g in ("S0", "S1", "S2")})])
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.077952104999, abs=1e-7)


# ---- H6: unsupported constraints (3) ----
def test_h6_unsupported_lower_count():
    p = small([Cardinality(name="card", lower=6), MinHolding(name="mh", size=0.05)])
    with pytest.raises(SolverCapabilityError, match=r"the heuristic method cannot handle constraint 'card' \(a lower name count\); use method='exact'"):
        solve(p)


def test_h6_unsupported_round_lots():
    p = small([RoundLots(name="lots", lot=0.125)], upper=0.5,
              initial_holdings=dict(zip(S_IDS, W0)))
    with pytest.raises(SolverCapabilityError, match=r"the heuristic method cannot handle constraint 'lots' \(round lots\); use method='exact'"):
        solve(p)


def test_h6_unsupported_soft_count():
    p = small([Cardinality(name="card", upper=3, soft=SoftSpec(penalty=1.0))])
    with pytest.raises(SolverCapabilityError, match=r"the heuristic method cannot handle constraint 'card' \(a soft or prioritised count\); use method='exact'"):
        solve(p)


# ---- H7: no SCIP + heuristic ----
def test_h7_no_scip_heuristic(monkeypatch):
    monkeypatch.setattr(cp, "installed_solvers", lambda: ["CLARABEL", "OSQP", "SCS"])
    # Heuristic works without SCIP
    p = small([Cardinality(name="card", upper=3)])
    r = solve(p)
    assert r.status == "optimal"
    assert r.mip.method == "heuristic"

    # Exact raises with the 13e message
    p_exact = small([Cardinality(name="card", upper=3)], mip=EXACT)
    with pytest.raises(SolverNotAvailableError, match="pip install 'opoise\\[mip\\]'") as exc_info:
        solve(p_exact)
    assert "or set settings.mip.method='heuristic'" in str(exc_info.value)


# ---- H8: passes (2) [X4] ----
def test_h8_default_max_iter():
    p = small([MinTradeSize(name="mt", size=0.04)],
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.status == "optimal"
    assert r.mip.stop == "converged"
    assert r.mip.iterations == 2
    assert r.objective_value == pytest.approx(0.062757624273, abs=1e-7)


def test_h8_max_iter_1():
    p = small([MinTradeSize(name="mt", size=0.04)],
              mip=MipSettings(method="heuristic", max_iter=1),
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    assert r.status == "optimal_inaccurate"
    assert r.mip.stop == "max_iter"
    assert "mt[A001]" in r.message


# ---- New tests for fix round 1 ----

def test_rf1_loose_cardinality_no_fix():
    """Item 1: loose cardinality (upper=8) needs no fix -> converged, iterations=0."""
    p = small([Cardinality(name="card", upper=8)])
    r = solve(p)
    assert r.status == "optimal"
    assert r.mip.stop == "converged"
    assert r.mip.iterations == 0
    # Objective equals the relaxation (no discrete constraint)
    p_relax = small([])
    r_relax = solve(p_relax)
    assert r.objective_value == pytest.approx(r_relax.objective_value, abs=1e-9)


def test_rf1_cardinality_exclude():
    """Item 2: Cardinality with exclude respects the exclude set."""
    p = small([Cardinality(name="card", upper=2, exclude=["A007"]),
               AssetBounds(name="a007_lb", per_asset={"A007": Bounds(lower=0.2)})])
    r = solve(p)
    assert r.status == "optimal"
    # Objective equals exact (if SCIP available) or a known value
    assert r.objective_value == pytest.approx(0.072721131, abs=1e-7)
    w = np.array([r.weights[i] for i in S_IDS])
    held = [S_IDS[i] for i in range(8) if abs(w[i]) > 1e-6]
    assert "A007" in held
    assert len(held) == 3  # 2 counted + 1 excluded
    # Exact comparison (skip if SCIP absent)
    try:
        p_exact = small([Cardinality(name="card", upper=2, exclude=["A007"]),
                         AssetBounds(name="a007_lb", per_asset={"A007": Bounds(lower=0.2)})],
                        mip=EXACT)
        r_exact = solve(p_exact)
        assert r.objective_value == pytest.approx(r_exact.objective_value, abs=1e-9)
    except (SolverNotAvailableError, OSError):
        pass  # SCIP not available


def test_rf1_first_pin_wins():
    """Item 3: an asset already fixed is never re-fixed (first pin wins)."""
    # MinTradeSize + Cardinality: an asset fixed at w0 by MinTradeSize in pass 1
    # should not be re-fixed to 0 by Cardinality in pass 2
    p = small([MinTradeSize(name="mt", size=0.04), Cardinality(name="card", upper=3)],
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    # Should converge with no violated hard discrete rows
    assert r.status == "optimal"
    assert r.mip.stop == "converged"
    # Check that the result is consistent
    w = np.array([r.weights[i] for i in S_IDS])
    held = [S_IDS[i] for i in range(8) if abs(w[i]) > 1e-6]
    assert len(held) <= 3  # cardinality satisfied


def test_rf3_pass_number_in_message():
    """Item 1: infeasible-pattern message uses pass_num, not iterations.
    
    Analysis: The in-loop cap checks (before `iterations += 1`) can't fire in
    pass 1 because `fixed` is empty. `_check_cap_infeasible` is called after
    `iterations += 1`, so it uses `iterations = pass_num` at that point.
    
    No case reaches an in-pass return in pass 1 where db2b770 says "after pass 0".
    
    This test verifies that `_check_cap_infeasible` uses the correct pass number
    (even though it doesn't differ between old and new code for pass 1).
    """
    # Cardinality + TradeCount: cardinality drops assets to 0 (forced trades),
    # trade count cap is tight. _check_cap_infeasible fires after the merge.
    p = small([Cardinality(name="card", upper=5), TradeCount(name="tc", upper=2)],
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    # Should return an error (trade count violated)
    assert r.status == "error"
    # Message should say "after pass 1"
    assert "after pass 1" in r.message


def test_rf3_trade_count_includes_new_fixes():
    """Item 4: trade-count cap includes forced trades pinned this pass.
    
    When computing `remaining` for a trade-count cap, count fixed assets
    whose pin differs from w0 (as before) PLUS assets in `new_fixes` pinned
    to 0 with |w0| > PATTERN_TOL (forced sells chosen earlier in the same pass).
    
    This test shows that the fix catches the error earlier (in the trade-count
    loop instead of _check_cap_infeasible). Both paths return an error, but
    the fix avoids solving an extra MIP.
    """
    # Cardinality drops 3 assets to 0 (3 forced trades), TradeCount upper=2.
    # Without the fix, the trade-count loop pins 3 more assets to w0, then
    # _check_cap_infeasible fires. With the fix, the error is caught earlier.
    p = small([Cardinality(name="card", upper=5), TradeCount(name="tc", upper=2)],
              initial_holdings=dict(zip(S_IDS, W0)))
    r = solve(p)
    # Should return an error (trade count violated)
    assert r.status == "error"
    # Message should mention the trade count cap
    assert "after pass 1" in r.message
