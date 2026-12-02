"""Acceptance tests for MinHolding, Cardinality.lower, GroupCardinality (WP13b)."""
import itertools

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
    CountBounds,
    GroupCardinality,
    MinHolding,
    MipSettings,
    Problem,
    RiskTerm,
    SoftSpec,
    SolverSettings,
    solve,
    synthetic_data,
)

SMALL = synthetic_data(8, 2, 3, seed=1)
S_IDS = SMALL.universe.ids()
SECTOR = [a.attributes["sector"] for a in SMALL.universe.assets]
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


# ---- B1: Cardinality lower + MinHolding [O2] ----
def test_b1_cardinality_lower_min_holding():
    p = small([Cardinality(name="card", lower=6), MinHolding(name="mh", size=0.05)])
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062536201833, abs=1e-7)
    w = weights(r)
    # Held: all but A004
    held = [S_IDS[i] for i in range(8) if abs(w[i]) > 1e-6]
    assert "A004" not in held
    assert len(held) >= 6
    # A000 at minimum
    assert w[0] == pytest.approx(0.05, abs=1e-7)


# ---- B2: MinHolding long-only [O4] ----
def test_b2_min_holding_long_only():
    p = small([MinHolding(name="mh", size=0.1)], lower=-0.3)
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.063072759345, abs=1e-7)
    w = weights(r)
    # A001 and A005 at 0.1, A000 and A004 at 0
    assert w[1] == pytest.approx(0.1, abs=1e-6)
    assert w[5] == pytest.approx(0.1, abs=1e-6)
    assert abs(w[0]) < 1e-9
    assert abs(w[4]) < 1e-9


# ---- B3: MinHolding long-short [O4s] ----
def test_b3_min_holding_long_short():
    p = small([MinHolding(name="mh", size=0.1)], alpha_scale=5.0, lower=-0.3)
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(-0.009390072922, abs=1e-7)
    w = weights(r)
    # Pattern: (-, -, +, +, -, 0, +, +)
    assert w[1] == pytest.approx(-0.1, abs=1e-7)


# ---- B4: GroupCardinality upper per sector [O7] ----
def test_b4_group_cardinality_upper():
    p = small([GroupCardinality(name="gc", attribute="sector",
                                bounds={g: CountBounds(upper=1) for g in ("S0", "S1", "S2")})])
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.077952104999, abs=1e-7)
    w = weights(r)
    held = [S_IDS[i] for i in range(8) if abs(w[i]) > 1e-6]
    assert set(held) == {"A002", "A006", "A007"}
    # Check row gc[S0] value = 1
    gc_s0 = next(rr for rr in r.diagnostics.constraints if rr.row == "gc[S0]")
    assert gc_s0.value == 1


# ---- B5: GroupCardinality with lower + MinHolding [O11] ----
def test_b5_group_cardinality_lower_min_holding():
    p = small([
        GroupCardinality(name="gc", attribute="sector",
                         bounds={g: CountBounds(lower=1, upper=2) for g in ("S0", "S1", "S2")}),
        MinHolding(name="mh", size=0.05),
    ])
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062947575114, abs=1e-7)
    w = weights(r)
    held = [S_IDS[i] for i in range(8) if abs(w[i]) > 1e-6]
    assert set(held) == {"A001", "A002", "A003", "A005", "A006", "A007"}


# ---- B6: MinHolding with per_asset exemption ----
def test_b6_min_holding_per_asset():
    p = small([MinHolding(name="mh", size=0.1, per_asset={"A000": 0.0})])
    # Enumeration: A001-A007 in {0} ∪ [0.1, 0.6], A000 free in [0, 0.6]
    best = float("inf")
    for bits in itertools.product([0, 1], repeat=7):
        per_asset = {"A000": (0.0, 0.6)}
        for j, held in enumerate(bits):
            aid = S_IDS[j + 1]
            if held:
                per_asset[aid] = (0.1, 0.6)
            else:
                per_asset[aid] = (0.0, 0.0)
        sub = pinned(p, per_asset)
        if sub.status in ("optimal", "optimal_inaccurate") and sub.objective_value < best:
            best = sub.objective_value
    assert best < float("inf"), "enumeration found no feasible pattern"
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(best, abs=1e-7)
    # A000 may be in (0, 0.1)
    # No assertion on A000 range beyond feasibility


# ---- B7: MinHolding alone [O13] ----
def test_b7_min_holding_alone():
    p = small([MinHolding(name="mh", size=0.05)])
    r = solve(p)
    assert r.status == "optimal"
    assert r.objective_value == pytest.approx(0.062536201833, abs=1e-7)


# ---- B8: MinHolding infeasible ----
def test_b8_min_holding_infeasible():
    p = small([MinHolding(name="mh", size=0.7)], upper=0.6)
    r = solve(p)
    assert r.status == "infeasible"
    assert set(r.infeasibility.conflict_set) == {"budget", "bounds", "mh"}


# ---- B9: validation (6) ----
@pytest.mark.parametrize("case", ["a", "b", "c", "d", "e", "f"])
def test_b9_validation(case):
    if case == "a":
        # Cardinality lower without MinHolding → V7
        with pytest.raises(ValidationError, match="a lower name count needs a min_holding"):
            small([Cardinality(name="card", lower=2)])
    elif case == "b":
        # MinHolding size=0 → "greater than 0"
        with pytest.raises(ValidationError, match="greater than 0"):
            MinHolding(name="mh", size=0)
    elif case == "c":
        # per_asset negative → "greater than or equal to 0"
        with pytest.raises(ValidationError, match="greater than or equal to 0"):
            MinHolding(name="mh", size=0.05, per_asset={"A000": -0.1})
    elif case == "d":
        # MinHolding soft → V5
        with pytest.raises(ValidationError, match="cannot be soft or prioritised"):
            MinHolding(name="mh", size=0.05, soft=SoftSpec(penalty=1.0))
    elif case == "e":
        # GroupCardinality unknown group → V2
        with pytest.raises(ValidationError, match="unknown group 'S9'"):
            small([GroupCardinality(name="gc", attribute="sector", bounds={"S9": CountBounds(upper=1)})])
    elif case == "f":
        # CountBounds lower > upper
        with pytest.raises(ValidationError, match="lower > upper"):
            CountBounds(lower=3, upper=2)


# ---- B10: schema dumps ----
def test_b10_schema():
    mh = MinHolding(name="mh", size=0.005)
    d = mh.model_dump(mode="json")
    assert d == {"name": "mh", "type": "min_holding", "size": 0.005}
    gc = GroupCardinality(name="gc", attribute="sector", bounds={"S0": CountBounds(upper=1)})
    d = gc.model_dump(mode="json")
    assert d == {"name": "gc", "type": "group_cardinality", "attribute": "sector", "bounds": {"S0": {"upper": 1}}}
    # Dispatch
    mh2 = MinHolding.model_validate({"type": "min_holding", "name": "mh", "size": 0.005})
    assert isinstance(mh2, MinHolding)
    gc2 = GroupCardinality.model_validate({"type": "group_cardinality", "name": "gc",
                                            "attribute": "sector", "bounds": {"S0": {"upper": 1}}})
    assert isinstance(gc2, GroupCardinality)
    # Workspace round trip
    import tempfile
    from pathlib import Path

    from opoise import load_workspace, save_workspace
    p = small([MinHolding(name="mh", size=0.05)])
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ws.json"
        save_workspace(p, path)
        loaded = load_workspace(path)
        assert loaded.constraints[-1].name == "mh"
        assert loaded.constraints[-1].size == 0.05


# ---- B11: report ----
def test_b11_report():
    p = small([MinHolding(name="mh", size=0.05)])
    r = solve(p)
    # No row label starts with "mh"
    for rr in r.diagnostics.constraints:
        assert not rr.row.startswith("mh"), f"unexpected row {rr.row}"
    # mip.held = names with |w| > 1e-6
    w = weights(r)
    expected_held = [S_IDS[i] for i in range(8) if abs(w[i]) > 1e-6]
    assert r.mip.held == expected_held


# ---- Review-fix round 1 tests ----

# 6a: several MinHolding → max per asset
def test_rf1_several_min_holdings_max():
    """Two MinHolding constraints: _minimum_holdings returns the max size per asset."""
    from opoise.mip import _minimum_holdings

    # Order 1: 0.01 first, 0.005 second
    p1 = small([
        MinHolding(name="mh1", size=0.01),
        MinHolding(name="mh2", size=0.005),
    ])
    mh1 = _minimum_holdings(p1)
    assert mh1 is not None
    for aid in S_IDS:
        assert mh1[aid] == pytest.approx(0.01, abs=1e-12)

    # Order 2: 0.005 first, 0.01 second (last-wins bug would give 0.005)
    p2 = small([
        MinHolding(name="mh1", size=0.005),
        MinHolding(name="mh2", size=0.01),
    ])
    mh2 = _minimum_holdings(p2)
    assert mh2 is not None
    for aid in S_IDS:
        assert mh2[aid] == pytest.approx(0.01, abs=1e-12)


def test_rf1_several_min_holdings_e2e():
    """End-to-end solve: every held weight >= 0.01 - 1e-9.

    The larger MinHolding (0.01) comes FIRST so that last-wins (the old bug)
    would use 0.005 and the assertion would fail.
    """
    p = small([
        MinHolding(name="mh1", size=0.01),
        MinHolding(name="mh2", size=0.005),
    ])
    r = solve(p)
    assert r.status == "optimal"
    w = weights(r)
    for i in range(8):
        if abs(w[i]) > 1e-6:
            assert abs(w[i]) >= 0.01 - 1e-9, f"asset {S_IDS[i]} weight {w[i]} below min"


# 6b: V7 coverage with per_asset exemption
def test_rf1_v7_per_asset_exemption():
    """Cardinality(lower=...) with MinHolding per_asset=0 for one counted asset → V7."""
    with pytest.raises(ValidationError, match="a lower name count needs a min_holding"):
        small([
            Cardinality(name="card", lower=2),
            MinHolding(name="mh", size=0.05, per_asset={"A000": 0.0}),
        ])


def test_rf1_v7_excluded_asset_exempt():
    """Cardinality(lower=...) with the exempt asset in exclude → validates."""
    p = small([
        Cardinality(name="card", lower=2, exclude=["A000"]),
        MinHolding(name="mh", size=0.05, per_asset={"A000": 0.0}),
    ])
    # Should not raise
    assert p is not None


def test_rf1_v7_group_cardinality():
    """GroupCardinality with lower on a group containing an uncovered asset → V7."""
    with pytest.raises(ValidationError, match="a lower name count needs a min_holding"):
        small([
            GroupCardinality(
                name="gc", attribute="sector",
                bounds={"S0": CountBounds(lower=1, upper=2)},
            ),
            MinHolding(name="mh", size=0.05, per_asset={"A000": 0.0}),
        ])


# 6c: prioritised GroupCardinality → name[label] rows in diagnostics
def test_rf1_prioritised_group_cardinality_rows():
    """A prioritised GroupCardinality through the hierarchy path produces name[label] rows.

    upper=0 on all groups makes the MIP infeasible (no assets can be held but
    Budget requires sum=1), so the hierarchy path runs and relaxes it.
    """
    p = small([
        GroupCardinality(
            name="gc", attribute="sector", priority=1,
            bounds={g: CountBounds(upper=0) for g in ("S0", "S1", "S2")},
        ),
    ])
    r = solve(p)
    # Hierarchy relaxes the infeasible constraint
    assert r.hierarchy is not None, "expected hierarchy report for infeasible prioritised problem"
    assert r.hierarchy.relaxed, "expected hierarchy to relax the infeasible constraint"
    row_labels = [rr.row for rr in r.diagnostics.constraints]
    for label in ("S0", "S1", "S2"):
        assert f"gc[{label}]" in row_labels, f"missing gc[{label}] in {row_labels}"


# 6d: tolerance scale matches optimize.evaluate_rows
def test_rf1_discrete_reports_tolerance_scale():
    """A count row with lower=90, upper=1000, value=91 uses scale 90 (binding_tol*90), not 1000.

    With binding_tol=0.002:
      correct: tolerance = 0.002 * 90 = 0.18, |slack=1| > 0.18 → NOT binding
      old bug: tolerance = 0.002 * 1000 = 2.0, |slack=1| <= 2.0 → binding
    """
    from opoise.mip import _discrete_reports

    # Build a 100-asset problem
    big = synthetic_data(100, 10, 8, seed=42)
    big_ids = big.universe.ids()
    alpha_vals = {aid: 0.001 * (i % 5) for i, aid in enumerate(big_ids)}
    # Cardinality(lower=90, upper=1000) + MinHolding to satisfy V7
    p = Problem(
        universe=big.universe,
        risk_model=big.risk_model,
        alpha=AlphaSignal(values=alpha_vals),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="bounds", lower=0.0, upper=0.6),
            Cardinality(name="card", lower=90, upper=1000),
            MinHolding(name="mh", size=0.001),
        ],
        settings=SolverSettings(
            solver="CLARABEL",
            solver_options=TIGHT,
            mip=MipSettings(gap=0.0),
            binding_tol=0.002,
        ),
    )
    # Craft a weights vector where exactly 91 assets are held (value=91)
    w = np.zeros(100)
    w[:91] = 1.0 / 91  # 91 assets held, each with small positive weight
    # Call the helper directly
    reports = _discrete_reports(p, big_ids, w, p.settings)
    card_report = next(rr for rr in reports if rr.row == "card")
    # slack from lower = 91 - 90 = 1, bound = 90
    assert card_report.slack == pytest.approx(1.0, abs=1e-9)
    # With correct scale (90): tolerance = 0.002 * 90 = 0.18, |1| > 0.18 → NOT binding
    assert not card_report.binding, "slack=1 should not be binding with tolerance=0.18"
