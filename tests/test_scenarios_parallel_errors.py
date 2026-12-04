"""Regression test for WP16: pickling errors in parallel execution become error records."""
from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    Budget,
    GroupRiskCap,
    Problem,
    RiskCap,
    RiskTerm,
    SolverSettings,
    Turnover,
    run_scenarios,
    synthetic_data,
)

TIGHT = {"tol_gap_abs": 1e-9, "tol_gap_rel": 1e-9, "tol_feas": 1e-9}
DATA = synthetic_data(n_assets=12, n_factors=3, n_sectors=3, seed=3)
IDS = DATA.universe.ids()
ALPHA = AlphaSignal(values={i: 0.002 * ((k * 5) % 7 - 3) for k, i in enumerate(IDS)})
W0 = {i: 1 / 12 for i in IDS}
TURN = "constraints[turnover].limit"


def base_problem(**overrides):
    kw = {
        "universe": DATA.universe,
        "risk_model": DATA.risk_model,
        "benchmark": DATA.benchmark,
        "alpha": ALPHA,
        "initial_holdings": W0,
        "objective": [AlphaTerm(scale=1.0), RiskTerm(aversion=5.0, active=True)],
        "constraints": [
            Budget(name="budget"),
            AssetBounds(name="long_only", lower=0.0, upper=0.3),
            Turnover(name="turnover", limit=0.5),
            RiskCap(name="te", active=True, limit=0.05),
            GroupRiskCap(name="sector_cap", attribute="sector", caps={"S0": 0.3, "S1": 0.3, "S2": 0.3}),
        ],
        "settings": SolverSettings(solver_options=TIGHT),
    }
    kw.update(overrides)
    return Problem(**kw)


class UnpicklableParam:
    """Module-level class whose __reduce__ raises TypeError.
    
    When used as a scenario param value with n_jobs=2, the parent process
    attempts to pickle it for the worker queue. The pickling failure should
    be caught by the except Exception clause and become an error record.
    """
    
    def __reduce__(self):
        raise TypeError("not picklable")


def test_parallel_pickling_error_becomes_error_record():
    """Show that a pickling error in the parent becomes an error record with n_jobs=2.
    
    Before the fix: only BrokenProcessPool was caught, so TypeError escaped.
    After the fix: all Exception types are caught and become error records.
    """
    base = base_problem()
    
    # Create scenarios: one with a normal value, one with UnpicklableParam, one normal
    scenarios = [
        {TURN: 0.3},
        {TURN: UnpicklableParam()},  # This will fail to pickle
        {TURN: 0.5},
    ]
    
    # Run with n_jobs=2 to trigger parallel execution
    res = run_scenarios(base, scenarios, n_jobs=2)
    
    # All three scenarios should return records
    assert len(res) == 3
    
    # The first scenario (index 0) should succeed
    assert res[0].status == "optimal", f"Scenario 0 should be optimal, got {res[0].status}"
    
    # The second scenario (index 1) should be an error due to pickling failure
    assert res[1].status == "error", f"Scenario 1 should be error, got {res[1].status}"
    # The message should start with the exception type
    assert res[1].message.startswith("TypeError") or res[1].message.startswith("PicklingError"), \
        f"Scenario 1 message should start with TypeError or PicklingError, got: {res[1].message}"
    
    # The third scenario (index 2) should succeed
    assert res[2].status == "optimal", f"Scenario 2 should be optimal, got {res[2].status}"
