"""Typing fixes and V7 zero-lower tests."""
import cvxpy as cp
import numpy as np
import pytest
from helpers import TIGHT
from pydantic import ValidationError

from opoise import (
    AlphaSignal,
    AlphaTerm,
    AssetBounds,
    Budget,
    Cardinality,
    CountBounds,
    GroupCardinality,
    MipSettings,
    Problem,
    RiskTerm,
    SolverSettings,
    solve,
    synthetic_data,
)
from opoise.compiler import compile_problem, slack_total

SMALL = synthetic_data(8, 2, 3, seed=1)
S_IDS = SMALL.universe.ids()
ALPHA8 = np.array([0.01 * (k % 4) - 0.01 for k in range(8)])
SECTOR = [a.attributes["sector"] for a in SMALL.universe.assets]


def _problem(constraints, mip=None):
    """8-asset oracle problem."""
    settings_kw = {"solver": "CLARABEL", "solver_options": TIGHT}
    if mip is not None:
        settings_kw["mip"] = mip
    return Problem(
        universe=SMALL.universe,
        risk_model=SMALL.risk_model,
        alpha=AlphaSignal(values={i: float(a) for i, a in zip(S_IDS, ALPHA8)}),
        objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
        constraints=[
            Budget(name="budget"),
            AssetBounds(name="bounds", lower=0.0, upper=0.6),
            *constraints,
        ],
        settings=SolverSettings(**settings_kw),
    )


# ---- a: Cardinality(lower=0, upper=3) solves same as Cardinality(upper=3) ----
def test_cardinality_lower_zero_exact():
    p_zero = _problem([Cardinality(name="card", lower=0, upper=3)])
    p_none = _problem([Cardinality(name="card", upper=3)])
    r_zero = solve(p_zero)
    r_none = solve(p_none)
    assert r_zero.status == "optimal"
    assert r_none.status == "optimal"
    assert r_zero.objective_value == pytest.approx(r_none.objective_value, abs=1e-9)


# ---- b: GroupCardinality with CountBounds(lower=0) solves same as upper only ----
def test_group_cardinality_lower_zero_exact():
    sectors = list(dict.fromkeys(SECTOR))  # unique sectors in order
    bounds_upper = {s: CountBounds(upper=1) for s in sectors}
    bounds_zero = {s: CountBounds(lower=0, upper=1) for s in sectors}
    p_zero = _problem([GroupCardinality(name="gc", attribute="sector", bounds=bounds_zero)])
    p_none = _problem([GroupCardinality(name="gc", attribute="sector", bounds=bounds_upper)])
    r_zero = solve(p_zero)
    r_none = solve(p_none)
    assert r_zero.status == "optimal"
    assert r_none.status == "optimal"
    assert r_zero.objective_value == pytest.approx(r_none.objective_value, abs=1e-9)


# ---- c: heuristic accepts Cardinality(lower=0, upper=3) ----
def test_cardinality_lower_zero_heuristic():
    p_zero = _problem(
        [Cardinality(name="card", lower=0, upper=3)],
        mip=MipSettings(method="heuristic"),
    )
    p_none = _problem(
        [Cardinality(name="card", upper=3)],
        mip=MipSettings(method="heuristic"),
    )
    r_zero = solve(p_zero)
    r_none = solve(p_none)
    assert r_zero.status == "optimal"
    assert r_none.status == "optimal"
    assert r_zero.objective_value == pytest.approx(r_none.objective_value, abs=1e-9)


# ---- d: Cardinality(lower=1) without MinHolding still raises V7 ----
def test_cardinality_lower_one_still_raises():
    with pytest.raises(ValidationError, match="a lower name count needs a min_holding"):
        _problem([Cardinality(name="card", lower=1, upper=3)])


# ---- e: heuristic accepts GroupCardinality with CountBounds(lower=0) ----
def test_group_cardinality_lower_zero_heuristic():
    sectors = list(dict.fromkeys(SECTOR))
    bounds_upper = {s: CountBounds(upper=1) for s in sectors}
    bounds_zero = {s: CountBounds(lower=0, upper=1) for s in sectors}
    p_zero = _problem(
        [GroupCardinality(name="gc", attribute="sector", bounds=bounds_zero)],
        mip=MipSettings(method="heuristic"),
    )
    p_none = _problem(
        [GroupCardinality(name="gc", attribute="sector", bounds=bounds_upper)],
        mip=MipSettings(method="heuristic"),
    )
    r_zero = solve(p_zero)
    r_none = solve(p_none)
    assert r_zero.status == "optimal"
    assert r_none.status == "optimal"
    assert r_zero.objective_value == pytest.approx(r_none.objective_value, abs=1e-9)


# ---- f: slack_total with no slack names returns a cvxpy Expression ----
def test_slack_total_no_slack_is_expression():
    p = _problem([])
    compiled = compile_problem(p)
    result = slack_total(compiled, [])
    assert isinstance(result, cp.Expression)


def test_type_tag_declaration_has_no_runtime_effect():
    """The type-checking declarations add no field, base or metaclass at run time."""
    from pydantic import BaseModel

    from opoise import ConstraintBase, ObjectiveBase, registry

    for base in (ConstraintBase, ObjectiveBase):
        assert type(base) is type(BaseModel)
        assert base.__mro__ == (base, BaseModel, object)
        assert "type" not in base.model_fields
        assert "type" not in base.__annotations__
    assert list(ConstraintBase.model_fields) == ["name", "soft", "priority"]
    assert list(ObjectiveBase.model_fields) == []
    assert list(Budget.model_fields) == ["name", "soft", "priority", "type", "total"]
    assert not hasattr(registry, "_FrozenModelMeta")
    assert Budget(name="b").model_dump_json() == '{"name":"b","type":"budget","total":1.0}'
    assert RiskTerm(aversion=1.0).model_dump_json() == (
        '{"type":"risk","measure":"total","active":false,"aversion":1.0}'
    )


def test_pydantic_metaclass_is_where_the_type_checking_import_expects_it():
    """registry.py imports ModelMetaclass from a private pydantic module for type checkers only."""
    from pydantic import BaseModel
    from pydantic._internal._model_construction import ModelMetaclass

    assert ModelMetaclass is type(BaseModel)


def test_row_module_does_not_import_cvxpy_at_run_time():
    """Row.expr is annotated with a cvxpy type without importing cvxpy in opoise.rows."""
    from opoise import rows

    assert not hasattr(rows, "cp")
    assert rows.Row.__annotations__["expr"] == "cp.Expression"
