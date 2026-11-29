"""Row labels key the report and the duals, so a compiled problem must not reuse one."""
from typing import Literal

import cvxpy as cp
import numpy as np
import pytest
from helpers import TIGHT

from opoise import (
    Asset,
    Budget,
    ConstraintBase,
    FactorRiskModel,
    OpoiseError,
    Problem,
    RiskTerm,
    SolverSettings,
    Universe,
    categories,
    compile_problem,
    constraint_types,
    register_constraint,
    solve,
    unregister_category,
    unregister_constraint,
)
from opoise.constraints import linear
from opoise.rows import Row


@pytest.fixture
def registry():
    """Undo every type and category this test registers."""
    before = set(constraint_types())
    cats = {(c.kind, c.name) for c in categories()}
    yield
    for tag in set(constraint_types()) - before:
        unregister_constraint(tag, missing_ok=True)
    for kind, name in {(c.kind, c.name) for c in categories()} - cats:
        unregister_category(name, kind)


def toy(constraints):
    universe = Universe(assets=[Asset(id="A"), Asset(id="B")])
    risk = FactorRiskModel(asset_ids=["A", "B"], factor_ids=["F"], exposures=[[0.0], [0.0]],
                           factor_covariance=[[0.01]], specific_variance=[0.04, 0.01])
    return Problem(universe=universe, risk_model=risk, objective=[RiskTerm(aversion=1.0)],
                   constraints=constraints, settings=SolverSettings(solver_options=TIGHT))


def labelled_class(tag, labels):
    class Labelled(ConstraintBase):
        category = linear.CATEGORY
        type: Literal[tag] = tag

        def build(self, ctx):
            return Row(constraint=self.name, labels=list(labels), expr=cp.hstack([ctx.w[0]] * len(labels)),
                       lower=np.full(len(labels), -np.inf), upper=np.ones(len(labels)))
    Labelled.__name__ = tag
    return register_constraint(Labelled)


def test_label_used_by_another_constraint(registry):
    cls = labelled_class("shared_label", ["g"])
    problem = toy([cls(name="first"), cls(name="second")])
    with pytest.raises(OpoiseError, match=r"constraint 'second' of type 'shared_label': row label 'g' is already used by constraint 'first'"):
        compile_problem(problem)
    with pytest.raises(OpoiseError, match="already used by constraint 'first'"):
        solve(problem)


def test_label_repeated_inside_one_row(registry):
    cls = labelled_class("twice_label", ["g", "h", "g"])
    with pytest.raises(OpoiseError, match=r"constraint 'twice' of type 'twice_label': row label 'g' appears more than once in its row"):
        compile_problem(toy([cls(name="twice")]))


def test_collision_only_counts_compiled_rows(registry):
    cls = labelled_class("shared_label", ["g"])
    problem = toy([Budget(name="budget"), cls(name="first"), cls(name="second")])
    assert [row.constraint for row in compile_problem(problem, ["budget", "first"]).rows] == ["budget", "first"]
    assert [row.constraint for row in compile_problem(problem, ["budget", "second"]).rows] == ["budget", "second"]
