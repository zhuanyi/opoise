"""Static checks for the type tag and for frozen constraint and objective models.

This file is checked by pyright, not run: its name does not match test_*.py,
so pytest does not collect it. It must report 0 errors with

    PY=$(uv run python -c 'import sys;print(sys.executable)')
    uvx pyright@1.1.414 --pythonpath "$PY" tests/typing_checks

Every line that must be an error carries a pyright ignore for the exact rule,
and reportUnnecessaryTypeIgnoreComment turns an ignore that no longer hides
an error into an error. So the file fails both when a good line stops
type-checking and when a bad line starts to.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=true
from __future__ import annotations

from typing import Literal, assert_type

from opoise import (
    Budget,
    Category,
    ConstraintBase,
    ObjectiveBase,
    Problem,
    RiskTerm,
    register_category,
    register_constraint,
    register_objective,
)
from opoise.objectives import risk as objective_risk


def base_reads(constraint: ConstraintBase, term: ObjectiveBase, problem: Problem) -> None:
    """A base-typed value has a str type tag, not Any."""
    assert_type(constraint.type, str)
    assert_type(term.type, str)
    assert_type(problem.constraints[0].type, str)
    assert_type(problem.objective[0].type, str)
    constraint.type.bit_length()  # pyright: ignore[reportAttributeAccessIssue]
    term.type.bit_length()  # pyright: ignore[reportAttributeAccessIssue]
    problem.constraints[0].type.bit_length()  # pyright: ignore[reportAttributeAccessIssue]
    problem.objective[0].type.bit_length()  # pyright: ignore[reportAttributeAccessIssue]
    _ = constraint.no_such_field  # pyright: ignore[reportAttributeAccessIssue]
    _ = term.no_such_field  # pyright: ignore[reportAttributeAccessIssue]


def built_in_reads(budget: Budget, risk: RiskTerm) -> None:
    """A concrete class keeps its Literal tag."""
    assert_type(budget.type, Literal["budget"])
    assert_type(risk.type, Literal["risk"])


def frozen(constraint: ConstraintBase, term: ObjectiveBase, budget: Budget, risk: RiskTerm) -> None:
    """Assigning a field is an error, as it is at run time."""
    constraint.name = "other"  # pyright: ignore[reportAttributeAccessIssue]
    constraint.type = "other"  # pyright: ignore[reportAttributeAccessIssue]
    term.type = "other"  # pyright: ignore[reportAttributeAccessIssue]
    budget.total = 2.0  # pyright: ignore[reportAttributeAccessIssue]
    risk.aversion = 2.0  # pyright: ignore[reportAttributeAccessIssue]


# The two classes below are the examples of docs/user-guide.md, section
# "Custom constraints and objectives", copied without change: a project class
# written as documented must type-check with no extra keyword or comment.

MY_RISK = register_category(Category("MY_RISK", "Custom risk limits.", "constraint"))


@register_constraint
class BasketCap(ConstraintBase):
    category = MY_RISK
    type: Literal["basket_cap"] = "basket_cap"
    assets: list[str]
    limit: float

    def build(self, ctx):
        import cvxpy as cp
        import numpy as np

        from opoise.rows import Row

        mask = np.zeros(ctx.n)
        for asset_id in self.assets:
            mask[ctx.index[asset_id]] = 1.0
        return Row(constraint=self.name, labels=[self.name], expr=cp.hstack([mask @ ctx.w]),
                   lower=np.array([-np.inf]), upper=np.array([float(self.limit)]))


@register_objective
class HalfRisk(ObjectiveBase):
    category = objective_risk.CATEGORY
    type: Literal["half_risk"] = "half_risk"

    def build(self, ctx):
        import cvxpy as cp

        return 0.5 * cp.sum_squares(ctx.risk_parts(ctx.w, "total"))


def project_classes(problem: Problem) -> None:
    """A documented project class keeps its own type, tag and constructor."""
    assert_type(BasketCap, type[BasketCap])
    assert_type(HalfRisk, type[HalfRisk])
    cap = BasketCap(name="cap", assets=["A"], limit=0.1)
    half = HalfRisk()
    assert_type(cap.type, Literal["basket_cap"])
    assert_type(half.type, Literal["half_risk"])
    assert_type(cap.limit, float)
    BasketCap(name="cap", assets=["A"])  # pyright: ignore[reportCallIssue]
    cap.limit = 0.2  # pyright: ignore[reportAttributeAccessIssue]
    base_reads(cap, half, problem)
