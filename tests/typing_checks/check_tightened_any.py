"""Static checks for the annotations that used to be Any.

Checked by pyright together with check_type_tag.py; see that file for the
command. Not collected by pytest.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=true
from __future__ import annotations

from typing import assert_type

import cvxpy as cp

from opoise.compiler import CompiledProblem
from opoise.constraints import CONSTRAINTS
from opoise.registry import dispatch
from opoise.rows import Row


def tightened(row: Row, compiled: CompiledProblem, raw: object) -> None:
    """Row.expr, CompiledProblem.penalty and dispatch() are no longer Any."""
    assert_type(row.expr, cp.Expression)
    assert_type(compiled.penalty, cp.Expression | float)
    assert_type(dispatch(raw, CONSTRAINTS), object)
    _ = row.expr.no_such_attribute  # pyright: ignore[reportAttributeAccessIssue]
    _ = compiled.penalty.no_such_attribute  # pyright: ignore[reportAttributeAccessIssue]
    dispatch(raw, CONSTRAINTS).append(1)  # pyright: ignore[reportAttributeAccessIssue]
