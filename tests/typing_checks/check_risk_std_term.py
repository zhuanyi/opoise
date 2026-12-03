"""Static checks for the standard-deviation risk term.

This file is checked by pyright, not run: its name does not match test_*.py,
so pytest does not collect it. It must report 0 errors with

    uv run --with pyright==1.1.414 pyright tests/typing_checks src

Every line that must be an error carries a pyright ignore for the exact rule,
and reportUnnecessaryTypeIgnoreComment turns an ignore that no longer hides
an error into an error.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=true
from __future__ import annotations

from typing import Literal, assert_type

from opoise import ObjectiveBase, Problem, RiskStdTerm


def risk_std_reads(term: RiskStdTerm, base: ObjectiveBase, problem: Problem) -> None:
    """The concrete class keeps its Literal tag and typed fields; the base type does not."""
    assert_type(term.type, Literal["risk_std"])
    assert_type(term.measure, Literal["total", "factor", "specific"])
    assert_type(term.active, bool)
    assert_type(term.aversion, float)
    assert_type(term.factors, list[str] | None)
    assert_type(base.type, str)
    _ = problem.objective[0].factors  # pyright: ignore[reportAttributeAccessIssue]


def risk_std_frozen(term: RiskStdTerm) -> None:
    """Fields cannot be reassigned."""
    term.aversion = 2.0  # pyright: ignore[reportAttributeAccessIssue]
    term.type = "risk"  # pyright: ignore[reportAttributeAccessIssue]


def risk_std_construction() -> None:
    """Construction is keyword-only and checks field types."""
    RiskStdTerm(aversion=0.5, factors=["industry"], active=True)
    RiskStdTerm(aversion=0.5, weights={"factor": 1.0, "specific": 0.25})
    RiskStdTerm(aversion="high")  # pyright: ignore[reportArgumentType]
    RiskStdTerm(aversion=0.5, measure="beta")  # pyright: ignore[reportArgumentType]
