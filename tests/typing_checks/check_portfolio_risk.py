"""Static checks for the portfolio risk functions and FactorRisk.

This file is checked by pyright, not run: its name does not match test_*.py,
so pytest does not collect it. It must report 0 errors with

    uv run --with pyright==1.1.414 pyright tests/typing_checks src

Every line that must be an error carries a pyright ignore for the exact rule,
and reportUnnecessaryTypeIgnoreComment turns an ignore that no longer hides
an error into an error.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=true
from __future__ import annotations

from typing import assert_type

import cvxpy as cp
import numpy as np

from opoise import (
    FactorRiskModel,
    RiskReport,
    Universe,
    portfolio_risk,
    portfolio_risk_report,
)
from opoise.compiler import CompileContext
from opoise.risk import FactorRisk


def evaluation(model: FactorRiskModel, universe: Universe, holdings: dict[str, float]) -> None:
    """Results are typed; the selection arguments take the model field values."""
    assert_type(portfolio_risk(model, holdings), float)
    assert_type(portfolio_risk(model, holdings, benchmark=holdings, measure="factor", factors=["industry"]), float)
    assert_type(portfolio_risk(model, holdings, weights={"factor": 1.0, "specific": 0.5}, universe=universe), float)
    assert_type(portfolio_risk_report(model, holdings, benchmark=holdings, universe=universe), RiskReport)


def evaluation_misuse(model: FactorRiskModel, holdings: dict[str, float]) -> None:
    """The portfolio is positional-only, everything after it keyword-only, measure a literal."""
    portfolio_risk(model, holdings, holdings)  # pyright: ignore[reportCallIssue]
    portfolio_risk(model, portfolio=holdings)  # pyright: ignore[reportCallIssue]
    portfolio_risk(model, holdings, measure="beta")  # pyright: ignore[reportArgumentType]
    portfolio_risk_report(model, holdings, measure="total")  # pyright: ignore[reportCallIssue]


def parts_backends(risk: FactorRisk, context: CompileContext, x: np.ndarray) -> None:
    """A numpy vector gives numpy parts, a cvxpy expression gives a cvxpy expression."""
    assert_type(risk.parts(x), np.ndarray)
    assert_type(risk.parts(x, "total", ["style"], {"factor": 1.0, "specific": 0.5}), np.ndarray)
    assert_type(risk.parts(context.w), cp.Expression)
    assert_type(context.risk, FactorRisk)
    assert_type(risk.report(x), RiskReport)
    assert_type(risk.sigma_times(x), np.ndarray)
