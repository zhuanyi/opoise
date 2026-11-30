"""Transaction cost objective term.

The COST category holds objective terms that charge the cost of moving from
the initial holdings to a new portfolio. The built-in term is
TransactionCostTerm, which adds scale * cost(w - w0) to the objective.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import Field

from ..registry import Category, register_category
from .base import OBJECTIVES, ObjectiveBase

if TYPE_CHECKING:
    import cvxpy as cp

    from ..context import CompileContext

CATEGORY = register_category(Category("COST", "Transaction cost terms of the objective.", "objective"))


@OBJECTIVES.register
class TransactionCostTerm(ObjectiveBase):
    """Charge the transaction cost of the trades w - w0.

    The term adds scale * sum_i cost_i(w_i - w0_i) to the objective, where
    cost_i(t) = buy_i * max(t, 0) + sell_i * max(-t, 0). The cost is convex
    piecewise linear (LP epigraph); with a risk term the problem is a QP.

    The scale amortises the one-off cost against the per-horizon alpha and
    risk: for an annual alpha and an expected holding period of h years,
    scale = 1/h. Default 1.0 charges the full cost against one horizon.

    Attributes
    ----------
    type : str
        The type tag "transaction_cost".
    scale : float
        Amortisation factor; typical 1-4 for annual alpha and a 3-12 month
        holding period.

    Examples
    --------
    >>> from opoise import (Problem, RiskTerm, TransactionCostTerm,
    ...                     TransactionCostModel, AssetCost, synthetic_data)
    >>> data = synthetic_data()
    >>> costs = TransactionCostModel(default=AssetCost(buy=0.001, sell=0.002))
    >>> p = Problem(universe=data.universe, risk_model=data.risk_model,
    ...             objective=[RiskTerm(aversion=1.0), TransactionCostTerm()],
    ...             transaction_costs=costs)
    """

    category: ClassVar[Category] = CATEGORY
    requires_transaction_costs: ClassVar[bool] = True

    type: Literal["transaction_cost"] = "transaction_cost"
    scale: float = Field(default=1.0, gt=0)

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the cost expression for a compilation context.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Convex expression scale * cost(w - w0).
        """
        return self.scale * ctx.transaction_cost()


__all__ = ["CATEGORY", "TransactionCostTerm"]
