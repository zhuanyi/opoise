"""Transaction cost constraint.

The COST category holds constraints that limit the transaction cost of moving
from the initial holdings to a new portfolio. The built-in constraint is
TransactionCostCap, which caps the total cost at a fraction of NAV.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal

import numpy as np
from pydantic import Field

from ..registry import Category, register_category
from ..rows import Row
from .base import CONSTRAINTS, ConstraintBase

if TYPE_CHECKING:
    from ..context import CompileContext

CATEGORY = register_category(
    Category("COST", "Limits on the transaction cost of the trades.", "constraint")
)
"""The category of this module."""


@CONSTRAINTS.register
class TransactionCostCap(ConstraintBase):
    """Cap the total transaction cost of the trades w - w0.

    The constraint is sum_i cost_i(w_i - w0_i) <= limit, where cost_i(t) =
    buy_i * max(t, 0) + sell_i * max(-t, 0) for linear costs. The limit is a
    fraction of NAV (e.g. 0.002 = 20 bp). The cap uses the unscaled cost; a
    TransactionCostTerm's scale never affects it.

    Convexity: convex; an LP row for linear costs. The dual of a binding cap is the sensitivity of the
    objective to the limit (d objective / d limit, <= 0 when binding).

    With buy = sell = 1 the cap is equivalent to a Turnover constraint with
    the same limit.

    Attributes
    ----------
    type : str
        The type tag "transaction_cost_cap".
    limit : float
        Maximum total cost, fraction of NAV (0.002 = 20 bp); at least 0.
        Typical 0.0005-0.005 for a rebalance.

    Examples
    --------
    >>> from opoise import (Problem, RiskTerm, TransactionCostCap,
    ...                     TransactionCostModel, AssetCost, Budget,
    ...                     synthetic_data)
    >>> data = synthetic_data()
    >>> costs = TransactionCostModel(default=AssetCost(buy=0.001, sell=0.002))
    >>> p = Problem(universe=data.universe, risk_model=data.risk_model,
    ...             objective=[RiskTerm(aversion=1.0)],
    ...             constraints=[Budget(name="budget"),
    ...                          TransactionCostCap(name="tc", limit=0.002)],
    ...             transaction_costs=costs, initial_holdings=data.benchmark)
    """

    category: ClassVar[Category] = CATEGORY
    requires_transaction_costs: ClassVar[bool] = True

    type: Literal["transaction_cost_cap"] = "transaction_cost_cap"
    limit: float = Field(ge=0)

    def build(self, ctx: CompileContext) -> Row:
        """Build the row of a TransactionCostCap constraint.

        The row is the total transaction cost of the trades, bounded above by
        the limit. One convex scalar row, upper bound only.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        Row
            One convex scalar row bounded above by the limit.
        """
        import cvxpy as cp

        return Row(
            constraint=self.name,
            labels=[self.name],
            expr=cp.hstack([ctx.transaction_cost()]),
            lower=np.array([-np.inf]),
            upper=np.array([float(self.limit)]),
            convex=True,
        )


__all__ = ["CATEGORY", "TransactionCostCap"]
