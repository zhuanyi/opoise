"""Base types shared by every objective category.

Every objective term is a frozen pydantic model with a category and a constant
type tag; build() turns the model and a compilation context into a convex
cvxpy expression. The compiler minimises the sum of the terms, and the built-in
risk terms are aversion times a variance or a risk, with no factor of one half.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict

from ..registry import Category, Registry

if TYPE_CHECKING:
    import cvxpy as cp

    from ..context import CompileContext
    from ..registry import _FrozenModelMeta
else:
    _FrozenModelMeta = type(BaseModel)

_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class ObjectiveBase(BaseModel, metaclass=_FrozenModelMeta):
    """Common base of every objective term: a category and build().

    Notes
    -----
    Every subclass sets category to a registered Category, declares its type
    tag in the class body and overrides build(). The compiler minimises the sum
    of the built expressions, so every term must build a convex expression.

    The class is meant to be subclassed and never constructed directly. A type
    checker sees the type tag as a required keyword on the bare base, which
    pydantic rejects at run time (extra="forbid"), so the two disagree only
    for direct construction.
    """

    model_config = _CONFIG

    if TYPE_CHECKING:
        type: str
        """The type tag; every subclass declares it as a Literal field."""

    category: ClassVar[Category]
    """The category the class registers under; set in every subclass."""

    requires_alpha: ClassVar[bool] = False
    """True for terms that read the problem's alpha signal; such a term needs problem.alpha."""

    requires_transaction_costs: ClassVar[bool] = False
    """True for terms that read the problem's transaction cost model; such a term needs problem.transaction_costs."""

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the term's expression for a compilation context.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Convex expression the compiler adds to the objective.

        Raises
        ------
        NotImplementedError
            Always; every registered term overrides this method.
        """
        raise NotImplementedError


OBJECTIVES = Registry(ObjectiveBase, "objective")
"""The process-global registry of objective types."""
