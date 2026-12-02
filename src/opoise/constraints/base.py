"""Base types shared by every constraint category.

Every constraint is a frozen pydantic model with a name, a category and a
constant type tag; build() turns the model and a compilation context into one
row. Weights are fractions of NAV and the unit of every bound is the unit of
the quantity it bounds (a weight, a beta, a risk).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..registry import Category, Registry
from ..soft import SoftSpec

if TYPE_CHECKING:
    from ..context import CompileContext
    from ..registry import _FrozenModelMeta
    from ..rows import Row
else:
    _FrozenModelMeta = type(BaseModel)

NAME = r"^[A-Za-z0-9_.:-]{1,64}$"
"""Pattern every constraint name must match: 1-64 of A-Z a-z 0-9 _ . : -."""

_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _check_bounds(lower: float | None, upper: float | None) -> None:
    if lower is None and upper is None:
        raise ValueError("at least one of lower/upper must be set")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError(f"lower > upper ({lower} > {upper})")


class Bounds(BaseModel):
    """A lower limit, an upper limit, or both.

    Attributes
    ----------
    lower : float or None
        Lower limit; None means unbounded below.
    upper : float or None
        Upper limit; None means unbounded above.

    Raises
    ------
    pydantic.ValidationError
        If both limits are None ("at least one of lower/upper must be set")
        or if lower > upper ("lower > upper (...)").
    """

    model_config = _CONFIG

    lower: float | None = None
    upper: float | None = None

    @model_validator(mode="after")
    def _validate(self) -> Bounds:
        _check_bounds(self.lower, self.upper)
        return self


class ConstraintBase(BaseModel, metaclass=_FrozenModelMeta):
    """Common base of every constraint: a category, a name and build().

    Attributes
    ----------
    name : str
        Unique name within a problem; 1-64 characters from A-Z a-z 0-9 _ . : -.
        Row labels in the result are derived from it (name or name[key]).
    soft : SoftSpec or None
        Penalty that makes the constraint soft: its row may be violated at the
        cost the specification charges in the objective. None (the default)
        keeps the constraint hard.
    priority : int or None
        Priority level, 1 being the most important. A prioritised constraint is
        hard while the problem is feasible as stated; otherwise the levels are
        relaxed one by one, level 1 first kept as close to satisfied as
        possible. Constraints that share a value form one level. None (the
        default) means no priority. Cannot be combined with soft.

    Raises
    ------
    pydantic.ValidationError
        If both soft and priority are set ("constraint '<name>': soft and
        priority are mutually exclusive"), if priority is not an integer of 1
        or more, or if the class needs a linearisation point and sets soft or
        priority ("constraint '<name>' of type '<tag>' cannot be soft or
        prioritised").

    Notes
    -----
    Every subclass sets category to a registered Category, declares its type
    tag in the class body and overrides build(). requires_sca marks a
    constraint whose row needs a linearisation point, which sends the problem
    through the sequential approximation in opoise.sca; only
    GroupRiskShareCap is supported today.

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

    requires_sca: ClassVar[bool] = False
    """True when the constraint is solved by sequential convex approximation.

    Only GroupRiskShareCap is supported: opoise.sca linearises that type alone
    and rejects any other type that sets this flag.
    """

    requires_transaction_costs: ClassVar[bool] = False
    """True for constraints that read the problem's transaction cost model.

    Such a constraint needs ``problem.transaction_costs`` to be set.
    """

    requires_integer: ClassVar[bool] = False
    """True for constraints that need binary or integer variables.

    A problem with such a constraint is solved by a mixed-integer solver;
    the discrete pattern is then fixed and the remaining convex problem is
    re-solved by the continuous solver (polish).
    """

    relaxable: ClassVar[bool] = True
    """False for constraints whose restrictions live in the indicator rows
    and have no reportable row to relax; such a constraint cannot be soft
    or prioritised.
    """

    name: str = Field(pattern=NAME)
    soft: SoftSpec | None = Field(default=None, exclude_if=lambda value: value is None)
    priority: int | None = Field(default=None, ge=1, strict=True, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check_relaxation(self) -> ConstraintBase:
        """Refuse soft with priority, and a constraint that cannot be relaxed."""
        if self.soft is not None and self.priority is not None:
            raise ValueError(f"constraint '{self.name}': soft and priority are mutually exclusive")
        if (self.soft is not None or self.priority is not None) and type(self).requires_sca:
            tag = getattr(self, "type", type(self).__name__)
            raise ValueError(f"constraint '{self.name}' of type '{tag}' cannot be soft or prioritised")
        if (self.soft is not None or self.priority is not None) and not type(self).relaxable:
            tag = getattr(self, "type", type(self).__name__)
            raise ValueError(f"constraint '{self.name}' of type '{tag}' cannot be soft or prioritised")
        return self

    def build(self, ctx: CompileContext) -> Row:
        """Build the constraint's row for a compilation context.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        Row
            One row with the constraint's labels, expression and bounds.

        Raises
        ------
        NotImplementedError
            Always; every registered constraint overrides this method.
        """
        raise NotImplementedError


CONSTRAINTS = Registry(ConstraintBase, "constraint")
"""The process-global registry of constraint types."""
