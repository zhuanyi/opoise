"""The RISK category: variance and standard-deviation terms of the objective.

A term is aversion times the variance (RiskTerm) or the standard deviation
(RiskStdTerm) of the weights or active weights. Variance terms are written as
a squared norm of the risk parts; the standard-deviation term is a 2-norm.
There is no factor of one half, and every term is convex.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, model_validator

from .._risk_selection import check_risk_fields, default_risk_measure
from ..registry import Category, register_category
from .base import OBJECTIVES, ObjectiveBase

if TYPE_CHECKING:
    import cvxpy as cp

    from ..context import CompileContext

CATEGORY = register_category(Category("RISK", "Variance and standard-deviation terms of the portfolio risk.", "objective"))
"""The category of this module."""


@OBJECTIVES.register
class RiskTerm(ObjectiveBase):
    """A weighted variance term in the objective.

    Attributes
    ----------
    type : str
        Constant tag "risk".
    measure : str
        "total", "factor" or "specific" variance of the weights or active
        weights.
    active : bool
        If true, the variance is measured on w - benchmark (active risk), which
        requires a benchmark on the problem.
    aversion : float
        Positive multiplier on the variance: the term is aversion times the
        variance.
    """

    category = CATEGORY
    type: Literal["risk"] = "risk"
    measure: Literal["total", "factor", "specific"] = "total"
    active: bool = False
    aversion: float = Field(gt=0)

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the term: aversion times the squared norm of the risk parts.

        The measure picks the factor block, the specific block or both, so
        total variance is the squared norm of the stacked blocks. The term is
        convex, minimised as aversion times the variance with no factor of one
        half.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Convex scalar expression.
        """
        import cvxpy as cp

        return self.aversion * cp.sum_squares(ctx.risk_parts(ctx.x(self.active), self.measure))


@OBJECTIVES.register
class RiskStdTerm(ObjectiveBase):
    r"""A standard-deviation risk term in the objective.

    The term is ``aversion * sqrt(x' Sigma_sel x)``, where ``x`` is the
    weight vector or the active weight vector (``w - benchmark``), and
    ``Sigma_sel`` is the same selected-risk matrix as :class:`RiskCap`:
    ``a * B_S F_SS B_S' + b * D`` with ``(a, b, S)`` determined by
    ``measure``, ``factors`` and ``weights`` exactly as for ``RiskCap``.
    It expresses objectives such as expected return minus a multiple of
    volatility or of tracking error, which a :class:`RiskTerm` matches
    only at an aversion that depends on the solution.

    The term is a second-order cone term: a 2-norm of an affine map.
    Clarabel and SCS solve it; OSQP refuses it.

    Attributes
    ----------
    type : str
        Constant tag ``"risk_std"``.
    measure : str
        ``"total"``, ``"factor"`` or ``"specific"``. A term with
        ``factors`` and neither ``measure`` nor ``weights`` defaults to
        ``"factor"``; a term with ``weights`` keeps ``"total"``.
    active : bool
        If true, risk is measured on ``w - benchmark`` (tracking error),
        which requires a benchmark on the problem.
    aversion : float
        Positive multiplier on the standard deviation: the term is
        ``aversion * sigma``. In objective units per unit of risk
        (``RiskTerm.aversion`` is per unit of variance).
    factors : list of str or None
        Optional selection of factor groups or factor ids; the term then
        measures the risk of that sub-block with its own covariance
        block, not a slice of the total factor risk.
    weights : dict of str to float or None
        Optional weights on variance, ``"factor"`` and ``"specific"``
        both required and non-negative with at least one positive; the
        term measures ``sqrt(a * factor variance + b * specific variance)``
        over all factors or over the ``factors`` selection when both are
        given.

    Raises
    ------
    pydantic.ValidationError
        If ``aversion`` is not positive ("Input should be greater than 0"),
        ``aversion`` is missing ("Field required"), ``factors`` is empty
        ("List should have at least 1 item ..."), a ``factors`` value is
        not a list ("Input should be a valid list"), ``weights`` is missing
        a key ("weights: expected the keys 'factor' and 'specific'"), has a
        negative or non-finite value ("Input should be a finite number"),
        or is all zero ("weights: at least one weight must be positive"),
        a weighted term does not use measure ``"total"`` ("weights requires
        measure 'total'"), a ``weights`` key is unknown ("Input should be
        'factor' or 'specific'"), ``factors`` is used with
        ``measure="specific"`` ("factors requires measure 'factor' or
        'total'") or with a zero factor weight ("factors has no effect with
        a factor weight of 0").

    Convexity
    ---------
    Second-order cone; a norm of an affine map, convex. OSQP cannot solve
    it (use Clarabel, SCS or MOSEK).

    Examples
    --------
    >>> from opoise import AlphaTerm, RiskStdTerm
    >>> objective = [AlphaTerm(), RiskStdTerm(aversion=0.5)]
    >>> objective = [AlphaTerm(), RiskStdTerm(aversion=0.5, active=True)]
    """

    category = CATEGORY
    type: Literal["risk_std"] = "risk_std"
    measure: Literal["total", "factor", "specific"] = "total"
    active: bool = False
    aversion: float = Field(gt=0)
    factors: list[str] | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)
    weights: dict[Literal["factor", "specific"], Annotated[float, Field(ge=0)]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="before")
    @classmethod
    def _default_measure(cls, data):
        """Default ``measure`` to ``"factor"`` when ``factors`` is set without ``measure`` or ``weights``.

        Delegates to :func:`opoise._risk_selection.default_risk_measure`.
        """
        return default_risk_measure(data)

    @model_validator(mode="after")
    def _check_risk_fields(self) -> RiskStdTerm:
        """Refuse the combinations of ``measure``, ``factors`` and ``weights`` that have no meaning.

        Delegates to :func:`opoise._risk_selection.check_risk_fields`.
        """
        check_risk_fields(self.measure, self.factors, self.weights)
        return self

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the term: ``aversion * norm(selected_risk_parts, 2)``.

        The selected risk parts stack ``sqrt(a)`` times the factor parts of
        the selection and ``sqrt(b)`` times ``sqrt(d)`` times the weights,
        so the 2-norm is ``sqrt(a * factor variance + b * specific variance)``.
        Without ``factors`` and ``weights`` this reduces to the risk parts of
        the chosen measure. The term is a second-order cone term.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Convex scalar expression.
        """
        import cvxpy as cp

        parts = ctx.selected_risk_parts(ctx.x(self.active), self.measure, self.factors, self.weights)
        return self.aversion * cp.norm(parts, 2)
