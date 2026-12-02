"""The ALPHA category: expected-return terms of the objective.

A term is a function of the weights or active weights. `AlphaTerm` and
`EpoTerm` are scaled by the problem's alpha signal; `AlphaUncertaintyTerm` by
its uncertainty or risk shape. The objective is minimised, so reward terms enter negated. Every
term is convex: ``AlphaTerm`` is affine (LP), ``EpoTerm`` is a convex quadratic
(QP), ``AlphaUncertaintyTerm`` is a second-order cone term.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
from pydantic import Field

from ..registry import Category, register_category
from .base import OBJECTIVES, ObjectiveBase

if TYPE_CHECKING:
    import cvxpy as cp

    from ..context import CompileContext

CATEGORY = register_category(Category("ALPHA", "Expected-return terms of the objective.", "objective"))
"""The category of this module."""

Anchor = Literal["none", "benchmark", "initial"]
"""Anchor point for active terms: no anchor, benchmark or initial holdings."""


def _anchor(ctx: CompileContext, anchor: str) -> np.ndarray:
    """Return the anchor weights in universe order.

    Parameters
    ----------
    ctx : CompileContext
        Compilation context of the problem.
    anchor : str
        "benchmark", "initial" or "none".

    Returns
    -------
    numpy.ndarray
        Anchor weights in universe order, zeros for "none".
    """
    if anchor == "benchmark":
        return cast(np.ndarray, ctx.b)
    if anchor == "initial":
        return ctx.w0
    return np.zeros(ctx.n)


@OBJECTIVES.register
class AlphaTerm(ObjectiveBase):
    """A linear expected-return term in the objective.

    The term is minus the scaled signal dotted with the weights or active
    weights. With a risk term it reproduces mean-variance optimisation; alone
    it is a linear program.

    Attributes
    ----------
    type : str
        Constant tag "alpha".
    scale : float
        Positive multiplier on the signal: the term is minus scale times the
        signal dotted with the weights. Default 1.0.
    active : bool
        If true, the signal is dotted with w - benchmark (active expected
        return), which requires a benchmark on the problem. Default False.

    Convexity
    ---------
    Affine (LP); with a risk term a QP.

    Examples
    --------
    >>> from opoise import AlphaSignal, AlphaTerm, Problem, RiskTerm, synthetic_data
    >>> data = synthetic_data()
    >>> sig = AlphaSignal(values={a.id: 0.01 for a in data.universe.assets})
    >>> p = Problem(universe=data.universe, risk_model=data.risk_model,
    ...             objective=[AlphaTerm(), RiskTerm(aversion=1.0)], alpha=sig)
    """

    category = CATEGORY
    requires_alpha: ClassVar[bool] = True
    type: Literal["alpha"] = "alpha"
    scale: float = Field(default=1.0, gt=0)
    active: bool = False

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the term: minus scale times the signal dotted with the weights.

        The signal is taken from the compilation context, which is None only
        when the problem has no alpha (validation refuses an alpha term
        without one). The term is affine and minimised.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Affine scalar expression.
        """
        return -self.scale * (ctx.alpha @ ctx.x(self.active))


@OBJECTIVES.register
class EpoTerm(ObjectiveBase):
    """Enhanced portfolio optimisation objective.

    Shrinks all correlations toward zero by a factor theta, then optionally
    pulls the portfolio toward an anchor. Theta is PBL's EPO shrinkage w toward
    a diagonal correlation matrix (typical values 0.5-0.9), not a Ledoit-Wolf
    covariance shrinkage intensity. With anchor "none" the objective is the
    paper's Eq. (20); with an anchor it is Eq. (18) with Lambda = lambda V.
    The objective is constructed so that Eq. (18)/(20) is its unconstrained
    minimiser. Opoise implements fixed-aversion EPO; the endogenous-gamma
    variant (PBL Eq. 21-22) is not implemented.

    The shrunk covariance is Sigma_theta = (1-theta) Sigma + theta V, where
    V = diag(Sigma). No n x n matrix is formed; the factor structure is kept.
    Only this term uses Sigma_theta; risk caps, ``RiskTerm``s, risk reports
    and duals use the risk model's Sigma unchanged.

    Attributes
    ----------
    type : str
        Constant tag "epo".
    aversion : float
        Risk aversion lambda > 0. The paper's gamma = 2 lambda (opoise has no
        one-half in the risk term).
    shrinkage : float
        Correlation shrinkage theta in [0, 1]. theta = 0 is MVO; theta = 1 is
        the anchor (or the signal-weighted portfolio when anchor is "none").
    anchor : Anchor
        Anchor point: "none" (default), "benchmark" or "initial".
    scale : float
        Positive multiplier on the signal. Default 1.0.

    Convexity
    ---------
    Convex QP for every theta in [0, 1]; OSQP accepted.

    Examples
    --------
    >>> from opoise import AlphaSignal, EpoTerm, Problem, synthetic_data
    >>> data = synthetic_data()
    >>> sig = AlphaSignal(values={a.id: 0.01 for a in data.universe.assets})
    >>> p = Problem(universe=data.universe, risk_model=data.risk_model,
    ...             objective=[EpoTerm(aversion=2.0, shrinkage=0.75)], alpha=sig)
    """

    category = CATEGORY
    requires_alpha: ClassVar[bool] = True
    type: Literal["epo"] = "epo"
    aversion: float = Field(gt=0)
    shrinkage: float = Field(ge=0, le=1)
    anchor: Anchor = "none"
    scale: float = Field(default=1.0, gt=0)

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the EPO objective in factor form.

        The objective is lambda w' Sigma_theta w - scale alpha' w when anchor
        is "none", and (1-theta)(lambda w' Sigma w - scale alpha' w) +
        theta lambda (w-a)' V (w-a) when anchor is "benchmark" or "initial".

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Convex quadratic scalar expression.
        """
        import cvxpy as cp

        lam, theta, w = self.aversion, self.shrinkage, ctx.w
        alpha = self.scale * cast(np.ndarray, ctx.alpha)
        if self.anchor == "none":
            # lam * w' Sigma_theta w - alpha' w, Sigma_theta = (1-theta) B F B' + diag(d + theta f)
            factor_var = np.sum(ctx.LtBt**2, axis=0)
            diag = np.sqrt(ctx.d + theta * factor_var)
            quad = cp.sum_squares(cp.multiply(diag, w))
            if theta < 1.0:
                quad = (1.0 - theta) * cp.sum_squares(ctx.LtBt @ w) + quad
            return lam * quad - alpha @ w
        a = _anchor(ctx, self.anchor)
        expr = theta * lam * cp.sum_squares(cp.multiply(np.sqrt(ctx.variance), w - a))
        if theta < 1.0:
            expr = (1.0 - theta) * (lam * cp.sum_squares(ctx.risk_parts(w, "total")) - alpha @ w) + expr
        return expr


@OBJECTIVES.register
class AlphaUncertaintyTerm(ObjectiveBase):
    """Robust alpha: worst-case alpha over an ellipsoidal uncertainty set.

    The term is kappa times the L2 norm of Omega^(1/2) (w - anchor), where Omega
    is the uncertainty shape. With omega="diagonal" (default), Omega = V = diag(Sigma);
    with omega="signal", Omega = diag(sigma_alpha^2) from the per-asset standard
    errors; with omega="risk", Omega = Sigma. Convex second-order cone; OSQP cannot solve it.

    Attributes
    ----------
    type : str
        Constant tag "alpha_uncertainty".
    kappa : float
        Strictly positive radius of the uncertainty set. Larger values pull the
        portfolio closer to the anchor.
    omega : str
        Uncertainty shape: "diagonal" (default), "signal" or "risk".
    anchor : Anchor
        Anchor point: "none" (default), "benchmark" or "initial".

    Convexity
    ---------
    Second-order cone; OSQP cannot solve it (use Clarabel, SCS or MOSEK).

    Examples
    --------
    >>> from opoise import AlphaSignal, AlphaUncertaintyTerm, Problem, synthetic_data
    >>> data = synthetic_data()
    >>> sig = AlphaSignal(values={a.id: 0.01 for a in data.universe.assets},
    ...                   uncertainty={a.id: 0.002 for a in data.universe.assets})
    >>> p = Problem(universe=data.universe, risk_model=data.risk_model,
    ...             objective=[AlphaUncertaintyTerm(kappa=0.5, omega="signal")], alpha=sig)
    """

    category = CATEGORY
    requires_alpha: ClassVar[bool] = True
    type: Literal["alpha_uncertainty"] = "alpha_uncertainty"
    kappa: float = Field(gt=0)
    omega: Literal["signal", "diagonal", "risk"] = "diagonal"
    anchor: Anchor = "none"

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the robust alpha penalty: kappa * norm(Omega^(1/2) x).

        The penalty is the worst-case alpha over the uncertainty set
        {mu : ||Omega^{-1/2} (mu - s)||_2 <= kappa}. The expression is a
        second-order cone term.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the problem.

        Returns
        -------
        cvxpy.Expression
            Convex SOC scalar expression.
        """
        import cvxpy as cp

        x = ctx.w - _anchor(ctx, self.anchor) if self.anchor != "none" else ctx.w
        if self.omega == "signal":
            part = cp.multiply(ctx.alpha_sd, x)
        elif self.omega == "diagonal":
            part = cp.multiply(np.sqrt(ctx.variance), x)
        else:
            part = ctx.risk_parts(x, "total")
        return self.kappa * cp.norm(part, 2)
