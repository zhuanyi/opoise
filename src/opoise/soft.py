"""Soft constraints: a penalty on the violation of a constraint.

A soft constraint is relaxable at a price: the compiler adds a slack to each of
its row elements and the penalty on the slack goes into the objective, so the
constraint is met whenever meeting it is cheaper than the penalty. This module
holds the penalty specification only and imports nothing but pydantic, so
importing opoise still does not import cvxpy.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SoftSpec(BaseModel):
    """Penalty that turns a constraint into a soft constraint.

    Attributes
    ----------
    penalty : float
        Objective units per unit of scaled violation; 0 means monitor only: the
        row is reported with its violation but not enforced.
    norm : {"l1", "l2"}
        "l1" charges penalty * violation / scale, "l2" charges
        penalty * (violation / scale) ** 2.
    scale : float
        The violation that counts as one unit, in the unit of the quantity the
        row bounds (weight, risk, beta, ...); must be positive.

    Raises
    ------
    pydantic.ValidationError
        If penalty is negative or not finite, norm is not "l1" or "l2", scale
        is not positive, or an unknown key is given.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    penalty: float = Field(ge=0)
    norm: Literal["l1", "l2"] = "l1"
    scale: float = Field(default=1.0, gt=0)


def penalty_value(spec: SoftSpec, violation: float) -> float:
    """Return the objective cost of one violation under a soft specification.

    Parameters
    ----------
    spec : SoftSpec
        The penalty specification of the constraint.
    violation : float
        Size of the violation of one row element, in the row's unit; 0 or more.

    Returns
    -------
    float
        penalty * violation / scale for the "l1" norm and
        penalty * (violation / scale) ** 2 for the "l2" norm.
    """
    scaled = violation / spec.scale
    return spec.penalty * (scaled if spec.norm == "l1" else scaled * scaled)
