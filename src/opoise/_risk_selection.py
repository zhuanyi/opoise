"""Measure, factors and weights rules shared by `RiskCap` and `RiskStdTerm`."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Literal


def default_risk_measure(data):
    """Turn a dict with factors and no measure or weights into a factor measure.

    Parameters
    ----------
    data : dict or any
        Candidate model input. When a dict with ``factors`` set, ``weights``
        unset and no ``measure`` key, returns a copy with ``measure`` set to
        ``"factor"``; otherwise returns ``data`` unchanged.

    Returns
    -------
    dict or any
        The (possibly updated) input.
    """
    if (
        isinstance(data, dict)
        and data.get("factors") is not None
        and data.get("weights") is None
        and "measure" not in data
    ):
        return {**data, "measure": "factor"}
    return data


def check_risk_fields(
    measure: str, factors: list[str] | None, weights: Mapping[Literal["factor", "specific"], float] | None
) -> None:
    """Raise ValueError for the combinations of measure, factors and weights that have no meaning.

    Parameters
    ----------
    measure : str
        One of ``"total"``, ``"factor"`` or ``"specific"``.
    factors : list of str or None
        Optional factor / group selection.
    weights : mapping or None
        Optional ``{"factor": float, "specific": float}`` variance weights.

    Raises
    ------
    ValueError
        If the combination of ``measure``, ``factors`` and ``weights`` has no
        meaningful interpretation (unknown key, zero weights, incompatible
        measure, ...).
    """
    if weights is not None:
        if measure != "total":
            raise ValueError("weights requires measure 'total'")
        if set(weights) != {"factor", "specific"}:
            raise ValueError("weights: expected the keys 'factor' and 'specific'")
        if weights["factor"] == 0 and weights["specific"] == 0:
            raise ValueError("weights: at least one weight must be positive")
    if factors is not None:
        if measure == "specific":
            raise ValueError("factors requires measure 'factor' or 'total'")
        if weights is not None and weights["factor"] == 0:
            raise ValueError("factors has no effect with a factor weight of 0")
