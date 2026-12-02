"""Transaction cost models: per-asset linear costs and the cost model container.

A transaction cost model describes the cost of moving from the initial holdings
to a new portfolio. Costs are fractions of NAV (return units): a linear cost of
0.001 (10 bp) on a trade of 0.05 of NAV costs 0.00005 of NAV. The model is
declarative: the engine reads it, never estimates it.

This module defines the pydantic models only (numpy and pydantic, no cvxpy).
The cvxpy cost expression is built in CompileContext.transaction_cost().
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class AssetCost(BaseModel):
    """Per-asset transaction cost coefficients.

    The cost of a trade t (scalar, positive = buy, negative = sell) is:

        cost(t) = buy * max(t, 0) + sell * max(-t, 0) + impact * |t|^p
                  + curve(|t|)

    The exponent p is set on the owning TransactionCostModel (impact_power,
    1.5 or 2.0).

    An AssetCost() with every field 0 is an explicitly free asset (cash, a
    futures overlay).

    Attributes
    ----------
    buy : float
        Cost per unit of weight bought, fraction of NAV. Typical 0.0002-0.003
        for liquid equities (half-spread + commission + buy-side fees).
    sell : float
        Cost per unit of weight sold, fraction of NAV. Add stamp duty or
        sell-side fees here. Typical 0.0002-0.003 for liquid equities.
    impact : float
        Market impact coefficient k in k * |t|^impact_power, fraction of NAV.
        Typical 0.07 for sigma = 2%/day, ADV $50m, eta = 0.8, NAV $1bn (from
        square_root_impact).
    curve : list of (float, float) or None
        Piecewise-linear cost curve as (trade size, marginal cost) points.
        Sizes are in fractions of NAV, starting at 0 and strictly increasing;
        marginal cost is per unit traded on each segment, the last applying
        up to infinity. Symmetric in buys and sells. A non-convex curve is
        accepted and replaced by its lower convex envelope for the solve,
        flagged in the report. Typical: [(0, 0.0005), (0.02, 0.002),
        (0.05, 0.006)].
    """

    model_config = _CONFIG

    buy: float = Field(default=0.0, ge=0)
    sell: float = Field(default=0.0, ge=0)
    impact: float = Field(default=0.0, ge=0)
    curve: list[tuple[float, float]] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _check(self) -> AssetCost:
        """Validate the curve field (rules C1-C4)."""
        if self.curve is not None:
            if not self.curve:
                raise ValueError("curve: needs at least one point")
            if self.curve[0][0] != 0.0:
                raise ValueError("curve: the first size must be 0")
            for (s0, _), (s1, _) in zip(self.curve, self.curve[1:]):
                if not s1 > s0:
                    raise ValueError(f"curve: sizes must increase strictly ({s0} then {s1})")
            for size, marginal in self.curve:
                if marginal < 0:
                    raise ValueError(f"curve: marginal cost at size {size} is negative")
        return self


class TransactionCostModel(BaseModel):
    """Transaction cost model covering a universe of assets.

    Each asset's cost is an AssetCost. The model can specify a default cost
    for every asset, or per-asset overrides, or both (per_asset overrides
    default). With default=None, every asset must appear in per_asset.

    Attributes
    ----------
    default : AssetCost or None
        Cost of every asset without a per_asset entry. None means every asset
        needs one.
    per_asset : dict of str to AssetCost
        Overrides keyed by asset id. An entry replaces the default for that
        asset.
    impact_power : {1.5, 2.0}
        Exponent of the market impact term. 1.5 is the square-root law
        (Grinold & Kahn, 1999, Eq. 16.4); 2.0 is the quadratic (QP)
        approximation.
    """

    model_config = _CONFIG

    default: AssetCost | None = Field(default=None, exclude_if=lambda value: value is None)
    per_asset: dict[str, AssetCost] = {}
    impact_power: Literal[1.5, 2.0] = 1.5  # pyright: ignore[reportInvalidTypeForm]  # float Literal is valid for pydantic but not in typing


def spread_commission(
    half_spread: float, commission: float = 0.0, buy_fee: float = 0.0, sell_fee: float = 0.0
) -> AssetCost:
    """Build an AssetCost from half-spread, commission and side-specific fees.

    The buy cost is half_spread + commission + buy_fee; the sell cost is
    half_spread + commission + sell_fee.

    Parameters
    ----------
    half_spread : float
        Half the bid-ask spread, fraction of NAV.
    commission : float
        Symmetric commission per unit traded, fraction of NAV.
    buy_fee : float
        Additional fee on buys only, fraction of NAV.
    sell_fee : float
        Additional fee on sells only, fraction of NAV (add stamp duty here).

    Returns
    -------
    AssetCost
        The linear cost coefficients.

    Raises
    ------
    ValueError
        If any input is negative ("spread_commission: <name> is negative").

    Examples
    --------
    >>> c = spread_commission(0.0005, 0.0002, sell_fee=0.001)
    >>> round(c.buy, 6), round(c.sell, 6)
    (0.0007, 0.0017)
    """
    for name, value in [("half_spread", half_spread), ("commission", commission),
                        ("buy_fee", buy_fee), ("sell_fee", sell_fee)]:
        if value < 0:
            raise ValueError(f"spread_commission: {name} is negative")
    return AssetCost(buy=half_spread + commission + buy_fee, sell=half_spread + commission + sell_fee)


def square_root_impact(
    sigma: float, adv: float, portfolio_value: float, eta: float = 1.0
) -> float:
    """Compute the market impact coefficient k from the square-root law.

    The square-root law (Grinold & Kahn, 1999, Eq. 16.4) states that the
    dollar cost of trading Q currency units is eta * sigma * sqrt(Q / ADV) * Q.
    With t = Q / V (V the portfolio value), the NAV-fraction cost is
    k * |t|^1.5, where k = eta * sigma * sqrt(V / ADV).

    Parameters
    ----------
    sigma : float
        Daily volatility as a fraction (e.g. 0.02 for 2%/day).
    adv : float
        Average daily volume in currency units (same currency as portfolio_value).
    portfolio_value : float
        Portfolio value in currency units.
    eta : float
        Scaling factor; G&K's rule of thumb "it costs roughly one day's
        volatility to trade one day's volume" corresponds to eta = 1.

    Returns
    -------
    float
        Impact coefficient k.

    Raises
    ------
    ValueError
        If sigma, adv, portfolio_value or eta is not positive (NaN fails
        this check): "square_root_impact: <name> must be positive".

    Examples
    --------
    >>> round(square_root_impact(0.02, 5e7, 1e9, eta=0.8), 10)
    0.0715541753
    """
    for name, value in [("sigma", sigma), ("adv", adv),
                        ("portfolio_value", portfolio_value), ("eta", eta)]:
        if not (value > 0):
            raise ValueError(f"square_root_impact: {name} must be positive")
    return float(eta * sigma * math.sqrt(portfolio_value / adv))


def _curve_cumulative(curve: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sizes, cumulative cost at each size and the marginal of each segment."""
    u = np.array([p[0] for p in curve], dtype=float)
    m = np.array([p[1] for p in curve], dtype=float)
    c = np.concatenate([[0.0], np.cumsum(m[:-1] * np.diff(u))])
    return u, c, m


def curve_cost(curve: list[tuple[float, float]], size: float | np.ndarray) -> np.ndarray:
    """Total cost of trades of absolute size along a piecewise-linear curve.

    The curve is a list of (trade size, marginal cost) points with sizes
    starting at 0 and strictly increasing. The cost C(u) is the sum of
    marginal * segment_length over each segment the trade crosses.

    Parameters
    ----------
    curve : list of (float, float)
        Piecewise-linear cost curve as (size, marginal) points.
    size : float or numpy.ndarray
        Trade size(s), sign ignored, fractions of NAV.

    Returns
    -------
    numpy.ndarray
        Total curve cost(s), same shape as size (scalar input returns a
        0-d array).

    Examples
    --------
    >>> curve = [(0.0, 0.001), (0.02, 0.003)]
    >>> round(float(curve_cost(curve, 0.01)), 6)
    1e-05
    """
    u, c, m = _curve_cumulative(curve)
    size = np.abs(np.asarray(size, dtype=float))
    j = np.clip(np.searchsorted(u, size, side="right") - 1, 0, len(u) - 1)
    return c[j] + m[j] * (size - u[j])


def is_convex(curve: list[tuple[float, float]]) -> bool:
    """Return True when the curve's marginal costs are non-decreasing.

    Parameters
    ----------
    curve : list of (float, float)
        Piecewise-linear cost curve as (size, marginal) points.

    Returns
    -------
    bool
        True when every marginal is at least as large as the previous one.

    Examples
    --------
    >>> is_convex([(0.0, 0.001), (0.02, 0.003), (0.05, 0.008)])
    True
    >>> is_convex([(0.0, 0.004), (0.02, 0.001), (0.06, 0.006)])
    False
    """
    m = np.array([p[1] for p in curve], dtype=float)
    return bool(np.all(np.diff(m) >= 0))


def lower_convex_envelope(curve: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Largest convex function below the curve's cost on [0, infinity), as a curve.

    The envelope is computed as the lower hull of the breakpoints (s_j, C(s_j))
    by the monotone chain algorithm, then hull points are popped while the
    last hull slope exceeds the last marginal cost (the final ray to infinity).

    Parameters
    ----------
    curve : list of (float, float)
        Piecewise-linear cost curve as (size, marginal) points.

    Returns
    -------
    list of (float, float)
        The envelope as (size, marginal) points with the same semantics as
        the input. For a convex curve the result is identical to the input.

    Examples
    --------
    >>> lower_convex_envelope([(0.0, 0.004), (0.02, 0.001), (0.06, 0.006)])
    [(0.0, 0.002), (0.06, 0.006)]
    """
    if is_convex(curve):
        return [(float(s), float(m)) for s, m in curve]
    u, c, m = _curve_cumulative(curve)
    # Lower hull of (u, c) by monotone chain
    hull: list[tuple[float, float]] = [(float(u[0]), float(c[0]))]
    for i in range(1, len(u)):
        point = (float(u[i]), float(c[i]))
        while len(hull) >= 2:
            (x0, y0), (x1, y1) = hull[-2], hull[-1]
            # cross product: if slope(h[-2], h[-1]) >= slope(h[-1], point), pop
            if (y1 - y0) * (point[0] - x1) >= (point[1] - y1) * (x1 - x0):
                hull.pop()
            else:
                break
        hull.append(point)
    # Pop hull points while the last hull slope exceeds the last marginal cost
    last = float(m[-1])
    while len(hull) >= 2:
        (x0, y0), (x1, y1) = hull[-2], hull[-1]
        if (y1 - y0) > last * (x1 - x0):
            hull.pop()
        else:
            break
    # Convert hull back to (size, marginal) form
    from itertools import pairwise
    slopes = [(y1 - y0) / (x1 - x0) for (x0, y0), (x1, y1) in pairwise(hull)] + [last]
    return [(float(x), float(s)) for (x, _), s in zip(hull, slopes)]
