"""The DISCRETE category: constraints that need binary or integer variables.

Problems with discrete constraints are solved by a mixed-integer solver
(SCIP through the optional extra ``opoise[mip]``), then polished: the discrete
choices the solver made are fixed and the remaining convex problem is
re-solved by the continuous solver.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..registry import Category, register_category
from ..rows import Row
from .base import CONSTRAINTS, ConstraintBase

_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

if TYPE_CHECKING:
    from ..context import CompileContext

CATEGORY = register_category(
    Category("DISCRETE", "Constraints that need binary or integer variables; "
             "problems with them are solved by a mixed-integer solver.", "constraint")
)
"""The category of this module."""


def weight_bounds(problem) -> tuple[np.ndarray, np.ndarray]:
    """Per-asset weight bounds from the hard AssetBounds and TradeBounds.

    Starting at +/-inf, intersected with every hard (soft is None and
    priority is None) AssetBounds (absolute as given; active=True shifted by
    the benchmark) and TradeBounds (shifted by w0).

    Parameters
    ----------
    problem : Problem
        The validated problem.

    Returns
    -------
    tuple of numpy.ndarray
        (lo, hi) float64 arrays of shape (n,) in universe order.
    """
    from .holding import AssetBounds
    from .trade import TradeBounds

    ids = problem.universe.ids()
    n = len(ids)
    index = {asset_id: pos for pos, asset_id in enumerate(ids)}
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    benchmark = None
    if problem.benchmark is not None:
        benchmark = np.fromiter(
            (problem.benchmark.get(asset_id, 0.0) for asset_id in ids),
            dtype=float, count=n,
        )
    holdings = problem.initial_holdings
    w0 = np.fromiter(
        (holdings.get(asset_id, 0.0) for asset_id in ids),
        dtype=float, count=n,
    )
    for constraint in problem.constraints:
        if constraint.soft is not None or constraint.priority is not None:
            continue
        if isinstance(constraint, AssetBounds):
            for asset_id in ids:
                pos = index[asset_id]
                entry = constraint.per_asset.get(asset_id)
                if entry is not None:
                    entry_lo = entry.lower
                    entry_hi = entry.upper
                else:
                    entry_lo = constraint.lower
                    entry_hi = constraint.upper
                if constraint.active and benchmark is not None:
                    # bounds on w - b: lo <= w - b <= hi => lo + b <= w <= hi + b
                    if entry_lo is not None:
                        lo[pos] = max(lo[pos], entry_lo + benchmark[pos])
                    if entry_hi is not None:
                        hi[pos] = min(hi[pos], entry_hi + benchmark[pos])
                else:
                    if entry_lo is not None:
                        lo[pos] = max(lo[pos], entry_lo)
                    if entry_hi is not None:
                        hi[pos] = min(hi[pos], entry_hi)
        elif isinstance(constraint, TradeBounds):
            for asset_id in ids:
                pos = index[asset_id]
                entry = constraint.per_asset.get(asset_id)
                if entry is not None:
                    entry_lo = entry.lower
                    entry_hi = entry.upper
                else:
                    entry_lo = constraint.lower
                    entry_hi = constraint.upper
                # bounds on t = w - w0: lo <= w - w0 <= hi => lo + w0 <= w <= hi + w0
                if entry_lo is not None:
                    lo[pos] = max(lo[pos], entry_lo + w0[pos])
                if entry_hi is not None:
                    hi[pos] = min(hi[pos], entry_hi + w0[pos])
    return lo, hi


class CountBounds(BaseModel):
    """Lower and upper bounds on a count (helper model, not a constraint).

    Like ``Bounds`` but for integer counts. At least one of ``lower`` or
    ``upper`` must be set.

    Attributes
    ----------
    lower : int or None
        Minimum count; at least 0.
    upper : int or None
        Maximum count; at least 0.
    """

    model_config = _CONFIG
    lower: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda v: v is None)
    upper: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda v: v is None)

    def model_post_init(self, __context: object, /) -> None:
        """Validate that at least one bound is set and lower <= upper."""
        if self.lower is None and self.upper is None:
            raise ValueError("at least one of lower/upper must be set")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(f"lower > upper ({self.lower} > {self.upper})")


@CONSTRAINTS.register
class Cardinality(ConstraintBase):
    """At most (or at least) K names held.

    The count is the number of assets not in ``exclude`` whose absolute weight
    exceeds a small tolerance. Typical: 30-100 names for an equity book.

    Attributes
    ----------
    name : str
        Constraint name.
    type : str
        Constant tag "cardinality".
    lower : int or None
        Minimum number of held counted names; at least 0. A lower count
        needs a MinHolding covering every counted asset (V7).
    upper : int or None
        Maximum number of held counted names; at least 0.
    exclude : list of str
        Asset ids not counted (e.g. cash); empty by default.
    """

    category = CATEGORY
    requires_integer: ClassVar[bool] = True
    relaxable: ClassVar[bool] = True
    type: Literal["cardinality"] = "cardinality"
    lower: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda v: v is None)
    upper: int | None = Field(default=None, ge=0, strict=True, exclude_if=lambda v: v is None)
    exclude: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)

    def model_post_init(self, __context: object, /) -> None:
        """Validate that at least one bound is set and lower <= upper."""
        if self.lower is None and self.upper is None:
            raise ValueError("at least one of lower/upper must be set")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError(f"lower > upper ({self.lower} > {self.upper})")

    def build(self, ctx: CompileContext) -> Row:
        """Build the cardinality row: sum of held indicators over counted assets."""
        import cvxpy as cp

        h = ctx.held()
        exclude_set = set(self.exclude)
        counted = [i for i, asset_id in enumerate(ctx.ids) if asset_id not in exclude_set]
        expr = cp.hstack([cp.sum(h[counted])])
        lower_val = -np.inf if self.lower is None else float(self.lower)
        upper_val = np.inf if self.upper is None else float(self.upper)
        return Row(
            constraint=self.name,
            labels=[self.name],
            expr=expr,
            lower=np.array([lower_val]),
            upper=np.array([upper_val]),
        )


@CONSTRAINTS.register
class MinHolding(ConstraintBase):
    """Semicontinuous weights: every covered weight is 0 or at least ``size``.

    Each covered asset satisfies w_i = 0 or |w_i| >= size_i. Typical 0.0025-0.01.
    With an asset's lower bound > 0 the asset is always held.

    Attributes
    ----------
    name : str
        Constraint name.
    type : str
        Constant tag "min_holding".
    size : float
        Default minimum holding (NAV fraction); strictly positive.
    per_asset : dict of str to float
        Per-asset overrides; 0 exempts the asset.
    """

    category = CATEGORY
    requires_integer: ClassVar[bool] = True
    relaxable: ClassVar[bool] = False
    type: Literal["min_holding"] = "min_holding"
    size: float = Field(gt=0)
    per_asset: dict[str, float] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @field_validator("per_asset")
    @classmethod
    def _check_per_asset(cls, v: dict[str, float]) -> dict[str, float]:
        """Validate per_asset values are >= 0."""
        for asset_id, size in v.items():
            if size < 0:
                raise ValueError(f"per_asset '{asset_id}': Input should be greater than or equal to 0")
        return v

    def build(self, ctx: CompileContext) -> Row:
        """Build the minimum-holding rows: p >= m*z+, q >= m*z- for covered assets."""
        import cvxpy as cp

        p, q, z_plus, z_minus = ctx.held_parts()
        for i, asset_id in enumerate(ctx.ids):
            m_i = self.per_asset.get(asset_id, self.size)
            if m_i == 0.0:
                # Exempt asset: no row
                continue
            # p_i >= m_i * z_plus_i
            ctx.structural.append(p[i] >= m_i * z_plus[i])
            # q_i >= m_i * z_minus_i
            ctx.structural.append(q[i] >= m_i * z_minus[i])
        # Empty row (relaxable = False)
        return Row(
            constraint=self.name,
            labels=[],
            expr=cp.Constant(np.zeros(0)),
            lower=np.zeros(0),
            upper=np.zeros(0),
        )


@CONSTRAINTS.register
class MinTradeSize(ConstraintBase):
    """Every covered trade is 0 or at least ``size`` in absolute value.

    Each covered asset satisfies t_i = 0 or |t_i| >= size_i, where t = w - w0.
    Typical 0.001-0.005 (a few bp of NAV below which a ticket is not worth it).
    It enforces in the solve what the post-trade filter approximates after it.

    Attributes
    ----------
    name : str
        Constraint name.
    type : str
        Constant tag "min_trade_size".
    size : float
        Default minimum trade size (NAV fraction); strictly positive.
    per_asset : dict of str to float
        Per-asset overrides; 0 exempts the asset.
    """

    category = CATEGORY
    requires_integer: ClassVar[bool] = True
    relaxable: ClassVar[bool] = False
    type: Literal["min_trade_size"] = "min_trade_size"
    size: float = Field(gt=0)
    per_asset: dict[str, float] = Field(default_factory=dict, exclude_if=lambda value: not value)

    @field_validator("per_asset")
    @classmethod
    def _check_per_asset(cls, v: dict[str, float]) -> dict[str, float]:
        """Validate per_asset values are >= 0."""
        for asset_id, size in v.items():
            if size < 0:
                raise ValueError(f"per_asset '{asset_id}': Input should be greater than or equal to 0")
        return v

    def build(self, ctx: CompileContext) -> Row:
        """Build the minimum-trade rows: a >= s*y+, c >= s*y- for covered assets."""
        import cvxpy as cp

        a, c, y_plus, y_minus = ctx.traded_parts()
        for i, asset_id in enumerate(ctx.ids):
            s_i = self.per_asset.get(asset_id, self.size)
            if s_i == 0.0:
                # Exempt asset: no row
                continue
            # a_i >= s_i * y_plus_i
            ctx.structural.append(a[i] >= s_i * y_plus[i])
            # c_i >= s_i * y_minus_i
            ctx.structural.append(c[i] >= s_i * y_minus[i])
        # Empty row (relaxable = False)
        return Row(
            constraint=self.name,
            labels=[],
            expr=cp.Constant(np.zeros(0)),
            lower=np.zeros(0),
            upper=np.zeros(0),
        )


@CONSTRAINTS.register
class TradeCount(ConstraintBase):
    """At most K assets traded.

    The solve counts trade indicators: the MIP solves with binary indicators
    for each asset that may trade, and the constraint bounds their sum. The
    reported row value counts trades with |w_i - w0_i| > 1e-6 from the final
    weights (PATTERN_TOL); an indicator is only needed for a non-zero trade,
    so the two agree at an optimum when the bound binds.

    Attributes
    ----------
    name : str
        Constraint name.
    type : str
        Constant tag "trade_count".
    upper : int
        Maximum number of traded assets; at least 0.
    """

    category = CATEGORY
    requires_integer: ClassVar[bool] = True
    relaxable: ClassVar[bool] = True
    type: Literal["trade_count"] = "trade_count"
    upper: int = Field(ge=0, strict=True)

    def build(self, ctx: CompileContext) -> Row:
        """Build the trade count row: sum of traded indicators."""
        import cvxpy as cp

        g = ctx.traded()
        expr = cp.hstack([cp.sum(g)])
        return Row(
            constraint=self.name,
            labels=[self.name],
            expr=expr,
            lower=np.array([-np.inf]),
            upper=np.array([float(self.upper)]),
        )


@CONSTRAINTS.register
class GroupCardinality(ConstraintBase):
    """Count constraints per attribute group.

    For each group label, the number of held assets carrying that label is
    bounded. Assets without the attribute are not counted.

    Attributes
    ----------
    name : str
        Constraint name.
    type : str
        Constant tag "group_cardinality".
    attribute : str
        Asset attribute name (e.g. "sector").
    bounds : dict of str to CountBounds
        Per-group count bounds; at least one group.
    """

    category = CATEGORY
    requires_integer: ClassVar[bool] = True
    relaxable: ClassVar[bool] = True
    type: Literal["group_cardinality"] = "group_cardinality"
    attribute: str
    bounds: dict[str, CountBounds] = Field(min_length=1)

    def build(self, ctx: CompileContext) -> Row:
        """Build one count row per group: sum of held indicators over group assets."""
        import cvxpy as cp

        h = ctx.held()
        labels = list(self.bounds.keys())
        exprs = []
        lowers = []
        uppers = []
        for label in labels:
            # Assets carrying this label
            group_indices = [
                i for i, asset in enumerate(ctx.problem.universe.assets)
                if asset.attributes.get(self.attribute) == label
            ]
            exprs.append(cp.sum(h[group_indices]))
            cb = self.bounds[label]
            lowers.append(-np.inf if cb.lower is None else float(cb.lower))
            uppers.append(np.inf if cb.upper is None else float(cb.upper))
        expr = cp.hstack(exprs)
        row_labels = [f"{self.name}[{label}]" for label in labels]
        return Row(
            constraint=self.name,
            labels=row_labels,
            expr=expr,
            lower=np.array(lowers),
            upper=np.array(uppers),
        )


def lot_size(shares: float, price: float, portfolio_value: float) -> float:
    """Convert shares and price to a lot size as a NAV fraction.

    ``shares * price / portfolio_value``; typical 1e-5 to 1e-3.

    Parameters
    ----------
    shares : float
        Number of shares per lot; strictly positive.
    price : float
        Price per share; strictly positive.
    portfolio_value : float
        Portfolio net asset value; strictly positive.

    Returns
    -------
    float
        Lot size as a fraction of NAV.

    Raises
    ------
    ValueError
        If any input is not positive.
    """
    if not (shares > 0) or not math.isfinite(shares):
        raise ValueError("lot_size: shares must be positive")
    if not (price > 0) or not math.isfinite(price):
        raise ValueError("lot_size: price must be positive")
    if not (portfolio_value > 0) or not math.isfinite(portfolio_value):
        raise ValueError("lot_size: portfolio_value must be positive")
    return shares * price / portfolio_value


@CONSTRAINTS.register
class RoundLots(ConstraintBase):
    """Every lotted trade is a whole number of lots.

    Each lotted asset satisfies t_i = lot_i * k_i for integer k_i, where
    t = w - w0. With ``allow_close=True`` (the default) a position may also
    be closed in full whatever its size (odd-lot liquidation). Lot =
    shares per lot * price / NAV (``lot_size``); typical 1e-5 to 1e-3.

    Attributes
    ----------
    name : str
        Constraint name.
    type : str
        Constant tag "round_lots".
    lot : float or None
        Default lot size (NAV fraction) for every asset without an override;
        strictly positive. None means only ``per_asset`` assets are lotted.
    per_asset : dict of str to float
        Per-asset lot size overrides; strictly positive.
    allow_close : bool
        When True (default), a position may be closed in full even when the
        initial holding is not a whole number of lots.
    """

    category = CATEGORY
    requires_integer: ClassVar[bool] = True
    relaxable: ClassVar[bool] = False
    type: Literal["round_lots"] = "round_lots"
    lot: float | None = Field(default=None, gt=0, exclude_if=lambda v: v is None)
    per_asset: dict[str, float] = Field(default_factory=dict, exclude_if=lambda value: not value)
    allow_close: bool = Field(default=True, exclude_if=lambda v: v is True)

    @field_validator("per_asset")
    @classmethod
    def _check_per_asset(cls, v: dict[str, float]) -> dict[str, float]:
        """Validate per_asset values are > 0."""
        for asset_id, lot_val in v.items():
            if lot_val <= 0:
                raise ValueError(f"per_asset '{asset_id}': Input should be greater than 0")
        return v

    def build(self, ctx: CompileContext) -> Row:
        """Build the round-lots constraints: t = lot * k (+ r for close-out)."""
        import cvxpy as cp

        # Only build held indicators when allow_close needs them (item 5).
        h = ctx.held() if self.allow_close else None
        t = ctx.w - ctx.w0  # trades

        for i, asset_id in enumerate(ctx.ids):
            # Determine lot size for this asset
            lot_i = self.per_asset.get(asset_id, self.lot)
            if lot_i is None or lot_i <= 0:
                continue  # not lotted

            lo_i = float(cast(np.ndarray, ctx.lo)[i])
            hi_i = float(cast(np.ndarray, ctx.hi)[i])
            w0_i = float(ctx.w0[i])

            # k bounds: ceil((lo - w0) / lot) <= k <= floor((hi - w0) / lot).
            # V3 refuses covered assets without finite bounds, so both sides
            # are always finite here.  Widen the box to include k = 0 so the
            # model stays feasible when w0 lies outside [lo, hi] or the lot
            # exceeds the range (the weight bounds still bind w).
            k_min = math.ceil((lo_i - w0_i) / lot_i)
            k_max = math.floor((hi_i - w0_i) / lot_i)
            k_min = min(k_min, 0)
            k_max = max(k_max, 0)

            k_i = cp.Variable(integer=True, name=f"k_{i}")
            ctx.structural.append(k_i >= k_min)
            ctx.structural.append(k_i <= k_max)

            # Check if w0 is a whole number of lots
            w0_is_whole = abs(w0_i / lot_i - round(w0_i / lot_i)) <= 1e-9

            if self.allow_close and not w0_is_whole:
                # Close-out: t = lot * k + r, |r| <= M * (1 - h).
                # M_i = lot_i (tight): when h_i = 0 the asset is closed
                # (w_i = 0, t_i = -w0_i) and the k box above contains a k
                # with |t_i - lot_i*k| < lot_i; when h_i = 1 the residual
                # must be 0.  A looser M (e.g. hi - lo) weakens the LP
                # relaxation and slows SCIP by ~30x on D8.
                M_i = lot_i
                h_i = cast(cp.Expression, h)[i]
                ctx.structural.append(t[i] - lot_i * k_i <= M_i * (1 - h_i))
                ctx.structural.append(-(t[i] - lot_i * k_i) <= M_i * (1 - h_i))
            else:
                # Strict: t = lot * k
                ctx.structural.append(t[i] == lot_i * k_i)

        # Empty row (relaxable = False)
        return Row(
            constraint=self.name,
            labels=[],
            expr=cp.Constant(np.zeros(0)),
            lower=np.zeros(0),
            upper=np.zeros(0),
        )
