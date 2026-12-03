"""Compilation context and the logical row the compiler emits.

A CompileContext holds everything the row builders need: the numpy data of a
problem sliced to its universe rows, the factor square root that turns a
variance into a squared norm, and the single cvxpy decision variable. A Row is
one logical constraint (a scalar or one vector) before it is split into cvxpy
constraints; it is defined in opoise.rows and re-exported here.

Only this module, opoise.compiler, opoise.optimize and the later modules that
call a solver import cvxpy, so 'import opoise' leaves it unloaded.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, cast

import cvxpy as cp
import numpy as np

from .costs import AssetCost
from .diagnostics import beta_vector
from .models import Problem
from .risk import FactorRisk
from .rows import Row

__all__ = ["CompileContext", "Row"]


class CompileContext:
    """Numpy data, the risk factorisation and the decision variable of a problem.

    All arrays are float64 and follow the universe order of the problem; the
    risk model is sliced to the universe rows, so a model that covers more
    assets costs nothing extra.

    Attributes
    ----------
    problem : Problem
        The problem being compiled.
    ids : list of str
        Asset ids in universe order; defines the coordinate order of every
        array and of the weight vector.
    n : int
        Number of universe assets.
    index : dict of str to int
        Position of each asset id in the universe.
    B : numpy.ndarray
        Factor exposures on the universe rows, shape (n, k).
    F : numpy.ndarray
        Factor covariance, shape (k, k).
    d : numpy.ndarray
        Specific variances on the universe rows, shape (n,).
    LtBt : numpy.ndarray
        L-transpose times B-transpose, shape (k, n), where L is the factor
        square root (F = L L-transpose, negative eigenvalues clipped to zero).
        Its product with x is the factor block of the risk parts, whose squared
        norm is x-transpose B F B-transpose x.
    sqrt_d : numpy.ndarray
        Square roots of the specific variances, shape (n,).
    risk : FactorRisk
        The risk algebra on the universe rows; B, F, d, LtBt, sqrt_d and
        variance are its arrays, and the risk methods below delegate to it.
    w0 : numpy.ndarray
        Initial holdings in universe order, zero where not declared.
    b : numpy.ndarray or None
        Benchmark weights in universe order, or None without a benchmark.
    beta : numpy.ndarray or None
        Predicted beta of each asset against the benchmark, from beta_vector,
        or None without a benchmark.
    w : cvxpy.Variable
        The weight variable, shape (n,), named "w".
    w_ref : numpy.ndarray or None
        Linearisation point of a share-of-risk cap, in universe order, or
        None when the compilation is not inside the sequential approximation.
    variance : numpy.ndarray
        Diagonal of the factor-form covariance, shape (n,), in universe
        order.
    alpha : numpy.ndarray or None
        Per-asset expected returns in universe order, with zeros for missing
        ids when the signal's ``missing`` is ``"zero"``; None without a
        signal.
    alpha_sd : numpy.ndarray or None
        Per-asset standard errors in universe order; None without an
        uncertainty block on the signal.
    cost_buy : numpy.ndarray or None
        Per-asset linear buy cost in universe order; None without a
        transaction cost model.
    cost_sell : numpy.ndarray or None
        Per-asset linear sell cost in universe order; None without a
        transaction cost model.
    cost_impact : numpy.ndarray or None
        Per-asset market impact coefficient k in universe order; None without
        a transaction cost model.
    impact_power : float or None
        Exponent of the market impact term (1.5 or 2.0); None without a
        transaction cost model.
    cost_curves : dict of int to list of (float, float) or None
        Per-asset piecewise-linear cost curve envelopes, keyed by universe
        position; only assets with a curve are present (so ``{}`` when no
        asset has a curve). None without a transaction cost model.
    convexified : list of str or None
        Asset ids whose curve was not convex and was replaced by its lower
        convex envelope, in universe order (so ``[]`` when no curve was
        convexified). None without a transaction cost model.

    Parameters
    ----------
    problem : Problem
        A validated problem; the constructor assumes its validation passed.
    w_ref : numpy.ndarray or None
        Linearisation point for the share-of-risk row builder, in universe
        order; None everywhere except inside the sequential approximation.

    Examples
    --------
    >>> from opoise import Problem, RiskTerm, synthetic_data
    >>> from opoise.compiler import CompileContext
    >>> data = synthetic_data()
    >>> context = CompileContext(Problem(universe=data.universe, risk_model=data.risk_model,
    ...                                  objective=[RiskTerm(aversion=1.0)]))
    >>> context.n, context.w.shape
    (20, (20,))
    """

    problem: Problem
    ids: list[str]
    n: int
    index: dict[str, int]
    B: np.ndarray
    F: np.ndarray
    d: np.ndarray
    LtBt: np.ndarray
    sqrt_d: np.ndarray
    risk: FactorRisk
    w0: np.ndarray
    b: np.ndarray | None
    beta: np.ndarray | None
    w: cp.Variable
    w_ref: np.ndarray | None
    variance: np.ndarray
    alpha: np.ndarray | None
    alpha_sd: np.ndarray | None
    cost_buy: np.ndarray | None
    cost_sell: np.ndarray | None
    cost_impact: np.ndarray | None
    impact_power: float | None
    cost_curves: dict[int, list[tuple[float, float]]] | None
    convexified: list[str] | None
    integer: bool
    lo: np.ndarray | None
    hi: np.ndarray | None
    structural: list[cp.Constraint]
    _transaction_cost_cache: cp.Expression | None
    _held_cache: tuple | None
    _traded_cache: tuple | None

    def __init__(self, problem: Problem, w_ref: np.ndarray | None = None) -> None:
        """Slice the problem's data and create the weight variable.

        Parameters
        ----------
        problem : Problem
            The problem to compile; its universe defines the order.
        w_ref : numpy.ndarray or None
            Linearisation point of a share-of-risk cap, in universe order; the
            share-of-risk row builder reproduces it as a tangent and refuses to
            build a row without it.
        """
        self.problem = problem
        self.w_ref = None if w_ref is None else np.asarray(w_ref, dtype=float).reshape(-1)
        self.ids = problem.universe.ids()
        self.n = len(self.ids)
        self.index = {asset_id: position for position, asset_id in enumerate(self.ids)}
        self.risk = FactorRisk(problem.risk_model, self.ids)
        self.B = self.risk.B
        self.F = self.risk.F
        self.d = self.risk.d
        self.LtBt = self.risk.LtBt
        self.sqrt_d = self.risk.sqrt_d
        self.variance = self.risk.variance
        holdings = problem.initial_holdings
        self.w0 = np.fromiter(
            (holdings.get(asset_id, 0.0) for asset_id in self.ids), dtype=float, count=self.n
        )
        if problem.benchmark is None:
            self.b = None
            self.beta = None
        else:
            self.b = np.fromiter(
                (problem.benchmark.get(asset_id, 0.0) for asset_id in self.ids),
                dtype=float,
                count=self.n,
            )
            self.beta = beta_vector(problem)
        signal = problem.alpha
        if signal is None:
            self.alpha = None
            self.alpha_sd = None
        else:
            self.alpha = np.fromiter(
                (signal.values.get(asset_id, 0.0) for asset_id in self.ids), dtype=float, count=self.n
            )
            self.alpha_sd = (
                None
                if signal.uncertainty is None
                else np.fromiter(
                    (signal.uncertainty.get(asset_id, 0.0) for asset_id in self.ids), dtype=float, count=self.n
                )
            )
        self.w = cp.Variable(self.n, name="w")
        costs = problem.transaction_costs
        if costs is None:
            self.cost_buy = None
            self.cost_sell = None
            self.cost_impact = None
            self.impact_power = None
            self.cost_curves = None
            self.convexified = None
        else:
            from .costs import is_convex, lower_convex_envelope
            buy_arr = np.zeros(self.n, dtype=float)
            sell_arr = np.zeros(self.n, dtype=float)
            impact_arr = np.zeros(self.n, dtype=float)
            cost_curves: dict[int, list[tuple[float, float]]] = {}
            convexified: list[str] = []
            for i, asset_id in enumerate(self.ids):
                asset_cost = cast(AssetCost, costs.per_asset.get(asset_id, costs.default))
                buy_arr[i] = asset_cost.buy
                sell_arr[i] = asset_cost.sell
                impact_arr[i] = asset_cost.impact
                if asset_cost.curve is not None:
                    if not is_convex(asset_cost.curve):
                        convexified.append(asset_id)
                        cost_curves[i] = lower_convex_envelope(asset_cost.curve)
                    else:
                        cost_curves[i] = list(asset_cost.curve)
            self.cost_buy = buy_arr
            self.cost_sell = sell_arr
            self.cost_impact = impact_arr
            self.impact_power = costs.impact_power
            self.cost_curves = cost_curves
            self.convexified = convexified
        self._transaction_cost_cache = None
        # Discrete constraint support
        self.integer = any(getattr(c, "requires_integer", False) for c in problem.constraints)
        if self.integer:
            from .constraints.discrete import weight_bounds as _weight_bounds
            self.lo, self.hi = _weight_bounds(problem)
        else:
            self.lo = None
            self.hi = None
        self.structural = []
        self._held_cache = None
        self._traded_cache = None

    def held(self) -> cp.Expression:
        """Return the held-indicator vector h in {0,1}^n.

        h_i = 1 when asset i may be non-zero. The defining rows are appended
        to self.structural. For long-only assets (lo >= 0): w_i <= hi_i * z^+_i,
        h_i = z^+_i. For short-only (hi <= 0): mirrored. For long-short
        (lo < 0 < hi): w = p - q, p <= hi * z^+, q <= -lo * z^-, z^+ + z^- <= 1,
        h = z^+ + z^-.

        For assets whose relevant bound is not finite (hi = +inf for long-only,
        lo = -inf for short-only, or either side inf for mixed), no big-M row
        is built and h_i is the constant 1. V3 guarantees every covered asset
        has finite bounds, so these entries are never read by a constraint.

        Returns
        -------
        cvxpy.Expression
            Affine (n,) expression of binary indicators.
        """
        if self._held_cache is not None:
            return self._held_cache[0]
        import cvxpy as cp
        n = self.n
        lo = cast(np.ndarray, self.lo)
        hi = cast(np.ndarray, self.hi)
        z_plus = cp.Variable(n, boolean=True, name="z_plus")
        z_minus = cp.Variable(n, boolean=True, name="z_minus")
        # Check if all assets are long-only (lo >= 0)
        all_long_only = np.all(lo >= 0)
        all_short_only = np.all(hi <= 0)
        if all_long_only:
            # Vectorized: w <= hi * z^+
            # For assets with hi = +inf, use constant indicator 1 (no big-M row).
            # V3 guarantees covered assets have finite bounds; exempt assets
            # (per_asset = 0.0) are not read by any constraint.
            finite_hi = np.isfinite(hi)
            if finite_hi.all():
                self.structural.append(self.w <= cp.multiply(hi, z_plus))
                h = z_plus
            else:
                h_parts = []
                for i in range(n):
                    if np.isfinite(hi[i]):
                        self.structural.append(self.w[i] <= hi[i] * z_plus[i])
                        h_parts.append(z_plus[i])
                    else:
                        # Unbounded upper: constant indicator 1, no big-M row.
                        # Safe only because models.py V3 requires finite bounds on every asset a discrete constraint covers.
                        h_parts.append(1.0)
                h = cp.hstack(h_parts)
            p = self.w
            q = cp.Constant(np.zeros(n))
        elif all_short_only:
            # Vectorized: w >= lo * z^-
            # For assets with lo = -inf, use constant indicator 1 (no big-M row).
            finite_lo = np.isfinite(lo)
            if finite_lo.all():
                self.structural.append(self.w >= cp.multiply(lo, z_minus))
                h = z_minus
            else:
                h_parts = []
                for i in range(n):
                    if np.isfinite(lo[i]):
                        self.structural.append(self.w[i] >= lo[i] * z_minus[i])
                        h_parts.append(z_minus[i])
                    else:
                        # Unbounded lower: constant indicator 1, no big-M row.
                        # Safe only because models.py V3 requires finite bounds on every asset a discrete constraint covers.
                        h_parts.append(1.0)
                h = cp.hstack(h_parts)
            p = cp.Constant(np.zeros(n))
            q = -self.w
        else:
            # Mixed: per-asset formulation
            h_parts = []
            p_parts = []
            q_parts = []
            for i in range(n):
                lo_i = float(lo[i])
                hi_i = float(hi[i])
                # Check if bounds are finite for big-M rows
                lo_finite = np.isfinite(lo_i)
                hi_finite = np.isfinite(hi_i)
                if lo_i >= 0:
                    if hi_finite:
                        self.structural.append(self.w[i] <= hi_i * z_plus[i])
                    h_parts.append(z_plus[i] if hi_finite else 1.0)
                    p_parts.append(self.w[i])
                    q_parts.append(cp.Constant(0.0))
                elif hi_i <= 0:
                    if lo_finite:
                        self.structural.append(self.w[i] >= lo_i * z_minus[i])
                    h_parts.append(z_minus[i] if lo_finite else 1.0)
                    p_parts.append(cp.Constant(0.0))
                    q_parts.append(-self.w[i])
                else:
                    # lo < 0 < hi: need both bounds finite for big-M
                    if lo_finite and hi_finite:
                        p_i = cp.Variable(nonneg=True, name=f"p_{i}")
                        q_i = cp.Variable(nonneg=True, name=f"q_{i}")
                        self.structural.append(self.w[i] == p_i - q_i)
                        self.structural.append(p_i <= hi_i * z_plus[i])
                        self.structural.append(q_i <= (-lo_i) * z_minus[i])
                        self.structural.append(z_plus[i] + z_minus[i] <= 1)
                        h_parts.append(z_plus[i] + z_minus[i])
                        p_parts.append(p_i)
                        q_parts.append(q_i)
                    else:
                        # Unbounded: constant indicator 1, no big-M rows.
                        # Safe only because models.py V3 requires finite bounds on every asset a discrete constraint covers.
                        h_parts.append(1.0)
                        p_parts.append(cp.Constant(0.0))
                        q_parts.append(cp.Constant(0.0))
            h = cp.hstack(h_parts)
            p = cp.hstack(p_parts)
            q = cp.hstack(q_parts)
        self._held_cache = (h, z_plus, z_minus, p, q)
        return h

    def held_parts(self) -> tuple[cp.Expression, cp.Expression, cp.Variable, cp.Variable]:
        """Return (p, q, z_plus, z_minus) from the same cached split held() builds.

        For long-only assets: p = w, q = 0. For short-only: mirrored.
        For long-short: w = p - q, p, q >= 0.

        Returns
        -------
        tuple of (cvxpy.Expression, cvxpy.Expression, cvxpy.Variable, cvxpy.Variable)
            (p, q, z_plus, z_minus) where p and q are the positive/negative
            parts of w, and z_plus/z_minus are the binary indicators.
        """
        # Ensure held() has been called to populate the cache
        self.held()
        assert self._held_cache is not None
        _h, z_plus, z_minus, p, q = self._held_cache
        return p, q, z_plus, z_minus

    def traded(self) -> cp.Expression:
        """Return the traded-indicator vector g in {0,1}^n.

        g_i = 1 when asset i may have a non-zero trade t_i = w_i - w0_i.
        The defining rows are appended to self.structural. Uses the same
        split construction as held() but on t = w - w0 with trade bounds
        [lo - w0, hi - w0].

        For assets whose relevant trade bound is not finite (hi - w0 = +inf
        for buy-only, lo - w0 = -inf for sell-only, or either side inf for
        mixed), no big-M row is built and g_i is the constant 1. V3 guarantees
        every covered asset has finite bounds, so these entries are never read
        by a constraint.

        Returns
        -------
        cvxpy.Expression
            Affine (n,) expression of binary indicators.
        """
        if self._traded_cache is not None:
            return self._traded_cache[0]
        import cvxpy as cp
        n = self.n
        lo = cast(np.ndarray, self.lo)
        hi = cast(np.ndarray, self.hi)
        w0 = self.w0
        # Trade bounds
        lo_t = lo - w0  # lower bound on trade
        hi_t = hi - w0  # upper bound on trade
        y_plus = cp.Variable(n, boolean=True, name="y_plus")
        y_minus = cp.Variable(n, boolean=True, name="y_minus")
        t = self.w - self.w0
        # Check trade bound signs
        all_buy_only = np.all(lo_t >= -1e-12)  # can only buy (or stay)
        all_sell_only = np.all(hi_t <= 1e-12)  # can only sell (or stay)
        if all_buy_only:
            # t >= 0 (effectively), t <= hi_t * y+
            # For assets with hi_t = +inf, use constant indicator 1 (no big-M row).
            finite_hi_t = np.isfinite(hi_t)
            if finite_hi_t.all():
                self.structural.append(t <= cp.multiply(hi_t, y_plus))
                g = y_plus
            else:
                g_parts = []
                for i in range(n):
                    if np.isfinite(hi_t[i]):
                        self.structural.append(t[i] <= hi_t[i] * y_plus[i])
                        g_parts.append(y_plus[i])
                    else:
                        # Unbounded upper trade: constant indicator 1, no big-M row.
                        # Safe only because models.py V3 requires finite bounds on every asset a discrete constraint covers.
                        g_parts.append(1.0)
                g = cp.hstack(g_parts)
            a = t
            c = cp.Constant(np.zeros(n))
        elif all_sell_only:
            # t <= 0 (effectively), -t <= -lo_t * y-
            # For assets with lo_t = -inf, use constant indicator 1 (no big-M row).
            finite_lo_t = np.isfinite(lo_t)
            if finite_lo_t.all():
                self.structural.append(t >= cp.multiply(lo_t, y_minus))
                g = y_minus
            else:
                g_parts = []
                for i in range(n):
                    if np.isfinite(lo_t[i]):
                        self.structural.append(t[i] >= lo_t[i] * y_minus[i])
                        g_parts.append(y_minus[i])
                    else:
                        # Unbounded lower trade: constant indicator 1, no big-M row.
                        # Safe only because models.py V3 requires finite bounds on every asset a discrete constraint covers.
                        g_parts.append(1.0)
                g = cp.hstack(g_parts)
            a = cp.Constant(np.zeros(n))
            c = -t
        else:
            # Mixed: per-asset formulation
            g_parts = []
            a_parts = []
            c_parts = []
            for i in range(n):
                lo_t_i = float(lo_t[i])
                hi_t_i = float(hi_t[i])
                lo_t_finite = np.isfinite(lo_t_i)
                hi_t_finite = np.isfinite(hi_t_i)
                if lo_t_i >= -1e-12:
                    # Can only buy
                    if hi_t_finite:
                        self.structural.append(t[i] <= hi_t_i * y_plus[i])
                    g_parts.append(y_plus[i] if hi_t_finite else 1.0)
                    a_parts.append(t[i])
                    c_parts.append(cp.Constant(0.0))
                elif hi_t_i <= 1e-12:
                    # Can only sell
                    if lo_t_finite:
                        self.structural.append(t[i] >= lo_t_i * y_minus[i])
                    g_parts.append(y_minus[i] if lo_t_finite else 1.0)
                    a_parts.append(cp.Constant(0.0))
                    c_parts.append(-t[i])
                else:
                    # lo_t < 0 < hi_t: need both bounds finite for big-M
                    if lo_t_finite and hi_t_finite:
                        a_i = cp.Variable(nonneg=True, name=f"a_{i}")
                        c_i = cp.Variable(nonneg=True, name=f"c_{i}")
                        self.structural.append(t[i] == a_i - c_i)
                        self.structural.append(a_i <= hi_t_i * y_plus[i])
                        self.structural.append(c_i <= (-lo_t_i) * y_minus[i])
                        self.structural.append(y_plus[i] + y_minus[i] <= 1)
                        g_parts.append(y_plus[i] + y_minus[i])
                        a_parts.append(a_i)
                        c_parts.append(c_i)
                    else:
                        # Unbounded: constant indicator 1, no big-M rows.
                        # Safe only because models.py V3 requires finite bounds on every asset a discrete constraint covers.
                        g_parts.append(1.0)
                        a_parts.append(cp.Constant(0.0))
                        c_parts.append(cp.Constant(0.0))
            g = cp.hstack(g_parts)
            a = cp.hstack(a_parts)
            c = cp.hstack(c_parts)
        self._traded_cache = (g, y_plus, y_minus, a, c)
        return g

    def traded_parts(self) -> tuple[cp.Expression, cp.Expression, cp.Variable, cp.Variable]:
        """Return (a, c, y_plus, y_minus) from the same cached split traded() builds.

        For buy-only assets: a = t, c = 0. For sell-only: mirrored.
        For mixed: t = a - c, a, c >= 0.

        Returns
        -------
        tuple of (cvxpy.Expression, cvxpy.Expression, cvxpy.Variable, cvxpy.Variable)
            (a, c, y_plus, y_minus) where a and c are the positive/negative
            parts of t = w - w0, and y_plus/y_minus are the binary indicators.
        """
        # Ensure traded() has been called to populate the cache
        self.traded()
        assert self._traded_cache is not None
        _g, y_plus, y_minus, a, c = self._traded_cache
        return a, c, y_plus, y_minus

    def x(self, active: bool) -> cp.Expression:
        """Return the weights or the active weights.

        Parameters
        ----------
        active : bool
            If true, return w - benchmark; a problem with an active term is
            validated to have a benchmark.

        Returns
        -------
        cvxpy.Expression
            Affine expression of shape (n,).
        """
        if active:
            return self.w - self.b
        return self.w

    def risk_parts(self, x: cp.Expression, measure: str) -> cp.Expression:
        """Return the vector whose squared norm is the requested variance.

        The parts of a vector x are [L-transpose B-transpose x; sqrt(d) times
        x], so the squared 2-norm of the parts is x-transpose Sigma x. Asking
        for one measure returns only the matching block.

        Parameters
        ----------
        x : cvxpy.Expression
            Weights or active weights, shape (n,).
        measure : str
            "total" (both blocks), "factor" (the L-transpose B-transpose block
            only) or "specific" (the sqrt(d) block only).

        Returns
        -------
        cvxpy.Expression
            Expression whose squared 2-norm is the factor, the specific or the
            total variance of x.

        Raises
        ------
        ValueError
            If measure is not one of the three names.

        Delegates to FactorRisk.parts.
        """
        return self.risk.parts(x, measure)

    def factor_parts(self, x: cp.Expression, entries: list[str] | None = None) -> cp.Expression:
        """Return the factor block of the risk parts, optionally of a selection.

        Without entries the block is L-transpose B-transpose x, the factor part
        of risk_parts, whose squared norm is x-transpose B F B-transpose x. With
        entries the factor square root is taken from the covariance sub-block of
        the selected groups or factors, so the squared norm is
        x-transpose B_S F_SS B_S-transpose x: the covariance inside the
        selection, not the covariance between the selection and the other
        factors.

        Parameters
        ----------
        x : cvxpy.Expression
            Weights or active weights, shape (n,).
        entries : list of str or None
            Group names or factor ids of the risk model selecting the sub-block,
            or None for every factor.

        Returns
        -------
        cvxpy.Expression
            Expression whose squared 2-norm is the factor variance of x over all
            factors, or over the selection.

        Raises
        ------
        ValueError
            From FactorRiskModel.select_factors if an entry is unknown or a
            factor is selected twice.

        Delegates to FactorRisk.factor_root.
        """
        return self.risk.factor_root(entries) @ x

    def selected_risk_parts(
        self,
        x: cp.Expression,
        measure: str,
        factors: list[str] | None = None,
        weights: Mapping[Literal["factor", "specific"], float] | None = None,
    ) -> cp.Expression:
        """Return the vector whose 2-norm is the risk a RiskCap or RiskStdTerm measures.

        Without factors and weights this is risk_parts(x, measure). Otherwise it
        stacks sqrt(a) times the factor parts of the selection and sqrt(b)
        times sqrt(d) times x, so its squared norm is a times the factor
        variance of the selection plus b times the specific variance.

        Parameters
        ----------
        x : cvxpy.Expression
            Weights or active weights, shape (n,).
        measure : str
            "total", "factor" or "specific".
        factors : list of str or None
            Group names or factor ids selecting a factor sub-block.
        weights : dict of str to float or None
            Weights on variance, keys "factor" and "specific".

        Returns
        -------
        cvxpy.Expression
            Expression whose 2-norm is the requested risk.

        Delegates to FactorRisk.parts.
        """
        return self.risk.parts(x, measure, factors, weights)

    def sigma_times(self, v: np.ndarray) -> np.ndarray:
        """Return the risk covariance applied to a vector, in factor form.

        The product is B (F (B-transpose v)) + d times v, never an n-by-n
        matrix, so the cost is linear in the number of assets and factors.

        Parameters
        ----------
        v : numpy.ndarray
            Vector in universe order, shape (n,).

        Returns
        -------
        numpy.ndarray
            Sigma v, shape (n,).

        Delegates to FactorRisk.sigma_times.
        """
        return self.risk.sigma_times(v)

    def group_mask(self, attribute: str, label: str) -> np.ndarray:
        """Return the 0/1 mask of the assets carrying one group label.

        Assets that do not have the attribute get 0, matching the report, which
        collects them under UNASSIGNED.

        Parameters
        ----------
        attribute : str
            Attribute name, e.g. "sector".
        label : str
            Attribute value selecting the group.

        Returns
        -------
        numpy.ndarray
            Float64 mask in universe order, 1.0 on the group.
        """
        return np.fromiter(
            (
                1.0 if asset.attributes.get(attribute) == label else 0.0
                for asset in self.problem.universe.assets
            ),
            dtype=float,
            count=self.n,
        )

    def transaction_cost(self) -> cp.Expression:
        """Total transaction cost of the trades w - w0: a scalar convex expression.

        The expression is built once and cached. With no cost model or all-zero
        costs it returns cp.Constant(0.0), which the compiler's term and row
        checks accept.

        Returns
        -------
        cvxpy.Expression
            Scalar convex expression of the total transaction cost (linear,
            impact and curve parts).
        """
        if self._transaction_cost_cache is not None:
            return self._transaction_cost_cache
        expr: cp.Expression
        if self.cost_buy is None:
            expr = cp.Constant(0.0)
        else:
            t = self.w - self.w0
            parts = []
            cost_sell = cast(np.ndarray, self.cost_sell)
            if self.cost_buy.any():
                parts.append(self.cost_buy @ cp.pos(t))
            if cost_sell.any():
                parts.append(cost_sell @ cp.neg(t))
            if self.cost_impact is not None and self.cost_impact.any():
                sel = np.flatnonzero(self.cost_impact)
                k = self.cost_impact[sel]
                if self.impact_power == 2.0:
                    parts.append(cp.sum(cp.multiply(k, cp.square(t[sel]))))
                else:
                    parts.append(k @ cp.power(cp.abs(t[sel]), 1.5, approx=self.integer))
            # Hinge-form curve part: m0 @ |t| + delta @ pos(|t|[rows] - breaks)
            if self.cost_curves:
                m0 = np.zeros(self.n, dtype=float)
                rows: list[int] = []
                brk: list[float] = []
                dlt: list[float] = []
                for pos, curve in self.cost_curves.items():
                    u = np.array([p[0] for p in curve], dtype=float)
                    m = np.array([p[1] for p in curve], dtype=float)
                    m0[pos] = m[0]
                    breaks = u[1:]
                    deltas = np.diff(m)
                    keep = deltas > 0
                    for bi, di in zip(breaks[keep], deltas[keep]):
                        rows.append(pos)
                        brk.append(float(bi))
                        dlt.append(float(di))
                if m0.any():
                    parts.append(m0 @ cp.abs(t))
                if rows:
                    rows_arr = np.array(rows, dtype=int)
                    brk_arr = np.array(brk, dtype=float)
                    dlt_arr = np.array(dlt, dtype=float)
                    parts.append(dlt_arr @ cp.pos(cp.abs(t)[rows_arr] - brk_arr))
            if not parts:
                expr = cp.Constant(0.0)
            else:
                expr = cast(cp.Expression, cp.sum(cp.hstack(parts)))
        self._transaction_cost_cache = expr
        return expr
