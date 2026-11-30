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

import cvxpy as cp
import numpy as np

from .diagnostics import beta_vector
from .models import Problem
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
    _transaction_cost_cache: cp.Expression | None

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
        exposures, factor_covariance, specific_variance = problem.risk_model.arrays()
        row_of = {asset_id: row for row, asset_id in enumerate(problem.risk_model.asset_ids)}
        rows = np.fromiter((row_of[asset_id] for asset_id in self.ids), dtype=int, count=self.n)
        self.B = exposures[rows]
        self.F = factor_covariance
        self.d = specific_variance[rows]
        eigenvalues, eigenvectors = np.linalg.eigh(self.F)
        factor_root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        self.LtBt = factor_root.T @ self.B.T
        self.sqrt_d = np.sqrt(self.d)
        self.variance = np.sum(self.LtBt**2, axis=0) + self.d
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
                asset_cost = costs.per_asset.get(asset_id, costs.default)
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
        """
        if measure == "total":
            return cp.hstack([self.LtBt @ x, cp.multiply(self.sqrt_d, x)])
        if measure == "factor":
            return self.LtBt @ x
        if measure == "specific":
            return cp.multiply(self.sqrt_d, x)
        raise ValueError(f"unknown measure '{measure}'")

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
        """
        if entries is None:
            return self.LtBt @ x
        positions = self.problem.risk_model.select_factors(entries)
        block = self.F[np.ix_(positions, positions)]
        eigenvalues, eigenvectors = np.linalg.eigh(block)
        root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        return (root.T @ self.B[:, positions].T) @ x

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
        """
        return self.B @ (self.F @ (self.B.T @ v)) + self.d * v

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
        if self.cost_buy is None:
            expr = cp.Constant(0.0)
        else:
            t = self.w - self.w0
            parts = []
            if self.cost_buy.any():
                parts.append(self.cost_buy @ cp.pos(t))
            if self.cost_sell.any():
                parts.append(self.cost_sell @ cp.neg(t))
            if self.cost_impact is not None and self.cost_impact.any():
                sel = np.flatnonzero(self.cost_impact)
                k = self.cost_impact[sel]
                if self.impact_power == 2.0:
                    parts.append(cp.sum(cp.multiply(k, cp.square(t[sel]))))
                else:
                    parts.append(k @ cp.power(cp.abs(t[sel]), 1.5, approx=False))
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
                expr = cp.sum(cp.hstack(parts))
        self._transaction_cost_cache = expr
        return expr
