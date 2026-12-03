"""Portfolio risk in factor form: the one implementation the optimizer and the reports share.

`FactorRisk` holds the arrays of a factor risk model on an ordered list of
assets and builds the risk parts, the vector whose 2-norm is a risk. The same
method accepts a numpy vector (a number) or a cvxpy expression (an optimisation
term), so a risk evaluated on a portfolio and the risk the optimizer constrains
or minimises come from one formula. `portfolio_risk` and `portfolio_risk_report`
evaluate any portfolio from a risk model alone, without a problem or a solve.

numpy only at import: cvxpy is imported inside `FactorRisk.parts`, and only for
a cvxpy argument.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._risk_selection import check_risk_fields, default_risk_measure
from .models import UNASSIGNED, Asset, FactorRiskModel, Universe
from .result import RiskReport

if TYPE_CHECKING:
    import cvxpy as cp

__all__ = ["FactorRisk", "portfolio_risk", "portfolio_risk_report"]

Measure = Literal["total", "factor", "specific"]


def _operations(x: Any) -> tuple[Callable[[list[Any]], Any], Callable[[np.ndarray, Any], Any]]:
    """Return the stacking and elementwise-product functions for x: numpy for an array, else cvxpy.

    Plain operators cannot serve both: ndarray * cvxpy.Expression is a matrix
    product, and cvxpy.multiply of two arrays returns a cvxpy expression.
    """
    if isinstance(x, np.ndarray):
        return np.concatenate, np.multiply
    import cvxpy as cp

    return cp.hstack, cp.multiply


class FactorRisk:
    """The risk algebra of a factor risk model on an ordered list of assets.

    The covariance is Sigma = B F B-transpose + diag(d), never formed. Risk is
    the 2-norm of the risk parts [L-transpose B-transpose x; sqrt(d) times x],
    with L the eigen-factor of F (negative eigenvalues clipped to zero). The
    compiler, the risk objective terms, the risk caps and the risk functions of
    this module all build their risk here.

    Attributes
    ----------
    risk_model : FactorRiskModel
        The model the arrays come from.
    ids : list of str
        Asset ids in the order of every array and of the vectors passed in.
    B : numpy.ndarray
        Exposures on the rows of ids, shape (n, k).
    F : numpy.ndarray
        Factor covariance, shape (k, k).
    d : numpy.ndarray
        Specific variances on the rows of ids, shape (n,).

    Parameters
    ----------
    risk_model : FactorRiskModel
        The factor risk model.
    ids : sequence of str or None
        Asset ids selecting and ordering the rows; None for every asset of the
        model in model order.

    Raises
    ------
    ValueError
        If an id is not an asset of the model ("risk_model: missing assets:
        ..."), listing the first five and then "(+N more)".

    Examples
    --------
    >>> import numpy as np
    >>> from opoise import synthetic_data
    >>> from opoise.risk import FactorRisk
    >>> data = synthetic_data()
    >>> risk = FactorRisk(data.risk_model, data.universe.ids())
    >>> x = np.full(risk.n, 1.0 / risk.n)
    >>> bool(np.isclose(np.linalg.norm(risk.parts(x)) ** 2, x @ risk.sigma_times(x)))
    True
    """

    def __init__(self, risk_model: FactorRiskModel, ids: Sequence[str] | None = None) -> None:
        """Slice the model arrays to the rows of ids, in that order."""
        self.risk_model = risk_model
        self.ids = list(risk_model.asset_ids) if ids is None else list(ids)
        exposures, factor_covariance, specific_variance = risk_model.arrays()
        row_of = {asset_id: row for row, asset_id in enumerate(risk_model.asset_ids)}
        missing = [asset_id for asset_id in self.ids if asset_id not in row_of]
        if missing:
            message = f"risk_model: missing assets: {', '.join(missing[:5])}"
            if len(missing) > 5:
                message += f" (+{len(missing) - 5} more)"
            raise ValueError(message)
        rows = np.fromiter((row_of[asset_id] for asset_id in self.ids), dtype=int, count=len(self.ids))
        self.B = exposures[rows]
        self.F = factor_covariance
        self.d = specific_variance[rows]

    @property
    def n(self) -> int:
        """Number of assets (rows)."""
        return len(self.ids)

    @cached_property
    def LtBt(self) -> np.ndarray:
        """L-transpose times B-transpose, shape (k, n); F = L L-transpose by eigh, negative eigenvalues clipped."""
        eigenvalues, eigenvectors = np.linalg.eigh(self.F)
        factor_root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        return factor_root.T @ self.B.T

    @cached_property
    def sqrt_d(self) -> np.ndarray:
        """Square roots of the specific variances, shape (n,)."""
        return np.sqrt(self.d)

    @cached_property
    def variance(self) -> np.ndarray:
        """Diagonal of Sigma in factor form, shape (n,)."""
        return np.sum(self.LtBt**2, axis=0) + self.d

    def factor_root(self, factors: list[str] | None = None) -> np.ndarray:
        """Return the matrix whose product with x is the factor block of the risk parts.

        Without factors it is LtBt. With factors it is L_S-transpose
        B_S-transpose, with L_S the eigen-factor of the covariance sub-block
        F_SS of the selection (a second eigh, not a slice of LtBt), so the
        squared norm of its product with x is x-transpose B_S F_SS
        B_S-transpose x.

        Parameters
        ----------
        factors : list of str or None
            Group names or factor ids of the model, or None for every factor.

        Returns
        -------
        numpy.ndarray
            Shape (k, n) without factors, (len(S), n) with them.

        Raises
        ------
        ValueError
            From FactorRiskModel.select_factors if an entry is unknown or a
            factor is selected twice.
        """
        if factors is None:
            return self.LtBt
        positions = self.risk_model.select_factors(factors)
        block = self.F[np.ix_(positions, positions)]
        eigenvalues, eigenvectors = np.linalg.eigh(block)
        root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        return root.T @ self.B[:, positions].T

    @overload
    def parts(
        self,
        x: np.ndarray,
        measure: str = ...,
        factors: list[str] | None = ...,
        weights: Mapping[Literal["factor", "specific"], float] | None = ...,
    ) -> np.ndarray: ...

    @overload
    def parts(
        self,
        x: cp.Expression,
        measure: str = ...,
        factors: list[str] | None = ...,
        weights: Mapping[Literal["factor", "specific"], float] | None = ...,
    ) -> cp.Expression: ...

    def parts(self, x, measure="total", factors=None, weights=None):
        """Return the risk parts of x: the vector whose 2-norm is the risk.

        Without factors and weights the parts are [LtBt x; sqrt(d) times x]
        for "total", the first block for "factor" and the second for
        "specific". With factors or weights they stack sqrt(a) times the
        factor root of the selection applied to x and sqrt(b) times sqrt(d)
        times x, so the squared norm is a times the factor variance of the
        selection plus b times the specific variance, with (a, b) = weights,
        or (1, 0) for measure "factor" and (1, 1) for "total". These are the
        semantics of RiskCap and RiskStdTerm; the arguments are not
        validated here (the models and portfolio_risk validate them).

        Parameters
        ----------
        x : numpy.ndarray or cvxpy.Expression
            Weights or active weights in the order of ids, shape (n,). A numpy
            array gives a numpy array; anything else is treated as a cvxpy
            expression and gives a cvxpy expression.
        measure : str
            "total", "factor" or "specific".
        factors : list of str or None
            Group names or factor ids selecting a factor sub-block.
        weights : mapping of str to float or None
            Weights on variance, keys "factor" and "specific".

        Returns
        -------
        numpy.ndarray or cvxpy.Expression
            The risk parts; numpy for a numpy x.

        Raises
        ------
        ValueError
            If measure is not one of the three names ("unknown measure
            '<measure>'"), or from FactorRiskModel.select_factors.
        """
        stack, scale = _operations(x)
        if factors is None and weights is None:
            if measure == "total":
                return stack([self.LtBt @ x, scale(self.sqrt_d, x)])
            if measure == "factor":
                return self.LtBt @ x
            if measure == "specific":
                return scale(self.sqrt_d, x)
            raise ValueError(f"unknown measure '{measure}'")
        if weights is not None:
            factor_weight = float(weights["factor"])
            specific_weight = float(weights["specific"])
        else:
            factor_weight = 1.0
            specific_weight = 0.0 if measure == "factor" else 1.0
        blocks = []
        if factor_weight > 0:
            blocks.append(np.sqrt(factor_weight) * (self.factor_root(factors) @ x))
        if specific_weight > 0:
            blocks.append(scale(np.sqrt(specific_weight) * self.sqrt_d, x))
        return stack(blocks)

    def sigma_times(self, v: np.ndarray) -> np.ndarray:
        """Return Sigma v in factor form, B (F (B-transpose v)) + d times v, shape (n,)."""
        return self.B @ (self.F @ (self.B.T @ v)) + self.d * v

    def report(self, x: np.ndarray, assets: list[Asset] | None = None) -> RiskReport:
        """Decompose the risk of x into Euler contributions.

        Asset contributions x_i (Sigma x)_i / sigma, factor contributions
        y_f (F y)_f / sigma with y = B-transpose x, and the specific
        contribution (sum of d_i x_i^2) / sigma each sum to the total risk
        sigma; all zero when sigma is zero. Group contributions sum their
        assets, with assets lacking the attribute under UNASSIGNED; named
        factor groups get their stand-alone risk and Euler contribution.

        Parameters
        ----------
        x : numpy.ndarray
            Weights or active weights in the order of ids, shape (n,).
        assets : list of Asset or None
            The assets of ids, in the same order, whose attributes define
            by_group; None leaves by_group empty.

        Returns
        -------
        RiskReport
            The decomposition.
        """
        exposures, factor_covariance, specific_variance = self.B, self.F, self.d
        factor_ids = self.risk_model.factor_ids
        ids = self.ids
        y = exposures.T @ x
        factor_loading = factor_covariance @ y
        factor_variance = float(y @ factor_loading)
        specific_variance_total = float(np.sum(specific_variance * x * x))
        variance = factor_variance + specific_variance_total
        total_risk = float(np.sqrt(variance)) if variance > 0.0 else 0.0
        if total_risk > 0.0:
            contributions = x * (exposures @ factor_loading + specific_variance * x) / total_risk
            by_factor_values = y * factor_loading / total_risk
            specific_contribution = specific_variance_total / total_risk
        else:
            contributions = np.zeros_like(x)
            by_factor_values = np.zeros_like(y)
            specific_contribution = 0.0
        by_asset = {asset_id: float(value) for asset_id, value in zip(ids, contributions)}
        by_factor = {factor_id: float(value) for factor_id, value in zip(factor_ids, by_factor_values)}
        by_group: dict[str, dict[str, float]] = {}
        if assets is not None:
            attribute_names: list[str] = []
            for asset in assets:
                for attribute in asset.attributes:
                    if attribute not in attribute_names:
                        attribute_names.append(attribute)
            for attribute in attribute_names:
                labels: dict[str, float] = {}
                for asset, value in zip(assets, contributions):
                    label = asset.attributes.get(attribute, UNASSIGNED)
                    labels[label] = labels.get(label, 0.0) + float(value)
                by_group[attribute] = labels
        factor_group_risk: dict[str, float] = {}
        by_factor_group: dict[str, float] = {}
        for group in self.risk_model.factor_groups:
            positions = self.risk_model.select_factors([group])
            y_group = y[positions]
            group_variance = float(y_group @ factor_covariance[np.ix_(positions, positions)] @ y_group)
            factor_group_risk[group] = float(np.sqrt(max(group_variance, 0.0)))
            by_factor_group[group] = float(np.sum(by_factor_values[positions]))
        return RiskReport(
            total_risk=total_risk,
            factor_risk=float(np.sqrt(max(factor_variance, 0.0))),
            specific_risk=float(np.sqrt(specific_variance_total)),
            factor_exposures={factor_id: float(value) for factor_id, value in zip(factor_ids, y)},
            by_factor=by_factor,
            specific_contribution=float(specific_contribution),
            by_asset=by_asset,
            by_group=by_group,
            factor_group_risk=factor_group_risk,
            by_factor_group=by_factor_group,
        )


def _vector(values: Mapping[str, float], ids: list[str], known: set[str], label: str) -> np.ndarray:
    """Turn a mapping into a float vector in the order of ids (missing = 0)."""
    for asset_id, value in values.items():
        if asset_id not in known:
            raise ValueError(f"{label}: unknown asset '{asset_id}'")
        if not math.isfinite(value):
            raise ValueError(f"{label}: weight of '{asset_id}' is not finite")
    return np.fromiter((values.get(asset_id, 0.0) for asset_id in ids), dtype=float, count=len(ids))


def _setup(
    risk_model: FactorRiskModel,
    portfolio: Mapping[str, float],
    benchmark: Mapping[str, float] | None,
    universe: Universe | None,
) -> tuple[FactorRisk, np.ndarray]:
    """Return the FactorRisk of the evaluation and the (active) weight vector."""
    if universe is not None:
        ids = universe.ids()
        known = set(ids)
    else:
        referenced = set(portfolio) | set(benchmark or {})
        ids = [asset_id for asset_id in risk_model.asset_ids if asset_id in referenced]
        known = set(risk_model.asset_ids)
    w = _vector(portfolio, ids, known, "portfolio")
    x = w if benchmark is None else w - _vector(benchmark, ids, known, "benchmark")
    return FactorRisk(risk_model, ids), x


def _measure(
    measure: Measure | None,
    factors: list[str] | None,
    weights: Mapping[Literal["factor", "specific"], float] | None,
) -> str:
    """Apply the RiskCap rules to the selection arguments; return the measure."""
    if factors is not None and (isinstance(factors, str) or len(factors) == 0):
        raise ValueError("factors: expected a non-empty list of group names or factor ids")
    if weights is not None:
        for key, value in weights.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"weights: '{key}' must be a finite number >= 0")
    data: dict = {"factors": factors, "weights": weights}
    if measure is not None:
        data["measure"] = measure
    resolved = default_risk_measure(data).get("measure", "total")
    if resolved not in ("total", "factor", "specific"):
        raise ValueError(f"unknown measure '{resolved}'")
    check_risk_fields(resolved, factors, weights)
    return resolved


def portfolio_risk(
    risk_model: FactorRiskModel,
    portfolio: Mapping[str, float],
    /,
    *,
    benchmark: Mapping[str, float] | None = None,
    universe: Universe | None = None,
    measure: Measure | None = None,
    factors: list[str] | None = None,
    weights: Mapping[Literal["factor", "specific"], float] | None = None,
) -> float:
    """Return the risk of a portfolio as the optimizer measures it.

    The value is the 2-norm of FactorRisk.parts, the expression RiskCap
    bounds and RiskStdTerm minimises (RiskTerm minimises its square), so a
    solved portfolio evaluates to the same number the solver saw. measure,
    factors and weights take the values and rules of the RiskCap and
    RiskStdTerm fields of the same names; a benchmark gives the active risk
    (tracking error), as active=True does on those models.

    Parameters
    ----------
    risk_model : FactorRiskModel
        The factor risk model.
    portfolio : mapping of str to float
        Weights as fractions of NAV keyed by asset id; ids not in the mapping
        have weight zero.
    benchmark : mapping of str to float or None
        Benchmark weights; when given, the risk of portfolio minus benchmark.
    universe : Universe or None
        Assets and order of the evaluation, as a problem's universe; None for
        the assets named in portfolio and benchmark, in risk-model order.
    measure : {"total", "factor", "specific"} or None
        None means "factor" when factors is given without weights, else
        "total".
    factors : list of str or None
        Group names or factor ids: the risk of that factor sub-block, with its
        own covariance block.
    weights : mapping of str to float or None
        Weights on variance, keys "factor" and "specific": the risk is
        sqrt(a * factor variance + b * specific variance).

    Returns
    -------
    float
        The risk, a standard deviation in the units of the model.

    Raises
    ------
    ValueError
        For an id that is not an asset of the universe, or of the model
        without a universe ("portfolio: unknown asset '<id>'", "benchmark:
        unknown asset '<id>'"), a non-finite weight ("portfolio: weight of
        '<id>' is not finite"), a universe asset missing from the model
        ("risk_model: missing assets: ..."), an empty or string factors
        ("factors: expected a non-empty list of group names or factor ids"),
        a negative or non-finite variance weight ("weights: '<key>' must be a
        finite number >= 0"), an unknown measure ("unknown measure
        '<measure>'"), any message of the RiskCap field rules ("weights
        requires measure 'total'", "weights: expected the keys 'factor' and
        'specific'", "weights: at least one weight must be positive",
        "factors requires measure 'factor' or 'total'", "factors has no
        effect with a factor weight of 0") and from
        FactorRiskModel.select_factors ("unknown factor or factor group
        '<entry>'", "factor '<id>' is selected twice").

    Examples
    --------
    >>> from opoise import portfolio_risk, synthetic_data
    >>> data = synthetic_data()
    >>> holdings = {"A000": 0.5, "A001": 0.5}
    >>> portfolio_risk(data.risk_model, holdings) > 0
    True
    >>> te = portfolio_risk(data.risk_model, holdings, benchmark=data.benchmark)
    """
    resolved = _measure(measure, factors, weights)
    risk, x = _setup(risk_model, portfolio, benchmark, universe)
    return float(np.linalg.norm(risk.parts(x, resolved, factors, weights)))


def portfolio_risk_report(
    risk_model: FactorRiskModel,
    portfolio: Mapping[str, float],
    /,
    *,
    benchmark: Mapping[str, float] | None = None,
    universe: Universe | None = None,
) -> RiskReport:
    """Decompose the risk of a portfolio into Euler contributions, without a problem.

    The report is the one risk_report returns, computed by the same code:
    total, factor and specific risk, factor exposures and Euler
    contributions by factor, asset, group and factor group. Grouping
    attributes come from universe; without one, by_group is empty and the
    assets are those named in portfolio and benchmark, in risk-model order.

    Parameters
    ----------
    risk_model : FactorRiskModel
        The factor risk model.
    portfolio : mapping of str to float
        Weights as fractions of NAV keyed by asset id; ids not in the mapping
        have weight zero.
    benchmark : mapping of str to float or None
        Benchmark weights; when given, the report is on the active weights.
    universe : Universe or None
        Assets, order and grouping attributes, as a problem's universe.

    Returns
    -------
    RiskReport
        The decomposition; total_risk equals portfolio_risk with the same
        arguments up to rounding (below 1e-15 relative, measured).

    Raises
    ------
    ValueError
        As portfolio_risk for the portfolio, benchmark and universe arguments.

    Examples
    --------
    >>> from opoise import portfolio_risk_report, synthetic_data
    >>> data = synthetic_data()
    >>> report = portfolio_risk_report(data.risk_model, data.benchmark, universe=data.universe)
    >>> round(sum(report.by_asset.values()) - report.total_risk, 12) == 0.0
    True
    """
    risk, x = _setup(risk_model, portfolio, benchmark, universe)
    return risk.report(x, None if universe is None else universe.assets)
