"""Core problem models: assets, universe, risk model, settings and problem.

All models are frozen pydantic models with extra="forbid" and allow_inf_nan=False,
so a typo or a non-finite number fails at construction instead of silently
changing the optimisation. Cross-field errors are raised as ValueError inside
after-validators, so callers see pydantic.ValidationError with the message
quoted in the Raises sections.
"""
from __future__ import annotations

from typing import Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .alpha import AlphaSignal
from .constraints import (
    CONSTRAINTS,
    AssetBounds,
    BetaBounds,
    Cardinality,
    Constraint,
    ConstraintBase,
    FactorExposureBounds,
    GroupBounds,
    GroupCardinality,
    GroupRiskCap,
    GroupRiskShareCap,
    LinearBounds,
    MinHolding,
    MinTradeSize,
    RiskCap,
    RoundLots,
    TradeBounds,
)
from .costs import TransactionCostModel
from .objectives import OBJECTIVES, ObjectiveTerm, RiskStdTerm
from .registry import dispatch

UNASSIGNED = "UNASSIGNED"
"""Report label for assets that do not carry a grouped attribute; reserved."""

_CONFIG = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def _duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    dup: list[str] = []
    for value in values:
        if value in seen and value not in dup:
            dup.append(value)
        seen.add(value)
    return dup


class Asset(BaseModel):
    """One investable asset: an id and free-form string attributes.

    Attributes
    ----------
    id : str
        Unique asset id, 1-64 characters excluding whitespace and brackets
        (row labels are written as name[id]).
    attributes : dict of str to str
        Grouping attributes such as sector or country. A value may not be
        "UNASSIGNED", which is reserved as a report label.

    Raises
    ------
    pydantic.ValidationError
        If the id is malformed or an attribute value is "UNASSIGNED"
        ("attribute '<key>': value 'UNASSIGNED' is reserved").
    """

    model_config = _CONFIG

    id: str = Field(pattern=r"^[^\s\[\]]{1,64}$")
    attributes: dict[str, str] = {}

    @model_validator(mode="after")
    def _validate(self) -> Asset:
        for key, value in self.attributes.items():
            if value == UNASSIGNED:
                raise ValueError(f"attribute '{key}': value 'UNASSIGNED' is reserved")
        return self


class Universe(BaseModel):
    """The ordered list of assets a problem invests in.

    Attributes
    ----------
    assets : list of Asset
        At least one asset; the order defines the weight order everywhere.

    Raises
    ------
    pydantic.ValidationError
        If the list is empty or an asset id repeats ("duplicate asset id(s): ...").
    """

    model_config = _CONFIG

    assets: list[Asset] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate(self) -> Universe:
        dup = _duplicates([asset.id for asset in self.assets])
        if dup:
            raise ValueError(f"duplicate asset id(s): {', '.join(dup[:5])}")
        return self

    def ids(self) -> list[str]:
        """Return the asset ids in universe order.

        Returns
        -------
        list of str
            Asset ids in universe order.
        """
        return [asset.id for asset in self.assets]


class FactorRiskModel(BaseModel):
    """A factor risk model: exposures, factor covariance, specific variance.

    The covariance of the asset returns is Sigma = B F B-transpose + diag(d)
    on the rows of the model; risk is the standard deviation in the units of
    the covariance. The model may cover more assets than a problem's universe.

    Attributes
    ----------
    asset_ids : list of str
        Row labels, at least one, unique.
    factor_ids : list of str
        Column and factor-covariance labels, at least one, unique.
    exposures : list of list of float
        B, shape (n_assets, n_factors).
    factor_covariance : list of list of float
        F, shape (n_factors, n_factors), symmetric and positive semidefinite.
    specific_variance : list of float
        d, one non-negative value per asset.
    factor_groups : dict of str to list of str
        Named groups of factor ids, empty by default. Groups are disjoint,
        non-empty, have non-empty names that are not factor ids of the model
        and name only factors of the model. A group is a shortcut for its
        factors in a risk cap selection and a reporting unit of the risk
        report; the dict order is the report order.

    Raises
    ------
    pydantic.ValidationError
        On duplicate ids, a wrong shape ("exposures: expected {n}x{k}",
        "factor_covariance: expected {k}x{k}", "specific_variance: expected
        {n} values"), a negative specific variance ("specific_variance must be
        >= 0"), an asymmetric factor covariance ("factor_covariance is not
        symmetric") or an indefinite one ("factor_covariance is not positive
        semidefinite (min eigenvalue ...)"), or on factor groups: an empty
        name ("factor_groups: a group name must not be empty"), a name equal
        to a factor id ("factor_groups: group '<name>' has the name of a
        factor"), an empty group ("factor_groups: group '<name>' is empty"),
        a member that is not a factor ("factor_groups: group '<name>': unknown
        factor '<id>'"), a repeated member ("factor_groups: group '<name>':
        duplicate factor '<id>'"), a factor in two groups ("factor_groups:
        factor '<id>' is in groups '<a>' and '<b>'") or a group value that is
        not a list of strings ("Input should be a valid list").
    """

    model_config = _CONFIG

    asset_ids: list[str] = Field(min_length=1)
    factor_ids: list[str] = Field(min_length=1)
    exposures: list[list[float]]
    factor_covariance: list[list[float]]
    specific_variance: list[float]
    factor_groups: dict[str, list[str]] = Field(default={}, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def _validate(self) -> FactorRiskModel:
        n, k = len(self.asset_ids), len(self.factor_ids)
        dup = _duplicates(self.asset_ids)
        if dup:
            raise ValueError(f"duplicate asset id(s): {', '.join(dup[:5])}")
        dup = _duplicates(self.factor_ids)
        if dup:
            raise ValueError(f"duplicate factor id(s): {', '.join(dup[:5])}")
        if len(self.exposures) != n or any(len(row) != k for row in self.exposures):
            raise ValueError(f"exposures: expected {n}x{k}")
        if len(self.factor_covariance) != k or any(len(row) != k for row in self.factor_covariance):
            raise ValueError(f"factor_covariance: expected {k}x{k}")
        if len(self.specific_variance) != n:
            raise ValueError(f"specific_variance: expected {n} values")
        if any(value < 0 for value in self.specific_variance):
            raise ValueError("specific_variance must be >= 0")
        covariance = np.asarray(self.factor_covariance, dtype=float)
        scale = max(1.0, float(np.abs(covariance).max()))
        if float(np.abs(covariance - covariance.T).max()) > 1e-10 * scale:
            raise ValueError("factor_covariance is not symmetric")
        eigenvalues = np.linalg.eigvalsh((covariance + covariance.T) / 2)
        if float(eigenvalues.min()) < -1e-10 * max(1.0, float(eigenvalues.max())):
            raise ValueError(
                "factor_covariance is not positive semidefinite "
                f"(min eigenvalue {float(eigenvalues.min()):.3g})"
            )
        if self.factor_groups:
            known = set(self.factor_ids)
            owner: dict[str, str] = {}
            for group, members in self.factor_groups.items():
                if not group:
                    raise ValueError("factor_groups: a group name must not be empty")
                if group in known:
                    raise ValueError(f"factor_groups: group '{group}' has the name of a factor")
                if not members:
                    raise ValueError(f"factor_groups: group '{group}' is empty")
                for factor_id in members:
                    if factor_id not in known:
                        raise ValueError(f"factor_groups: group '{group}': unknown factor '{factor_id}'")
                    if factor_id in owner:
                        if owner[factor_id] == group:
                            raise ValueError(
                                f"factor_groups: group '{group}': duplicate factor '{factor_id}'"
                            )
                        raise ValueError(
                            f"factor_groups: factor '{factor_id}' is in groups"
                            f" '{owner[factor_id]}' and '{group}'"
                        )
                    owner[factor_id] = group
        return self

    def select_factors(self, entries: list[str]) -> list[int]:
        """Return the factor positions a list of group names and factor ids selects.

        An entry is a group name, which expands to every member of the group, or
        a factor id of the model. Groups are disjoint, so a selection is a set
        of factors and its positions are sorted, which makes the order of the
        entries irrelevant to the compiled sub-block.

        Parameters
        ----------
        entries : list of str
            Group names and factor ids, in any order.

        Returns
        -------
        list of int
            Sorted positions in factor_ids order of the selected factors.

        Raises
        ------
        ValueError
            If an entry names neither a group nor a factor ("unknown factor or
            factor group '<entry>'"), or a factor is selected twice, through a
            repeated entry, a group and one of its members, or a repeated id
            ("factor '<id>' is selected twice").
        """
        position = {factor_id: index for index, factor_id in enumerate(self.factor_ids)}
        chosen: set[int] = set()
        for entry in entries:
            if entry in self.factor_groups:
                members = self.factor_groups[entry]
            elif entry in position:
                members = [entry]
            else:
                raise ValueError(f"unknown factor or factor group '{entry}'")
            for factor_id in members:
                if position[factor_id] in chosen:
                    raise ValueError(f"factor '{factor_id}' is selected twice")
                chosen.add(position[factor_id])
        return sorted(chosen)

    @classmethod
    def from_arrays(
        cls,
        asset_ids: list[str],
        factor_ids: list[str],
        exposures: np.ndarray,
        factor_covariance: np.ndarray,
        specific_variance: np.ndarray,
    ) -> FactorRiskModel:
        """Build a model from numpy arrays, storing plain Python floats.

        Parameters
        ----------
        asset_ids : list of str
            Row labels in array order.
        factor_ids : list of str
            Column and factor-covariance labels in array order.
        exposures : numpy.ndarray
            B, shape (n_assets, n_factors).
        factor_covariance : numpy.ndarray
            F, shape (n_factors, n_factors).
        specific_variance : numpy.ndarray
            d, shape (n_assets,).

        Returns
        -------
        FactorRiskModel
            The validated model with list-of-float fields.
        """
        return cls(
            asset_ids=list(asset_ids),
            factor_ids=list(factor_ids),
            exposures=np.asarray(exposures, dtype=float).tolist(),
            factor_covariance=np.asarray(factor_covariance, dtype=float).tolist(),
            specific_variance=np.asarray(specific_variance, dtype=float).tolist(),
        )

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return fresh float64 copies of the model arrays.

        Returns
        -------
        tuple of numpy.ndarray
            (B, F, d) with shapes (n_assets, n_factors), (n_factors,
            n_factors) and (n_assets,). Every call returns new arrays.
        """
        return (
            np.array(self.exposures, dtype=float),
            np.array(self.factor_covariance, dtype=float),
            np.array(self.specific_variance, dtype=float),
        )


class PostTrade(BaseModel):
    """Post-solve filter that removes trades smaller than a minimum size.

    The filter runs on the weights an optimal solve returned. A trade is the
    weight change against the initial holdings, w - w0, so without initial
    holdings it acts on the positions themselves.

    Attributes
    ----------
    min_trade : float
        Minimum size of a trade, a fraction of NAV; a trade whose absolute
        value is below it counts as small. Must be positive.
    mode : {"drop", "nearest", "resolve"}
        What happens to the small trades. "drop" sets each of them to zero and
        keeps every other weight, so constraint breaches and a budget gap are
        possible and reported. "nearest" moves the remaining trades as little
        as possible in the least-squares sense to satisfy the constraints
        again. "resolve" solves the problem again with the small trades held at
        zero, so the remaining trades follow the original objective.
    max_iter : int
        Maximum number of solves of "nearest" and "resolve"; a re-solve can
        shrink another trade below min_trade, which is then held at zero on the
        next pass. Must be an integer of at least 1. Ignored by "drop".

    Raises
    ------
    pydantic.ValidationError
        If min_trade is not positive ("Input should be greater than 0") or not
        finite ("Input should be a finite number"), if mode is not one of the
        three names ("Input should be 'drop', 'nearest' or 'resolve'"), if
        max_iter is not a strict integer of at least 1 ("Input should be a
        valid integer", "Input should be greater than or equal to 1"), or if
        an unknown key is given ("Extra inputs are not permitted").
    """

    model_config = _CONFIG

    min_trade: float = Field(gt=0)
    mode: Literal["drop", "nearest", "resolve"]
    max_iter: int = Field(default=10, ge=1, strict=True)


class MipSettings(BaseModel):
    """Settings for the mixed-integer solver stage.

    A problem with a discrete constraint (Cardinality, MinHolding, ...) is
    first solved by a mixed-integer solver (SCIP), then polished: the discrete
    pattern is fixed and the remaining convex problem is re-solved by the
    continuous solver.

    Attributes
    ----------
    solver : str
        Mixed-integer solver; only "SCIP" is supported.
    method : str
        "exact" for branch-and-bound (needs SCIP), "heuristic" for the
        solver-free relax-and-fix method.
    time_limit : float or None
        Wall-clock seconds per mixed-integer solve; None means no limit.
    gap : float
        Relative optimality gap at which the solver may stop; 1e-4 means
        stop within 0.01 % of the bound.
    polish : bool
        Fix the discrete pattern and re-solve with the continuous solver;
        gives accurate weights and conditional duals. For the heuristic
        method, the heuristic always ends on a continuous solve with the
        pattern fixed, so `polish` is ignored and `MipReport.polished` is True.
    options : dict
        SCIP parameters passed through, e.g. {"limits/nodes": 1000}.
    max_iter : int
        Maximum fix passes for the heuristic method.
    """

    model_config = _CONFIG

    solver: Literal["SCIP"] = "SCIP"
    method: Literal["exact", "heuristic"] = "exact"
    time_limit: float | None = Field(default=60.0, gt=0)
    gap: float = Field(default=1e-4, ge=0)
    polish: bool = True
    options: dict[str, bool | int | float | str] = {}
    max_iter: int = Field(default=10, ge=1, strict=True)


class SolverSettings(BaseModel):
    """Solver choice and tolerances.

    Attributes
    ----------
    solver : str
        "CLARABEL" (default), "OSQP", "SCS" or "MOSEK".
    solver_options : dict
        Passed unchanged to the solver, e.g. tol_gap_abs / tol_feas for
        Clarabel, eps_abs / max_iter for OSQP, eps_abs / max_iters for SCS.
    verbose : bool
        Ask the solver for its log.
    binding_tol : float
        Absolute tolerance for a row to count as binding when the bound is at
        most 1 in size, relative above it; lower it for very small bounds.
    diagnose_infeasibility : bool
        Search for a minimal conflicting constraint set when a problem is
        infeasible.
    sca_max_iterations : int
        Maximum number of subproblems for the sequential convex approximation
        of share-of-risk caps; running out turns the result into
        optimal_inaccurate with converged False.
    sca_tol : float
        Largest maximum weight change between two share-of-risk iterations
        that counts as converged.
    hierarchy_tol : float
        Tolerance of the priority levels: a level's total violation may exceed
        its optimum by hierarchy_tol * max(1, optimum) once the levels below it
        are solved.
    post_trade : PostTrade or None
        Optional filter that removes trades smaller than a minimum size after
        the solve; None (the default) solves the problem as stated. The result
        then also carries a PostTradeReport, and its main fields stay those of
        the unfiltered optimum.
    """

    model_config = _CONFIG

    solver: Literal["CLARABEL", "OSQP", "SCS", "MOSEK"] = "CLARABEL"
    solver_options: dict[str, bool | int | float | str] = {}
    verbose: bool = False
    binding_tol: float = Field(default=1e-5, gt=0)
    diagnose_infeasibility: bool = True
    sca_max_iterations: int = Field(default=50, ge=1)
    sca_tol: float = Field(default=1e-6, gt=0)
    hierarchy_tol: float = Field(default=1e-6, gt=0)
    post_trade: PostTrade | None = Field(default=None, exclude_if=lambda value: value is None)
    mip: MipSettings | None = Field(default=None, exclude_if=lambda value: value is None)


class Problem(BaseModel):
    """One declarative portfolio construction problem.

    Immutability is shallow: fields cannot be reassigned, but the contents of
    list and dict fields are not frozen, so do not mutate them after
    construction.

    Attributes
    ----------
    universe : Universe
        Assets and their attributes; defines weight order.
    risk_model : FactorRiskModel
        Must cover every universe asset (it may cover more).
    initial_holdings : dict of str to float
        Weights held before trading, fractions of NAV; missing assets are 0.
    benchmark : dict of str to float or None
        Benchmark weights on the universe, required by active terms and
        benchmark-relative constraints; its predicted variance must be positive.
    objective : list of ObjectiveTerm
        At least one term.
    constraints : list of Constraint
        Any of the constraint models; names must be unique.
    settings : SolverSettings
        Solver choice, options and tolerances.
    alpha : AlphaSignal or None
        Expected returns per asset; None without an alpha signal.
    transaction_costs : TransactionCostModel or None
        Per-asset transaction cost coefficients; None without a cost model.

    Raises
    ------
    pydantic.ValidationError
        On a risk model that misses universe assets ("risk_model: missing
        assets: ..."), unknown ids in holdings, benchmark, per-asset bounds,
        linear coefficients or constraints ("...: unknown asset '<id>'"), a
        benchmark with zero predicted variance ("benchmark: predicted variance
        is zero ..."), an active objective term or benchmark-relative
        constraint without a benchmark ("... requires a benchmark"), duplicate
        constraint names ("duplicate constraint name '<name>'"), an attribute
        set on no asset ("constraint '<name>': attribute '<attr>' is not set
        on any asset"), unknown group or factor labels ("...: unknown group
        '<g>'", "...: unknown factor '<f>'"), a share-of-risk cap next to a
        soft constraint ("share-of-risk caps cannot be combined with soft or
        prioritised constraints (constraint '<name>')"), a risk cap whose
        factor selection names an unknown group or factor or selects one twice
        ("constraint '<name>': unknown factor or factor group '<entry>'",
        "constraint '<name>': factor '<id>' is selected twice") and a
        constraint named post_trade_fixed while settings.post_trade is set
        ("constraint name 'post_trade_fixed' is reserved for the post-trade
        filter"). A ``RiskStdTerm`` whose ``factors`` selection names an
        unknown group or factor or selects one twice raises "objective term
        <i> (risk_std): unknown factor or factor group '<entry>'", "objective
        term <i> (risk_std): factor '<id>' is selected twice".
        An alpha signal with an unknown asset id raises "alpha:
        unknown asset '<id>'"; an alpha signal whose ids do not cover every
        universe asset with ``missing="error"`` raises "alpha: missing assets:
        ..."; and an objective term whose ``requires_alpha`` class variable is
        true without ``problem.alpha`` raises "objective term <i> (<type>)
        requires problem.alpha". An ``EpoTerm`` whose ``anchor`` is
        ``"benchmark"`` without ``problem.benchmark`` raises "objective term
        <i> (<type>) anchor 'benchmark' requires a benchmark"; an ``EpoTerm``
        alongside an ``AlphaTerm`` in the same objective raises "objective
        term <i> (epo) already contains the alpha; remove the alpha term". An
        ``AlphaUncertaintyTerm`` with ``omega="signal"`` while
        ``problem.alpha.uncertainty`` is ``None`` raises "objective term <i>
        (<type>) omega 'signal' requires alpha.uncertainty; use
        omega="diagonal" or "risk" if the signal has no standard errors".
        A transaction cost model with an unknown asset id in ``per_asset``
        raises "transaction_costs: unknown asset '<id>'"; a model with
        ``default=None`` whose ``per_asset`` does not cover every universe
        asset raises "transaction_costs: missing assets: ..."; and an
        objective term whose ``requires_transaction_costs`` class variable is
        true without ``problem.transaction_costs`` raises "objective term
        <i> (<type>) requires problem.transaction_costs"; and a constraint
        whose ``requires_transaction_costs`` class variable is true without
        ``problem.transaction_costs`` raises "constraint '<name>' requires
        problem.transaction_costs".
    """

    model_config = _CONFIG

    universe: Universe
    risk_model: FactorRiskModel
    initial_holdings: dict[str, float] = {}
    benchmark: dict[str, float] | None = None
    objective: list[ObjectiveTerm] = Field(min_length=1)
    constraints: list[Constraint] = []
    settings: SolverSettings = SolverSettings()
    alpha: AlphaSignal | None = Field(default=None, exclude_if=lambda value: value is None)
    transaction_costs: TransactionCostModel | None = Field(default=None, exclude_if=lambda value: value is None)

    @field_validator("constraints", mode="before")
    @classmethod
    def _dispatch_constraints(cls, value):
        """Turn the dicts of a document into the registered constraint classes."""
        return dispatch(value, CONSTRAINTS)

    @field_validator("objective", mode="before")
    @classmethod
    def _dispatch_objective(cls, value):
        """Turn the dicts of a document into the registered objective classes."""
        return dispatch(value, OBJECTIVES)

    @model_validator(mode="after")
    def _validate(self) -> Problem:
        ids = self.universe.ids()
        id_set = set(ids)
        row_of = {asset_id: row for row, asset_id in enumerate(self.risk_model.asset_ids)}
        missing = [asset_id for asset_id in ids if asset_id not in row_of]
        if missing:
            message = f"risk_model: missing assets: {', '.join(missing[:5])}"
            if len(missing) > 5:
                message += f" (+{len(missing) - 5} more)"
            raise ValueError(message)
        for asset_id in self.initial_holdings:
            if asset_id not in id_set:
                raise ValueError(f"initial_holdings: unknown asset '{asset_id}'")
        if self.benchmark is not None:
            for asset_id in self.benchmark:
                if asset_id not in id_set:
                    raise ValueError(f"benchmark: unknown asset '{asset_id}'")
            exposures, factor_covariance, specific_variance = self.risk_model.arrays()
            rows = np.fromiter((row_of[asset_id] for asset_id in ids), dtype=int, count=len(ids))
            benchmark = np.fromiter(
                (self.benchmark.get(asset_id, 0.0) for asset_id in ids), dtype=float, count=len(ids)
            )
            loadings = exposures[rows].T @ benchmark
            variance = float(
                loadings @ factor_covariance @ loadings + np.sum(specific_variance[rows] * benchmark * benchmark)
            )
            if variance <= 0.0:
                raise ValueError("benchmark: predicted variance is zero (empty, all-zero or riskless benchmark)")
        if self.alpha is not None:
            for asset_id in self.alpha.values:
                if asset_id not in id_set:
                    raise ValueError(f"alpha: unknown asset '{asset_id}'")
            if self.alpha.missing == "error":
                missing = [asset_id for asset_id in ids if asset_id not in self.alpha.values]
                if missing:
                    message = f"alpha: missing assets: {', '.join(missing[:5])}"
                    if len(missing) > 5:
                        message += f" (+{len(missing) - 5} more)"
                    raise ValueError(message)
        if self.transaction_costs is not None:
            for asset_id in self.transaction_costs.per_asset:
                if asset_id not in id_set:
                    raise ValueError(f"transaction_costs: unknown asset '{asset_id}'")
            if self.transaction_costs.default is None:
                missing = [asset_id for asset_id in ids if asset_id not in self.transaction_costs.per_asset]
                if missing:
                    message = f"transaction_costs: missing assets: {', '.join(missing[:5])}"
                    if len(missing) > 5:
                        message += f" (+{len(missing) - 5} more)"
                    raise ValueError(message)
        for index, term in enumerate(self.objective):
            if getattr(term, "active", False) and self.benchmark is None:
                raise ValueError(f"objective term {index} (active risk) requires a benchmark")
            if getattr(term, "requires_alpha", False) and self.alpha is None:
                raise ValueError(f"objective term {index} ({term.type}) requires problem.alpha")
            if getattr(term, "anchor", "none") == "benchmark" and self.benchmark is None:
                raise ValueError(f"objective term {index} ({term.type}) anchor 'benchmark' requires a benchmark")
            if getattr(term, "omega", None) == "signal" and self.alpha is not None and self.alpha.uncertainty is None:
                raise ValueError(
                    f"objective term {index} ({term.type}) omega 'signal' requires alpha.uncertainty; "
                    'use omega="diagonal" or "risk" if the signal has no standard errors'
                )
            if getattr(term, "requires_transaction_costs", False) and self.transaction_costs is None:
                raise ValueError(f"objective term {index} ({term.type}) requires problem.transaction_costs")
            if isinstance(term, RiskStdTerm) and term.factors is not None:
                try:
                    self.risk_model.select_factors(term.factors)
                except ValueError as error:
                    raise ValueError(f"objective term {index} ({term.type}): {error}") from None
        epo = [index for index, term in enumerate(self.objective) if term.type == "epo"]
        if epo and any(term.type == "alpha" for term in self.objective):
            raise ValueError(f"objective term {epo[0]} (epo) already contains the alpha; remove the alpha term")
        factor_ids = set(self.risk_model.factor_ids)
        seen: set[str] = set()
        has_share_cap = any(constraint.requires_sca for constraint in self.constraints)
        for constraint in self.constraints:
            if constraint.name in seen:
                raise ValueError(f"duplicate constraint name '{constraint.name}'")
            seen.add(constraint.name)
            if self.settings.post_trade is not None and constraint.name == "post_trade_fixed":
                raise ValueError(
                    "constraint name 'post_trade_fixed' is reserved for the post-trade filter"
                )
            # shortcut: soft and priority rows are refused next to share-of-risk caps; revisit when a user needs both
            if has_share_cap and (constraint.soft is not None or constraint.priority is not None):
                raise ValueError(
                    "share-of-risk caps cannot be combined with soft or prioritised constraints "
                    f"(constraint '{constraint.name}')"
                )
            if self.benchmark is None and (isinstance(constraint, BetaBounds) or getattr(constraint, "active", False)):
                raise ValueError(f"constraint '{constraint.name}' requires a benchmark")
            if getattr(constraint, "requires_transaction_costs", False) and self.transaction_costs is None:
                raise ValueError(f"constraint '{constraint.name}' requires problem.transaction_costs")
            if isinstance(constraint, (GroupBounds, GroupRiskCap, GroupRiskShareCap)):
                labels = {
                    asset.attributes[constraint.attribute]
                    for asset in self.universe.assets
                    if constraint.attribute in asset.attributes
                }
                if not labels:
                    raise ValueError(
                        f"constraint '{constraint.name}': attribute '{constraint.attribute}' is not set on any asset"
                    )
                keys = constraint.bounds if isinstance(constraint, GroupBounds) else constraint.caps
                for label in keys:
                    if label not in labels:
                        raise ValueError(f"constraint '{constraint.name}': unknown group '{label}'")
            if isinstance(constraint, RiskCap) and constraint.factors is not None:
                try:
                    self.risk_model.select_factors(constraint.factors)
                except ValueError as error:
                    raise ValueError(f"constraint '{constraint.name}': {error}") from None
            if isinstance(constraint, FactorExposureBounds):
                for factor_id in constraint.bounds:
                    if factor_id not in factor_ids:
                        raise ValueError(f"constraint '{constraint.name}': unknown factor '{factor_id}'")
            if isinstance(constraint, (AssetBounds, TradeBounds)):
                for asset_id in constraint.per_asset:
                    if asset_id not in id_set:
                        raise ValueError(f"constraint '{constraint.name}': unknown asset '{asset_id}'")
            if isinstance(constraint, LinearBounds):
                for asset_id in constraint.coefficients:
                    if asset_id not in id_set:
                        raise ValueError(f"constraint '{constraint.name}': unknown asset '{asset_id}'")
            # V1: unknown asset ids in discrete constraints
            if hasattr(constraint, "exclude"):
                for asset_id in cast(Cardinality, constraint).exclude:
                    if asset_id not in id_set:
                        raise ValueError(f"constraint '{constraint.name}': unknown asset '{asset_id}'")
            if hasattr(constraint, "per_asset") and getattr(constraint, "requires_integer", False):
                for asset_id in cast(MinHolding, constraint).per_asset:
                    if asset_id not in id_set:
                        raise ValueError(f"constraint '{constraint.name}': unknown asset '{asset_id}'")
            # V2: GroupCardinality joins the existing group checks
            if getattr(constraint, "type", None) == "group_cardinality":
                group_card = cast(GroupCardinality, constraint)
                labels = {
                    asset.attributes[group_card.attribute]
                    for asset in self.universe.assets
                    if group_card.attribute in asset.attributes
                }
                if not labels:
                    raise ValueError(
                        f"constraint '{constraint.name}': attribute '{group_card.attribute}' is not set on any asset"
                    )
                for label in group_card.bounds:
                    if label not in labels:
                        raise ValueError(f"constraint '{constraint.name}': unknown group '{label}'")
            # V4: share-of-risk caps cannot be combined with discrete constraints
            if has_share_cap and getattr(constraint, "requires_integer", False):
                raise ValueError(
                    f"share-of-risk caps cannot be combined with discrete constraints "
                    f"(constraint '{constraint.name}')"
                )
            # V6: reserved name mip_fixed
            if constraint.name == "mip_fixed" and any(
                getattr(c, "requires_integer", False) for c in self.constraints
            ):
                raise ValueError("constraint name 'mip_fixed' is reserved for discrete solves")
            # V8: post_trade + MinTradeSize
            if self.settings.post_trade is not None and getattr(constraint, "type", None) == "min_trade_size":
                raise ValueError(
                    f"settings.post_trade cannot be combined with a min_trade_size constraint "
                    f"('{constraint.name}'); the constraint already enforces the minimum in the solve"
                )
        # V9: at most one RoundLots constraint may cover any given asset.
        # Two lot sizes on the same asset would over-determine k.
        _lot_cover: dict[str, str] = {}  # asset_id -> first constraint name
        for constraint in self.constraints:
            if getattr(constraint, "type", None) != "round_lots":
                continue
            round_lots = cast(RoundLots, constraint)
            default_lot = getattr(constraint, "lot", None)
            for asset_id in ids:
                lot_val = round_lots.per_asset.get(asset_id, default_lot)
                if lot_val is not None and lot_val > 0:
                    if asset_id in _lot_cover:
                        raise ValueError(
                            f"asset '{asset_id}' is covered by more than one round_lots constraint "
                            f"('{_lot_cover[asset_id]}', '{constraint.name}')"
                        )
                    _lot_cover[asset_id] = constraint.name
        # V3: discrete constraints need finite weight bounds (big-M)
        # Check each discrete constraint's own covered set
        has_discrete = any(getattr(c, "requires_integer", False) for c in self.constraints)
        if has_discrete:
            from .constraints.discrete import weight_bounds as _weight_bounds
            lo, hi = _weight_bounds(self)
            id_to_pos = {asset_id: pos for pos, asset_id in enumerate(ids)}
            for constraint in self.constraints:
                if not getattr(constraint, "requires_integer", False):
                    continue
                ctype = getattr(constraint, "type", None)
                # Determine covered assets for this constraint
                if ctype == "min_holding" or ctype == "min_trade_size":
                    # Covered: assets with size > 0 (not exempt)
                    sized = cast(MinHolding | MinTradeSize, constraint)
                    covered_ids = [
                        aid for aid in ids
                        if sized.per_asset.get(aid, sized.size) > 0
                    ]
                elif ctype == "round_lots":
                    # Covered: lotted assets (lot default or per_asset override)
                    default_lot = getattr(constraint, "lot", None)
                    lotted = cast(RoundLots, constraint)
                    covered_ids = [
                        aid for aid in ids
                        if lotted.per_asset.get(aid, default_lot) is not None
                    ]
                elif ctype == "trade_count":
                    # Covered: all assets (counts all trades)
                    covered_ids = list(ids)
                elif ctype == "group_cardinality":
                    # Covered: assets carrying the attribute
                    grouped = cast(GroupCardinality, constraint)
                    covered_ids = [
                        aid for aid, asset in zip(ids, self.universe.assets)
                        if grouped.attribute in asset.attributes
                    ]
                else:
                    # Cardinality: covered = all minus exclude
                    exclude_set = set(getattr(constraint, "exclude", []))
                    covered_ids = [aid for aid in ids if aid not in exclude_set]
                # Check bounds on covered assets
                missing = []
                for asset_id in covered_ids:
                    i = id_to_pos[asset_id]
                    issues = []
                    if not np.isfinite(lo[i]):
                        issues.append("lower")
                    if not np.isfinite(hi[i]):
                        issues.append("upper")
                    if issues:
                        missing.append((asset_id, " and ".join(issues)))
                if missing:
                    shown = missing[:5]
                    parts = [f"{aid} ({sides})" for aid, sides in shown]
                    msg = (f"constraint '{constraint.name}' needs finite weight bounds "
                           f"on every asset it covers (big-M); "
                           f"missing: {', '.join(parts)}")
                    if len(missing) > 5:
                        msg += f" (+{len(missing) - 5} more)"
                    msg += "; add a hard AssetBounds or TradeBounds"
                    raise ValueError(msg)
        # V7: a lower name count needs a MinHolding covering every counted asset
        ids = self.universe.ids()
        covered: set[str] = set()
        for c in self.constraints:
            if getattr(c, "type", None) == "min_holding":
                min_holding = cast(MinHolding, c)
                for aid in ids:
                    if min_holding.per_asset.get(aid, min_holding.size) > 0:
                        covered.add(aid)
        for constraint in self.constraints:
            ctype = getattr(constraint, "type", None)
            cardinality = cast(Cardinality, constraint)
            if ctype == "cardinality" and cardinality.lower is not None and cardinality.lower > 0:
                exclude_set = set(getattr(constraint, "exclude", []))
                counted = [aid for aid in ids if aid not in exclude_set]
                uncovered = [aid for aid in counted if aid not in covered]
                if uncovered:
                    raise ValueError(
                        f"constraint '{constraint.name}': a lower name count needs a min_holding "
                        f"constraint covering every counted asset (a name at weight 0 would count as held)"
                    )
            elif ctype == "group_cardinality":
                group_card = cast(GroupCardinality, constraint)
                for label, cb in group_card.bounds.items():
                    if cb.lower is not None and cb.lower > 0:
                        counted = [
                            aid for aid, asset in zip(ids, self.universe.assets)
                            if asset.attributes.get(group_card.attribute) == label
                        ]
                        uncovered = [aid for aid in counted if aid not in covered]
                        if uncovered:
                            raise ValueError(
                                f"constraint '{constraint.name}': a lower name count needs a min_holding "
                                f"constraint covering every counted asset (a name at weight 0 would count as held)"
                            )
        return self

    def add_constraint(self, constraint: ConstraintBase | dict) -> Problem:
        """Return a new problem with one more constraint.

        Every validator of the problem runs again on the result, so a
        duplicate name or a constraint that conflicts with the data fails the
        same way as at construction.

        Parameters
        ----------
        constraint : ConstraintBase or dict
            The constraint to add; a dict names its type tag.

        Returns
        -------
        Problem
            A new validated problem; this one is unchanged.

        Raises
        ------
        pydantic.ValidationError
            If the constraint is invalid or conflicts with the problem.
        """
        data = {**self.model_dump(mode="python"), "constraints": [*self.constraints, constraint]}
        return Problem.model_validate(data)

    def remove_constraint(self, name: str) -> Problem:
        """Return a new problem without the constraint of that name.

        Parameters
        ----------
        name : str
            Name of the constraint to remove.

        Returns
        -------
        Problem
            A new validated problem; this one is unchanged.

        Raises
        ------
        ValueError
            If no constraint has that name ("no constraint named 'x'").
        """
        remaining = [constraint for constraint in self.constraints if constraint.name != name]
        if len(remaining) == len(self.constraints):
            raise ValueError(f"no constraint named '{name}'")
        data = {**self.model_dump(mode="python"), "constraints": remaining}
        return Problem.model_validate(data)
