"""Result models returned by a solve, and the risk and constraint reports.

The models here are frozen pydantic models with extra fields forbidden. They
carry plain data only: weights and trades as dicts keyed by asset id, risk
numbers as standard deviations in the units of the risk model, and one report
row per compiled constraint row. Result models allow non-finite numbers only so
a report can represent a slack of infinity; in practice every value comes from
a finite computation.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_CONFIG = ConfigDict(extra="forbid", frozen=True)


class RiskReport(BaseModel):
    """Risk of one portfolio, decomposed into Euler contributions.

    All risk numbers are standard deviations in the units of the risk model,
    so an annual covariance gives an annual volatility. Contributions sum to
    the total risk whenever it is positive; for a portfolio with zero risk
    every contribution is zero.

    Attributes
    ----------
    total_risk : float
        Standard deviation of the portfolio (or active) return, the square
        root of the variance.
    factor_risk : float
        Standard deviation explained by the factor model.
    specific_risk : float
        Standard deviation of the specific (idiosyncratic) part.
    factor_exposures : dict of str to float
        Factor exposures of the portfolio, one per factor, in factor order.
    by_factor : dict of str to float
        Euler contribution of each factor to the total risk, in factor order;
        together with specific_contribution it sums to the total risk.
    specific_contribution : float
        Euler contribution of the specific part to the total risk.
    by_asset : dict of str to float
        Euler contribution of each asset to the total risk, in universe order
        (without a universe, the assets named in the portfolio and benchmark,
        in risk-model order); sums to the total risk.
    by_group : dict of str to dict of str to float
        Contribution per grouping attribute, then per label. Every attribute
        set on at least one asset appears, in order of first appearance, and
        its labels in order of first appearance; assets without the attribute
        are reported under UNASSIGNED. Empty for a report made without a
        universe (portfolio_risk_report without one).
    factor_group_risk : dict of str to float
        Stand-alone risk of each named factor group, sqrt(y_g' F_gg y_g) with
        y the portfolio's factor exposures, in the dict order of the risk
        model's factor_groups; empty when the model has no groups. It is not
        additive: the groups add in quadrature, and the covariance between a
        group and the other factors is not counted.
    by_factor_group : dict of str to float
        Euler contribution of each named factor group to the total risk, the
        sum of its factors' by_factor values, in the same order. Groups are
        disjoint, so these add with the ungrouped factors' contributions and
        specific_contribution to the total risk.

    Examples
    --------
    >>> from opoise import Problem, RiskTerm, risk_report, synthetic_data
    >>> data = synthetic_data()
    >>> problem = Problem(universe=data.universe, risk_model=data.risk_model,
    ...                   objective=[RiskTerm(aversion=1.0)])
    >>> report = risk_report(problem, data.benchmark)
    >>> round(report.total_risk, 6) > 0
    True
    """

    model_config = _CONFIG

    total_risk: float
    factor_risk: float
    specific_risk: float
    factor_exposures: dict[str, float]
    by_factor: dict[str, float]
    specific_contribution: float
    by_asset: dict[str, float]
    by_group: dict[str, dict[str, float]]
    factor_group_risk: dict[str, float] = Field(default={}, exclude_if=lambda value: not value)
    by_factor_group: dict[str, float] = Field(default={}, exclude_if=lambda value: not value)


class ConstraintRowReport(BaseModel):
    """Value, bounds, slack and flags for one compiled constraint row.

    Attributes
    ----------
    constraint : str
        Name of the constraint object that produced the row.
    row : str
        Row label: the constraint name for a scalar row, or name[key] for one
        element of a vector row.
    value : float
        Value the row's expression took at the solution.
    lower : float or None
        Lower bound, or None when the row has no lower bound.
    upper : float or None
        Upper bound, or None when the row has no upper bound.
    slack : float
        Smallest distance to a finite bound; negative means the row is
        violated. Zero or near zero means binding.
    binding : bool
        True when the absolute slack is within the binding tolerance scaled by
        the size of the bound on the side that gave the slack.
    violated : bool
        True when the slack is below minus that tolerance, which can happen on
        a solve that only reached reduced accuracy.
    dual : float or None
        Shadow price of this row label: the rate of change of the optimal
        objective when the bound that binds at this label moves up by one
        unit. None when the solver returned no dual, or for a share-of-risk
        row.
    mode : {"hard", "soft", "priority"}
        "soft" for a row of a soft constraint, "priority" for a row of a
        prioritised constraint, otherwise "hard".
    violation : float
        How far the row is outside its bounds, max(0, -slack), in the unit of
        the quantity the row bounds; 0 when the row holds.
    penalty : float
        Cost this row adds to the objective: the soft specification's penalty
        on the violation for a soft row, 0 for every other row.
    priority : int or None
        Priority level of the constraint that produced the row, or None when
        the constraint has no priority.
    """

    model_config = _CONFIG

    constraint: str
    row: str
    value: float
    lower: float | None
    upper: float | None
    slack: float
    binding: bool
    violated: bool
    dual: float | None = None
    mode: Literal["hard", "soft", "priority"] = "hard"
    violation: float = 0.0
    penalty: float = 0.0
    priority: int | None = None


class AlphaReport(BaseModel):
    """Expected return and uncertainty of a portfolio from the alpha signal.

    The report carries the signal itself (not the scaled term values), so it
    is the same whether or not an alpha term is in the objective. The
    uncertainty penalty a robust term paid is kappa times uncertainty or
    active_uncertainty for omega="signal".

    Attributes
    ----------
    expected_return : float
        s-transpose w, the expected return of the portfolio from the signal.
    active_expected_return : float or None
        s-transpose (w - b), the expected active return against the benchmark,
        or None when the problem has no benchmark.
    by_asset : dict of str to float
        s_i w_i for each asset, in universe order; sums to expected_return.
    uncertainty : float or None
        2-norm of sd times w, where sd is the per-asset alpha standard error;
        None when the signal has no uncertainty.
    active_uncertainty : float or None
        2-norm of sd times (w - b), the uncertainty of the active expected
        return; None when the signal has no uncertainty or the problem has no
        benchmark.
    """

    model_config = _CONFIG

    expected_return: float
    active_expected_return: float | None = None
    by_asset: dict[str, float]
    uncertainty: float | None = None
    active_uncertainty: float | None = None


class CostReport(BaseModel):
    """Transaction cost of the trades w - w0.

    The report carries the unscaled cost (the solver priced it), so a term
    with scale != 1 contributes scale * total to the objective.

    Attributes
    ----------
    total : float
        Total cost of the trades, fraction of NAV.
    linear : float
        Buy/sell part of the cost, fraction of NAV.
    impact : float
        Market impact part of the cost, fraction of NAV.
    curve : float
        Piecewise-linear curve part of the cost (priced on the envelope),
        fraction of NAV.
    by_asset : dict of str to float
        Cost per asset, universe order; sums to total.
    convexified : list of str
        Asset ids whose curve was replaced by its lower convex envelope.
        Excluded when empty.
    envelope_gap : float or None
        Raw-curve cost minus envelope cost at the reported trades (>= 0);
        None when nothing was convexified.
    """

    model_config = _CONFIG

    total: float
    linear: float
    impact: float = 0.0
    curve: float = 0.0
    by_asset: dict[str, float]
    convexified: list[str] = Field(default=[], exclude_if=lambda value: not value)
    envelope_gap: float | None = Field(default=None, exclude_if=lambda value: value is None)


class Diagnostics(BaseModel):
    """Everything measured on a solved portfolio besides its weights.

    Attributes
    ----------
    portfolio : RiskReport
        Absolute risk decomposition of the weights.
    active : RiskReport or None
        Active risk decomposition against the benchmark, or None when the
        problem has no benchmark.
    beta : float or None
        Predicted portfolio beta against the benchmark, or None when the
        problem has no benchmark.
    turnover : float
        Two-way turnover, the sum of absolute trades against the initial
        holdings; one-way turnover is half of it.
    constraints : list of ConstraintRowReport
        One entry per compiled row, in problem order.
    binding : list of str
        Row labels of the constraints that are binding.
    relaxed : list of str
        Row labels of soft and priority rows that are violated at the solution.
    penalty : float
        Total penalty of the soft rows, the part of the objective value that is
        not risk.
    alpha : AlphaReport or None
        Expected return and uncertainty from the alpha signal, or None when
        the problem has no alpha.
    costs : CostReport or None
        Transaction cost of the trades, or None when the problem has no
        transaction cost model.
    """

    model_config = _CONFIG

    portfolio: RiskReport
    active: RiskReport | None
    beta: float | None
    turnover: float
    constraints: list[ConstraintRowReport]
    binding: list[str]
    relaxed: list[str] = []
    penalty: float = 0.0
    alpha: AlphaReport | None = Field(default=None, exclude_if=lambda value: value is None)
    costs: CostReport | None = Field(default=None, exclude_if=lambda value: value is None)


class InfeasibilityReport(BaseModel):
    """A conflict set found by the deletion filter of an infeasible problem.

    Attributes
    ----------
    conflict_set : list of str
        Constraint names that cannot hold together; each member is needed for
        this conflict, and other conflicts may exist.
    method : str
        Always "deletion_filter".
    solves : int
        Number of feasibility solves spent finding the set.
    message : str
        Human-readable summary, including a warning when a subset solve was
        inconclusive and the set may not be minimal.
    """

    model_config = _CONFIG

    conflict_set: list[str]
    method: Literal["deletion_filter"] = "deletion_filter"
    solves: int
    message: str


class ScaReport(BaseModel):
    """Convergence and share report of a sequential convex approximation.

    A share-of-risk cap is not convex, so it is solved by a sequence of convex
    subproblems; this report says whether that sequence settled and what the
    final shares are. The shares are the true Euler shares of the returned
    weights, never the approximation the last subproblem used.

    Attributes
    ----------
    converged : bool
        True when the last iteration changed no weight by more than the
        solver setting sca_tol.
    iterations : int
        Number of convex subproblems solved.
    max_weight_change : float
        Largest absolute weight change of the last iteration.
    shares : dict of str to dict of str to float
        True share of the total (or active) risk per constraint name, then per
        group label in order of first appearance; every inner dict sums to 1
        when the portfolio has positive risk.
    """

    model_config = _CONFIG

    converged: bool
    iterations: int
    max_weight_change: float
    shares: dict[str, dict[str, float]]


class LevelReport(BaseModel):
    """One priority level of a hierarchy solve.

    Attributes
    ----------
    priority : int
        The priority value shared by the level's constraints.
    constraints : list of str
        Names of the level's constraints, in problem order.
    minimum : float or None
        Smallest total violation the level can reach once the levels above it
        are held, in the units of the level's rows; None when the problem was
        feasible as stated or the level was not reached.
    cap : float or None
        Cap that later solves put on the level's total violation: minimum plus
        hierarchy_tol * max(1, minimum); None when minimum is None.
    violation : float or None
        Total violation of the level's rows at the returned weights, measured
        from the row expressions; None when the result has no portfolio.
    """

    model_config = _CONFIG

    priority: int
    constraints: list[str]
    minimum: float | None
    cap: float | None
    violation: float | None


class HierarchyReport(BaseModel):
    """How the priority levels of a problem were handled.

    Attributes
    ----------
    relaxed : bool
        True when the problem was infeasible as stated and the levels were
        relaxed one by one; False when it was solved as stated.
    solves : int
        Number of solver calls: 1 when solved as stated, otherwise one for the
        problem as stated, one per level reached and one for the final solve.
    tol : float
        The hierarchy_tol of the solver settings used for the level caps.
    levels : list of LevelReport
        One entry per priority value, ascending (most important first).
    """

    model_config = _CONFIG

    relaxed: bool
    solves: int
    tol: float
    levels: list[LevelReport]


class PostTradeAsset(BaseModel):
    """One universe asset in the report of a minimum-trade filter.

    Attributes
    ----------
    asset : str
        Asset id, in universe order across the report.
    initial : float
        Initial holding w0, a fraction of NAV; 0 when not declared.
    original_weight : float
        Weight of the unfiltered optimum, w*.
    weight : float or None
        Weight after the filter, or None when the filter returned no
        portfolio.
    original_trade : float
        Trade of the unfiltered optimum, w* - w0.
    trade : float or None
        Trade after the filter, w - w0; exactly 0.0 for an asset held at its
        initial holding, or None when the filter returned no portfolio.
    fixed : bool
        True when the filter held the asset at its initial holding.
    """

    model_config = _CONFIG

    asset: str
    initial: float
    original_weight: float
    weight: float | None
    original_trade: float
    trade: float | None
    fixed: bool


class PostTradeReport(BaseModel):
    """Outcome of the minimum-trade filter, next to the unfiltered optimum.

    The main fields of the Result stay those of the solve without the filter;
    this report carries the filtered portfolio, every measurement of it and
    what the filter did.

    Attributes
    ----------
    mode : {"drop", "nearest", "resolve"}
        Mode of the filter that produced the report.
    min_trade : float
        Smallest trade the filter keeps, a fraction of NAV.
    status : Status
        Status of the portfolio the report carries. For "drop" it is the
        original status; for "nearest" and "resolve" it is the status of the
        solve whose portfolio is returned, and the status of the failing solve
        when there is no portfolio.
    message : str
        Contract text describing what the filter did or why it stopped.
    passes : int
        Solves attempted: the number of "nearest" or "resolve" passes, 0 for
        "drop" and when no trade was small; a failed pass counts.
    converged : bool
        True when no free trade is below min_trade, and for "drop" or when no
        trade was small; False when max_iter passes left small trades, a
        later pass failed, or when the first pass returned no portfolio.
    weights : dict of str to float or None
        Filtered portfolio in universe order, or None when the filter returned
        no portfolio.
    trades : dict of str to float or None
        Filtered trades against the initial holdings, or None.
    diagnostics : Diagnostics or None
        The original problem's risk report, beta, turnover, row reports and
        binding and violated labels measured at the filtered weights; for
        "resolve" the rows carry the duals of the last solve. None when the
        filter returned no portfolio.
    assets : list of PostTradeAsset
        One entry per universe asset, in universe order.
    fixed : list of str
        Assets the filter held at their initial holding, in universe order.
    dropped : list of str
        Fixed assets whose original trade is not exactly zero, in universe
        order; near-zero solver residue appears here with its tiny original
        trade.
    small_trades : list of str
        Free assets still trading less than min_trade, in universe order;
        empty when the filter converged.
    violated : list of str
        Row labels violated at the filtered weights, in row order.
    budget_gap : float or None
        Sum of the filtered weights minus the sum of the optimum's weights.
    turnover_dropped : float
        Sum of the absolute original trades of the fixed assets.
    turnover_before : float
        Two-way turnover of the unfiltered optimum.
    turnover_after : float or None
        Two-way turnover of the filtered portfolio.
    distance : float or None
        L2 distance between the filtered and the original weights.
    objective_before : float
        Objective value of the unfiltered optimum.
    objective_after : float or None
        The original objective (risk terms plus soft penalties) at the
        filtered weights.
    solve_seconds : float
        Sum of the solve seconds of the filter's own solves; 0.0 without one.
    infeasibility : InfeasibilityReport or None
        Conflict set of the failing solve that left no portfolio.
    hierarchy : HierarchyReport or None
        Hierarchy report of the solve whose portfolio is returned, or of the
        failing one.
    sca : ScaReport or None
        Sequential-approximation report of the solve whose portfolio is
        returned, or of the failing one.
    """

    model_config = _CONFIG

    mode: Literal["drop", "nearest", "resolve"]
    min_trade: float
    status: Status
    message: str
    passes: int
    converged: bool
    weights: dict[str, float] | None
    trades: dict[str, float] | None
    diagnostics: Diagnostics | None
    assets: list[PostTradeAsset]
    fixed: list[str]
    dropped: list[str]
    small_trades: list[str]
    violated: list[str]
    budget_gap: float | None
    turnover_dropped: float
    turnover_before: float
    turnover_after: float | None
    distance: float | None
    objective_before: float
    objective_after: float | None
    solve_seconds: float
    infeasibility: InfeasibilityReport | None = None
    hierarchy: HierarchyReport | None = None
    sca: ScaReport | None = None


class MipReport(BaseModel):
    """Report of the mixed-integer solver stage.

    Attributes
    ----------
    method : str
        "exact" for the branch-and-bound path, "heuristic" for relax-and-fix.
    solver : str
        Mixed-integer solver that ran ("SCIP" for exact, continuous solver
        name for heuristic).
    stop : str
        Why the solver stopped: "optimal", "gap", "time_limit", "node_limit",
        or "other" (exact); "converged" or "max_iter" (heuristic).
    gap : float or None
        (objective_value - best_bound) / max(|objective_value|, 1e-12),
        computed from the polished objective.
    solver_gap : float or None
        The solver's own gap at exit.
    best_bound : float or None
        Lower bound on the optimum (SCIP's dual bound for exact, the
        continuous relaxation optimum for heuristic).
    solver_objective : float or None
        Objective of the best feasible solution found by the solver.
    polished : bool
        Whether the continuous polish ran and succeeded.
    held : list of str
        Names with |w| > PATTERN_TOL at the reported weights.
    traded : list of str
        Names with |w - w0| > PATTERN_TOL.
    seconds : float
        Mixed-integer solver seconds (exact) or the heuristic's continuous
        solves.
    nodes : int or None
        Branch-and-bound nodes (exact only).
    iterations : int or None
        Heuristic fix passes.
    """

    model_config = _CONFIG

    method: Literal["exact", "heuristic"]
    solver: str
    stop: Literal["optimal", "gap", "time_limit", "node_limit", "other", "converged", "max_iter"]
    gap: float | None
    solver_gap: float | None
    best_bound: float | None
    solver_objective: float | None
    polished: bool
    held: list[str]
    traded: list[str]
    seconds: float
    nodes: int | None = None
    iterations: int | None = None


Status = Literal["optimal", "optimal_inaccurate", "infeasible", "unbounded", "error"]
"""Solver outcome of a solve: only optimal and optimal_inaccurate carry a portfolio."""


class Result(BaseModel):
    """Outcome of one solve: status, timing, weights and measurements.

    For every status other than optimal and optimal_inaccurate the fields
    objective_value, weights, trades and diagnostics are None, because no
    portfolio was returned.

    Attributes
    ----------
    status : Status
        "optimal", "optimal_inaccurate", "infeasible", "unbounded" or "error".
        Reduced accuracy and solver failures are statuses, never exceptions.
    solver : str
        Solver that ran, as named in the solver settings.
    solve_seconds : float
        Wall-clock seconds spent inside the solver; compilation, diagnostics
        and infeasibility diagnosis are excluded.
    objective_value : float or None
        Optimal objective value, the risk terms plus the penalties of soft
        rows (diagnostics.penalty), or None when there is no solution.
    weights : dict of str to float or None
        Portfolio weights in universe order, fractions of NAV.
    trades : dict of str to float or None
        Weight change per asset against the initial holdings, so the sum of
        absolute trades is the two-way turnover.
    diagnostics : Diagnostics or None
        Risk decomposition, beta, turnover and the constraint report.
    infeasibility : InfeasibilityReport or None
        Conflict set when the problem is infeasible and diagnosis was enabled.
    sca : ScaReport or None
        Convergence and share report when the sequential approximation ran to
        a result (status optimal or optimal_inaccurate); None for a problem
        without a share cap and on the failure paths, where the solve returns
        the base result or a status error without one.
    hierarchy : HierarchyReport or None
        Priority-level report when the problem has a prioritised constraint,
        otherwise None.
    post_trade : PostTradeReport or None
        Report of the minimum-trade filter when settings.post_trade is set and
        the solve returned a portfolio, otherwise None. The fields above stay
        those of the unfiltered optimum.
    message : str
        Empty when the problem was solved as stated; the relaxation summary when
        the priority hierarchy relaxed levels; otherwise an explanation of a
        non-optimal status.
    """

    model_config = _CONFIG

    status: Status
    solver: str
    solve_seconds: float
    objective_value: float | None = None
    weights: dict[str, float] | None = None
    trades: dict[str, float] | None = None
    diagnostics: Diagnostics | None = None
    infeasibility: InfeasibilityReport | None = None
    sca: ScaReport | None = None
    hierarchy: HierarchyReport | None = None
    post_trade: PostTradeReport | None = None
    mip: MipReport | None = Field(default=None, exclude_if=lambda value: value is None)
    message: str = ""
