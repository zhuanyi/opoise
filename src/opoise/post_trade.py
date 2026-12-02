"""Post-solve minimum-trade filter: remove trades smaller than a threshold.

The filter runs on the weights of an optimal solve. A trade is the weight
change against the initial holdings, w - w0, and a trade whose absolute value
is below settings.post_trade.min_trade is small. The mode decides what happens
to the portfolio:

- "drop" sets every small trade to zero and keeps every other weight, so
  constraint breaches and a budget gap are accepted and reported;
- "nearest" solves min ||w - w*||_2^2 subject to the problem's hard (and
  prioritised) rows with the small trades held at zero, so the remaining
  trades move as little as possible;
- "resolve" solves the original problem again with the small trades held at
  zero, so the remaining trades follow the original objective.

A re-solve can shrink another trade below the threshold, so "nearest" and
"resolve" repeat with the fixed set growing, up to max_iter passes. The filter
is a heuristic for a non-convex problem; it never changes the main fields of
the result, which stay those of the unfiltered optimum.

opoise.optimize imports this module only when a post-trade specification is
set, so importing opoise still does not import cvxpy.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, cast

import cvxpy as cp
import numpy as np

from .compiler import _objective_term, compile_problem
from .constraints import Bounds, TradeBounds
from .diagnostics import alpha_report, cost_report, risk_report
from .models import PostTrade, Problem
from .objectives.base import ObjectiveBase
from .objectives.risk import RiskTerm
from .optimize import evaluate_rows, solve
from .registry import Category
from .result import (
    ConstraintRowReport,
    Diagnostics,
    PostTradeAsset,
    PostTradeReport,
    Result,
)

if TYPE_CHECKING:
    from .context import CompileContext

RESERVED_NAME = "post_trade_fixed"
"""Name of the constraint that holds the fixed trades; reserved while filtering."""


class _Distance(ObjectiveBase):
    """Squared distance of the weights to a target vector, for "nearest".

    The term is not registered: it lives only in the inner problem of the
    nearest projection, which is never saved.
    """

    category: ClassVar[Category] = RiskTerm.category
    type: Literal["post_trade_distance"] = "post_trade_distance"
    target: list[float]

    def build(self, ctx: CompileContext) -> cp.Expression:
        """Build the squared distance expression of the weights.

        Parameters
        ----------
        ctx : CompileContext
            Compilation context of the inner problem.

        Returns
        -------
        cvxpy.Expression
            Convex scalar sum of squares of w - target.
        """
        return cp.sum_squares(ctx.w - np.asarray(self.target, dtype=float))


def _measure(
    problem: Problem,
    weights_vector: np.ndarray,
    duals: dict[str, float | None] | None = None,
) -> tuple[list[ConstraintRowReport], Diagnostics, float]:
    """Measure one weight vector against the original problem, without a solve.

    Parameters
    ----------
    problem : Problem
        The original problem; its constraints and objective are measured.
    weights_vector : numpy.ndarray
        Weights in universe order.
    duals : dict of str to float or None, optional
        Shadow price per row label attached to the reports; omitted or None
        leaves every dual at None.

    Returns
    -------
    reports : list of ConstraintRowReport
        One report per compiled row element, in row order.
    diagnostics : Diagnostics
        Risk reports, beta, turnover and the row reports at these weights.
    objective_after : float
        The original objective at these weights: the objective terms plus the
        penalties of the soft rows.
    """
    settings = problem.settings
    ids = problem.universe.ids()
    weights = {
        asset_id: float(value) for asset_id, value in zip(ids, weights_vector)
    }
    constraints = {constraint.name: constraint for constraint in problem.constraints}
    cap_of = {
        constraint.name: constraint
        for constraint in problem.constraints
        if constraint.requires_sca
    }
    compiled = compile_problem(problem, w_ref=weights_vector if cap_of else None)
    compiled.context.w.value = weights_vector
    if cap_of:
        from . import sca

        shares = sca._true_shares(problem, weights, cap_of)

        def measure_rows(rows, binding_tol, _duals):
            return evaluate_rows(rows, binding_tol, duals, constraints)

        reports = sca._row_reports(
            compiled, cap_of, shares, settings.binding_tol, measure_rows
        )
    else:
        reports = evaluate_rows(compiled.rows, settings.binding_tol, duals, constraints)
    diagnostics = Diagnostics(
        portfolio=risk_report(problem, weights),
        active=(
            risk_report(problem, weights, active=True)
            if problem.benchmark is not None
            else None
        ),
        beta=float(compiled.context.beta @ weights_vector)
        if compiled.context.beta is not None
        else None,
        turnover=float(sum(abs(value) for value in (weights_vector - compiled.context.w0))),
        constraints=reports,
        binding=[report.row for report in reports if report.binding],
        relaxed=[report.row for report in reports if report.mode != "hard" and report.violated],
        penalty=float(sum(report.penalty for report in reports)),
        alpha=alpha_report(problem, weights),
        costs=cost_report(problem, weights),
    )
    objective_after = (
        sum(
            float(cast(float, _objective_term(index, term, compiled.context).value))
            for index, term in enumerate(problem.objective)
        )
        + diagnostics.penalty
    )
    return reports, diagnostics, objective_after


def _fixed_problem(
    problem: Problem,
    fixed: list[str],
    settings,
    target: np.ndarray | None = None,
) -> Problem:
    """Return the inner problem with the fixed trades held at zero.

    Parameters
    ----------
    problem : Problem
        The original problem.
    fixed : list of str
        Asset ids whose trade is held at exactly zero.
    settings : SolverSettings
        Inner solver settings, with post_trade None so the inner solve does not
        filter again.
    target : numpy.ndarray or None
        Original optimum in universe order for the nearest projection; None
        keeps the original objective (the resolve mode).

    Returns
    -------
    Problem
        The fixed problem, with the soft rows and the distance objective in the
        nearest mode.
    """
    constraint = TradeBounds(
        name=RESERVED_NAME,
        per_asset={
            asset_id: Bounds(lower=0.0, upper=0.0) for asset_id in fixed
        },
    )
    inner = Problem.model_validate(
        {
            **dict(problem),
            "settings": settings,
            "constraints": [*problem.constraints, constraint],
        }
    )
    if target is None:
        return inner
    # shortcut: model_copy skips re-validation of the nearest problem; the constraints were validated with the fixed problem
    return inner.model_copy(
        update={
            "objective": [_Distance(target=target.tolist())],
            "constraints": [c for c in inner.constraints if c.soft is None],
        }
    )


def _asset_rows(
    ids: list[str],
    initial: np.ndarray,
    original: np.ndarray,
    original_trades: np.ndarray,
    weights: np.ndarray | None,
    fixed: np.ndarray,
) -> list[PostTradeAsset]:
    """Return one PostTradeAsset per universe asset, in universe order."""
    rows: list[PostTradeAsset] = []
    for position, asset_id in enumerate(ids):
        weight = None if weights is None else float(weights[position])
        rows.append(
            PostTradeAsset(
                asset=asset_id,
                initial=float(initial[position]),
                original_weight=float(original[position]),
                weight=weight,
                original_trade=float(original_trades[position]),
                trade=None if weight is None else float(weight - initial[position]),
                fixed=bool(fixed[position]),
            )
        )
    return rows


def _selected(
    ids: list[str], mask: np.ndarray, original_trades: np.ndarray
) -> tuple[list[str], list[str]]:
    """Return the fixed asset ids and the dropped ones, both in universe order."""
    fixed: list[str] = []
    dropped: list[str] = []
    for position, asset_id in enumerate(ids):
        if not mask[position]:
            continue
        fixed.append(asset_id)
        if original_trades[position] != 0.0:
            dropped.append(asset_id)
    return fixed, dropped


def apply_post_trade(
    problem: Problem, result: Result, spec: PostTrade | None = None
) -> Result:
    """Remove the trades smaller than a minimum size from an optimal result.

    Parameters
    ----------
    problem : Problem
        The problem the result was solved from.
    result : Result
        A result with status optimal or optimal_inaccurate; any other status is
        returned unchanged.
    spec : PostTrade or None
        Filter to apply; None takes settings.post_trade. With neither set the
        call raises.

    Returns
    -------
    Result
        The result with post_trade set to a PostTradeReport. Every other field
        is unchanged, so the main fields stay those of the unfiltered optimum.

    Raises
    ------
    ValueError
        If neither spec nor settings.post_trade is set ("no post-trade
        specification: pass spec or set settings.post_trade"), if the problem
        has a constraint named post_trade_fixed ("constraint name
        'post_trade_fixed' is reserved for the post-trade filter"), if the
        result's weights do not cover the universe ("result does not belong to
        this problem: weights do not match the universe"), or if the result has
        weights but no diagnostics or objective value ("result has no
        diagnostics or objective value; pass a result returned by solve()").
    SolverNotAvailableError
        From an inner solve, as in solve().
    SolverCapabilityError
        From an inner solve, as in solve().

    Notes
    -----
    "drop" sets the small trades to zero and keeps every other weight.
    "nearest" minimises the squared distance ||w - w*||^2 to the unfiltered
    optimum subject to the hard and prioritised rows, with the small trades
    fixed at zero. "resolve" re-solves the original objective with those
    trades fixed at zero. "nearest" and "resolve" then treat every remaining
    trade below min_trade as fixed as well and solve again, until no free
    trade is small or max_iter passes ran. A pass that fails leaves the
    previous pass in the report when there is one, with converged False.
    Every inner solve uses the public solve(), so soft rows, priority levels
    and share-of-risk caps apply unchanged; the inner settings have
    post_trade None, so the filter runs once.
    """
    specification = spec if spec is not None else problem.settings.post_trade
    if specification is None:
        raise ValueError("no post-trade specification: pass spec or set settings.post_trade")
    if result.status not in ("optimal", "optimal_inaccurate"):
        return result
    if any(constraint.name == RESERVED_NAME for constraint in problem.constraints):
        raise ValueError(
            "constraint name 'post_trade_fixed' is reserved for the post-trade filter"
        )
    ids = problem.universe.ids()
    if result.weights is None or set(result.weights) != set(ids):
        raise ValueError(
            "result does not belong to this problem: weights do not match the universe"
        )
    if result.diagnostics is None or result.objective_value is None:
        raise ValueError(
            "result has no diagnostics or objective value; pass a result returned by solve()"
        )
    settings = problem.settings
    inner_settings = settings.model_copy(update={"post_trade": None})
    initial = np.array(
        [problem.initial_holdings.get(asset_id, 0.0) for asset_id in ids], dtype=float
    )
    original = np.array([result.weights[asset_id] for asset_id in ids], dtype=float)
    original_trades = original - initial
    min_trade = specification.min_trade
    fixed_mask = np.abs(original_trades) < min_trade
    turnover_before = float(result.diagnostics.turnover)
    objective_before = float(result.objective_value)
    total = float(original.sum())

    def budget_gap(weights: np.ndarray) -> float:
        return float(weights.sum() - total)

    first_fixed = [asset_id for asset_id, flag in zip(ids, fixed_mask) if flag]
    if not first_fixed:
        return result.model_copy(
            update={
                "post_trade": PostTradeReport(
                    mode=specification.mode,
                    min_trade=min_trade,
                    status=result.status,
                    message=f"no trade below min_trade {min_trade:g}",
                    passes=0,
                    converged=True,
                    weights=dict(result.weights),
                    trades=dict(result.trades) if result.trades is not None else None,
                    diagnostics=result.diagnostics,
                    assets=_asset_rows(
                        ids, initial, original, original_trades, original, fixed_mask
                    ),
                    fixed=[],
                    dropped=[],
                    small_trades=[],
                    violated=[
                        report.row
                        for report in result.diagnostics.constraints
                        if report.violated
                    ],
                    budget_gap=0.0,
                    turnover_dropped=0.0,
                    turnover_before=turnover_before,
                    turnover_after=turnover_before,
                    distance=0.0,
                    objective_before=objective_before,
                    objective_after=objective_before,
                    solve_seconds=0.0,
                )
            }
        )
    if specification.mode == "drop":
        filtered = original.copy()
        filtered[fixed_mask] = initial[fixed_mask]
        reports, diagnostics, objective_after = _measure(problem, filtered)
        fixed, dropped = _selected(ids, fixed_mask, original_trades)
        return result.model_copy(
            update={
                "post_trade": PostTradeReport(
                    mode="drop",
                    min_trade=min_trade,
                    status=result.status,
                    message=(
                        f"drop: held {len(fixed)} asset(s) at the initial holding; "
                        f"{sum(1 for report in reports if report.violated)} row(s) violated, "
                        f"budget gap {budget_gap(filtered):.3g}"
                    ),
                    passes=0,
                    converged=True,
                    weights={
                        asset_id: float(value) for asset_id, value in zip(ids, filtered)
                    },
                    trades={
                        asset_id: float(value - initial[position])
                        for position, (asset_id, value) in enumerate(zip(ids, filtered))
                    },
                    diagnostics=diagnostics,
                    assets=_asset_rows(
                        ids, initial, original, original_trades, filtered, fixed_mask
                    ),
                    fixed=fixed,
                    dropped=dropped,
                    small_trades=[],
                    violated=[report.row for report in reports if report.violated],
                    budget_gap=budget_gap(filtered),
                    turnover_dropped=float(np.abs(original_trades[fixed_mask]).sum()),
                    turnover_before=turnover_before,
                    turnover_after=float(sum(abs(filtered - initial))),
                    distance=float(np.linalg.norm(filtered - original)),
                    objective_before=objective_before,
                    objective_after=objective_after,
                    solve_seconds=0.0,
                )
            }
        )

    target = original if specification.mode == "nearest" else None
    fixed_mask = fixed_mask.copy()
    elapsed = 0.0
    kept = None
    failure = None
    passes = 0
    for index in range(1, specification.max_iter + 1):
        passes = index
        held = [asset_id for asset_id, flag in zip(ids, fixed_mask) if flag]
        inner = solve(_fixed_problem(problem, held, inner_settings, target))
        elapsed += float(inner.solve_seconds)
        if inner.status not in ("optimal", "optimal_inaccurate") or inner.weights is None:
            failure = (index, inner)
            break
        weights = np.array([inner.weights[asset_id] for asset_id in ids], dtype=float)
        weights[fixed_mask] = initial[fixed_mask]
        small = (~fixed_mask) & (np.abs(weights - initial) < min_trade)
        kept = (index, inner, weights, fixed_mask.copy(), small)
        if not small.any():
            break
        if index == specification.max_iter:
            break
        fixed_mask = fixed_mask | small

    if kept is None:
        _attempt, inner = cast(tuple[int, Result], failure)
        fixed, dropped = _selected(ids, fixed_mask, original_trades)
        return result.model_copy(
            update={
                "post_trade": PostTradeReport(
                    mode=specification.mode,
                    min_trade=min_trade,
                    status=inner.status,
                    message=(
                        f"{specification.mode}: holding {len(fixed)} asset(s) at the initial "
                        f"holding gives status {inner.status}; {inner.message}"
                    ),
                    passes=passes,
                    converged=False,
                    weights=None,
                    trades=None,
                    diagnostics=None,
                    assets=_asset_rows(
                        ids, initial, original, original_trades, None, fixed_mask
                    ),
                    fixed=fixed,
                    dropped=dropped,
                    small_trades=[],
                    violated=[],
                    budget_gap=None,
                    turnover_dropped=float(np.abs(original_trades[fixed_mask]).sum()),
                    turnover_before=turnover_before,
                    turnover_after=None,
                    distance=None,
                    objective_before=objective_before,
                    objective_after=None,
                    solve_seconds=elapsed,
                    infeasibility=inner.infeasibility,
                    hierarchy=inner.hierarchy,
                    sca=inner.sca,
                )
            }
        )

    index, inner, weights, fixed_mask, small = kept
    fixed, dropped = _selected(ids, fixed_mask, original_trades)
    duals = None
    if specification.mode == "resolve" and inner.diagnostics is not None:
        duals = {report.row: report.dual for report in inner.diagnostics.constraints}
    reports, diagnostics, objective_after = _measure(problem, weights, duals)
    small_trades = [asset_id for asset_id, flag in zip(ids, small) if flag]
    if failure is not None:
        failed_index, failed_inner = failure
        status = inner.status
        converged = False
        message = (
            f"{specification.mode}: pass {failed_index} gave status {failed_inner.status} "
            f"({failed_inner.message}); kept pass {index}, which has "
            f"{len(small_trades)} trade(s) below min_trade"
        )
        infeasibility = failed_inner.infeasibility
    elif small.any():
        status = inner.status
        converged = False
        message = (
            f"{specification.mode}: {len(small_trades)} trade(s) still below min_trade "
            f"after max_iter {specification.max_iter} pass(es)"
        )
        infeasibility = None
    else:
        status = inner.status
        converged = True
        message = (
            f"{specification.mode}: held {len(fixed)} asset(s) at the initial holding "
            f"in {index} pass(es)"
        )
        infeasibility = None
    return result.model_copy(
        update={
            "post_trade": PostTradeReport(
                mode=specification.mode,
                min_trade=min_trade,
                status=status,
                message=message,
                passes=passes,
                converged=converged,
                weights={
                    asset_id: float(value) for asset_id, value in zip(ids, weights)
                },
                trades={
                    asset_id: float(value - initial[position])
                    for position, (asset_id, value) in enumerate(zip(ids, weights))
                },
                diagnostics=diagnostics,
                assets=_asset_rows(
                    ids, initial, original, original_trades, weights, fixed_mask
                ),
                fixed=fixed,
                dropped=dropped,
                small_trades=small_trades,
                violated=[report.row for report in reports if report.violated],
                budget_gap=budget_gap(weights),
                turnover_dropped=float(np.abs(original_trades[fixed_mask]).sum()),
                turnover_before=turnover_before,
                turnover_after=float(sum(abs(weights - initial))),
                distance=float(np.linalg.norm(weights - original)),
                objective_before=objective_before,
                objective_after=objective_after,
                solve_seconds=elapsed,
                infeasibility=infeasibility,
                hierarchy=inner.hierarchy,
                sca=inner.sca,
            )
        }
    )
