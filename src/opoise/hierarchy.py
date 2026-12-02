"""Priority hierarchy: preemptive goal programming over the priority levels.

A prioritised constraint is hard while the problem is feasible as stated.
When it is not, the priority levels are relaxed one at a time, most important
first. Each level minimises the total violation of its rows with the levels
above it held at their best value (within hierarchy_tol), and a last solve
minimises the problem's own objective with every level held. The levels are
preemptive: no amount of a lower level's violation buys back a higher level's.

opoise.optimize imports this module only when a problem carries a prioritised
constraint, so importing opoise still does not import cvxpy.
"""
from __future__ import annotations

from typing import cast

import cvxpy as cp

from .compiler import CompiledProblem, compile_problem, run, slack_total
from .infeasibility import find_conflict
from .models import Problem
from .result import (
    ConstraintRowReport,
    Diagnostics,
    HierarchyReport,
    LevelReport,
    Result,
)


def _levels(problem: Problem) -> dict[int, list[str]]:
    """Group the prioritised constraint names by priority, ascending."""
    levels: dict[int, list[str]] = {}
    for constraint in problem.constraints:
        if constraint.priority is not None:
            levels.setdefault(constraint.priority, []).append(constraint.name)
    return dict(sorted(levels.items()))


def _violations(levels: dict[int, list[str]], reports: list[ConstraintRowReport] | None) -> dict[int, float | None]:
    """Total row violation per level from the row reports, None without a portfolio."""
    if reports is None:
        return {priority: None for priority in levels}
    return {
        priority: float(sum(report.violation for report in reports if report.constraint in names))
        for priority, names in levels.items()
    }


def _report(
    levels: dict[int, list[str]],
    problem: Problem,
    relaxed: bool,
    solves: int,
    found: dict[int, tuple[float, float]],
    violations: dict[int, float | None],
) -> HierarchyReport:
    """Build the HierarchyReport; found maps a solved level to (minimum, cap)."""
    return HierarchyReport(
        relaxed=relaxed,
        solves=solves,
        tol=problem.settings.hierarchy_tol,
        levels=[
            LevelReport(
                priority=priority,
                constraints=names,
                minimum=found[priority][0] if priority in found else None,
                cap=found[priority][1] if priority in found else None,
                violation=violations[priority],
            )
            for priority, names in levels.items()
        ],
    )


def _as_stated(problem: Problem, result: Result) -> Result:
    """Attach the report of a problem that was solved as stated (nothing relaxed)."""
    levels = _levels(problem)
    reports = None if result.diagnostics is None else result.diagnostics.constraints
    report = _report(levels, problem, False, 1, {}, _violations(levels, reports))
    return result.model_copy(update={"hierarchy": report})


def solve_hierarchy(problem: Problem, first_seconds: float) -> Result:
    """Solve a problem that is infeasible as stated by relaxing its priority levels.

    The problem is compiled once with every prioritised row elastic. For each
    level, most important first, a problem minimises the level's total
    violation with every earlier level capped at its optimum plus
    hierarchy_tol * max(1, optimum). A last problem minimises the original
    objective, including the penalties of soft rows, with every level capped.
    The solve count is the levels plus two: the caller's solve as stated, one
    per level and the final one.

    Parameters
    ----------
    problem : Problem
        A validated problem with at least one prioritised constraint, found
        infeasible as stated.
    first_seconds : float
        Solver seconds of the solve as stated, added to the result's
        solve_seconds.

    Returns
    -------
    Result
        Status "optimal" (or "optimal_inaccurate" when any step reported
        reduced accuracy) with weights, diagnostics and a HierarchyReport; the
        message names each level's violation. Status "infeasible" when the
        hard rows alone are infeasible, with the conflict set over those rows
        when diagnosis is enabled. Status "error" with the failing level or
        step in the message when a solver call fails, and no portfolio.

    Raises
    ------
    OpoiseError
        From compilation, as in compile_problem.

    Notes
    -----
    The hard rows are the constraints with neither a soft specification nor a
    priority. The level problems ignore the objective and the soft penalties.
    """
    from .optimize import _optimal_result, map_status

    settings = problem.settings
    tolerance = settings.hierarchy_tol
    levels = _levels(problem)
    compiled: CompiledProblem = compile_problem(problem, relax=[name for names in levels.values() for name in names])
    seconds = first_seconds
    solves = 1
    found: dict[int, tuple[float, float]] = {}
    caps: list[cp.Constraint] = []
    reduced = False

    def error(message: str) -> Result:
        report = _report(levels, problem, True, solves, found, _violations(levels, None))
        return Result(
            status="error", solver=settings.solver, solve_seconds=seconds, hierarchy=report, message=message
        )

    for index, (priority, names) in enumerate(levels.items()):
        total = slack_total(compiled, names)
        level = cp.Problem(cp.Minimize(total), compiled.cvx.constraints + caps)
        raw, took, message = run(level, settings)
        seconds += took
        solves += 1
        if raw == "solver_error":
            return error(f"priority level {priority}: {message}")
        status = map_status(raw)
        if index == 0 and status == "infeasible":
            report = _report(levels, problem, True, solves, found, _violations(levels, None))
            hard = [c.name for c in problem.constraints if c.soft is None and c.priority is None]
            if settings.diagnose_infeasibility:
                conflict = find_conflict(problem, names=hard)
                return Result(
                    status="infeasible",
                    solver=settings.solver,
                    solve_seconds=seconds,
                    infeasibility=conflict,
                    hierarchy=report,
                    message="the hard constraints are infeasible on their own, so no priority "
                    "relaxation can help; " + conflict.message,
                )
            return Result(
                status="infeasible",
                solver=settings.solver,
                solve_seconds=seconds,
                hierarchy=report,
                message="the hard constraints are infeasible on their own (diagnosis disabled)",
            )
        if status not in ("optimal", "optimal_inaccurate"):
            suffix = " after fixing the levels above it; try a larger hierarchy_tol" if index else ""
            return error(f"priority level {priority}: subproblem status {raw}{suffix}")
        reduced = reduced or status == "optimal_inaccurate"
        minimum = max(float(cast(float, level.value)), 0.0)
        cap = minimum + tolerance * max(1.0, minimum)
        found[priority] = (minimum, cap)
        caps.append(total <= cap)

    final = cp.Problem(compiled.cvx.objective, compiled.cvx.constraints + caps)
    raw, took, message = run(final, settings)
    seconds += took
    solves += 1
    if raw == "solver_error":
        return error(f"final hierarchy solve: {message}")
    status = map_status(raw)
    if status not in ("optimal", "optimal_inaccurate"):
        return error(f"final hierarchy solve: status {raw}; try a larger hierarchy_tol")
    reduced = reduced or status == "optimal_inaccurate"
    result = _optimal_result(
        problem,
        compiled,
        "optimal_inaccurate" if reduced else "optimal",
        seconds,
        float(cast(float, final.value)),
        "",
    )
    violations = _violations(levels, cast(Diagnostics, result.diagnostics).constraints)
    text = "infeasible as stated; relaxed priority constraints level by level: " + ", ".join(
        f"level {priority} violation {violations[priority]:.3g}" for priority in levels
    )
    if reduced:
        text += "; solver reported reduced accuracy"
    report = _report(levels, problem, True, solves, found, violations)
    return result.model_copy(update={"hierarchy": report, "message": text})
