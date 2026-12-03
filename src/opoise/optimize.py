"""Solve a problem and turn the solver outcome into a Result.

solve() is the public entry point: it compiles the declarative problem, calls
the solver through compiler.run, maps the raw solver status onto the Status
literal and, when a portfolio came back, measures it with the risk analytics.
Solver quirks are outcomes, not exceptions: apart from an unavailable solver
and OSQP being asked for a cone problem, everything becomes a status.

The module is called optimize, not solve, because PEP 562 lazy exports would
otherwise rebind the package attribute solve to this module and break callers.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import cvxpy as cp
import numpy as np

from .compiler import CompiledProblem, Row, compile_problem, row_duals, run
from .constraints import ConstraintBase
from .diagnostics import alpha_report, cost_report, risk_report
from .errors import OpoiseError, SolverCapabilityError, SolverNotAvailableError
from .infeasibility import find_conflict
from .models import Problem
from .result import ConstraintRowReport, Diagnostics, Result, Status
from .soft import penalty_value

_STATUS: dict[str, Status] = {
    "optimal": "optimal",
    "optimal_inaccurate": "optimal_inaccurate",
    "infeasible": "infeasible",
    "infeasible_inaccurate": "infeasible",
    "infeasible_or_unbounded": "infeasible",
    "unbounded": "unbounded",
    "unbounded_inaccurate": "unbounded",
}
"""Raw solver status to result status; every other raw status maps to error."""


def map_status(raw: str) -> Status:
    """Map a raw solver status onto the five result statuses.

    Anything the mapping does not name, including a cvxpy failure such as
    "solver_error" or a limit such as "user_limit", becomes "error".

    Parameters
    ----------
    raw : str
        Status string reported by the solver (or by run()).

    Returns
    -------
    Status
        "optimal", "optimal_inaccurate", "infeasible", "unbounded" or
        "error".
    """
    return _STATUS.get(raw, "error")


def evaluate_rows(
    rows: list[Row],
    binding_tol: float,
    duals: Mapping[str, float | None] | None = None,
    constraints: Mapping[str, ConstraintBase] | None = None,
) -> list[ConstraintRowReport]:
    """Measure every row at the solution and flag binding and violated rows.

    The slack of an element is its smallest distance to a finite bound,
    negative when the element is outside it. The tolerance is binding_tol
    times max(1, the size of the bound that gave the slack), so it is absolute
    for unit-scale bounds and relative above them.

    Parameters
    ----------
    rows : list of Row
        Rows of a compiled problem, with solver values on their expressions.
    binding_tol : float
        Base tolerance for a row to count as binding.
    duals : mapping of str to float or None, optional
        Shadow price per row label, as returned by compiler.row_duals; omitted
        or None leaves every report's dual at None.
    constraints : mapping of str to ConstraintBase, optional
        The problem's constraints by name; a row of a constraint with a soft
        specification is reported as soft with its penalty, a row of a
        prioritised constraint as priority with its level, and every row is
        reported as hard with penalty 0 when the mapping is omitted or None.

    Returns
    -------
    list of ConstraintRowReport
        One report per row element, in row order then label order.

    Raises
    ------
    OpoiseError
        If a row element has no finite bound at all, which no builder
        produces.
    """
    reports: list[ConstraintRowReport] = []
    for row in rows:
        constraint = None if constraints is None else constraints.get(row.constraint)
        spec = getattr(constraint, "soft", None)
        priority = getattr(constraint, "priority", None)
        mode = "soft" if spec is not None else ("priority" if priority is not None else "hard")
        values = np.asarray(row.expr.value, dtype=float).reshape(-1)
        for position, label in enumerate(row.labels):
            value = float(values[position])
            lower = float(row.lower[position])
            upper = float(row.upper[position])
            sides: list[tuple[float, float]] = []
            if np.isfinite(lower):
                sides.append((value - lower, lower))
            if np.isfinite(upper):
                sides.append((upper - value, upper))
            if not sides:
                raise OpoiseError(f"internal: row '{label}' has no finite bound")
            slack, bound = min(sides, key=lambda side: side[0])
            tolerance = binding_tol * max(1.0, abs(bound))
            violation = max(0.0, -float(slack))
            reports.append(
                ConstraintRowReport(
                    constraint=row.constraint,
                    row=label,
                    value=value,
                    lower=lower if np.isfinite(lower) else None,
                    upper=upper if np.isfinite(upper) else None,
                    slack=float(slack),
                    binding=bool(abs(slack) <= tolerance),
                    violated=bool(slack < -tolerance),
                    dual=None if duals is None else duals.get(label),
                    mode=mode,
                    violation=violation,
                    penalty=0.0 if spec is None else penalty_value(spec, violation),
                    priority=priority,
                )
            )
    return reports


def _optimal_result(
    problem: Problem,
    compiled: CompiledProblem,
    status: Status,
    seconds: float,
    objective_value: float,
    message: str,
) -> Result:
    """Measure the solved weights of a compiled problem and build its Result.

    The weights come from the compilation context, the row reports and duals
    from the compiled rows and their parts, so the caller must have solved a
    problem built from these rows and parts. The objective value is passed in
    because the solved problem need not be compiled.cvx (a hierarchy solves
    capped copies of it).

    Parameters
    ----------
    problem : Problem
        The problem that was compiled.
    compiled : CompiledProblem
        Compiled problem whose variable and rows hold the solution values.
    status : Status
        "optimal" or "optimal_inaccurate".
    seconds : float
        Solver seconds to report.
    objective_value : float
        Optimal value of the solved problem.
    message : str
        Message of the result.

    Returns
    -------
    Result
        The result with weights, trades and diagnostics and no hierarchy.
    """
    settings = problem.settings
    context = compiled.context
    weights_vector = np.asarray(context.w.value, dtype=float).reshape(-1)
    weights = {
        asset_id: float(weights_vector[position]) for position, asset_id in enumerate(context.ids)
    }
    trades = {
        asset_id: float(weights_vector[position] - context.w0[position])
        for position, asset_id in enumerate(context.ids)
    }
    reports = evaluate_rows(
        compiled.rows,
        settings.binding_tol,
        row_duals(compiled),
        {constraint.name: constraint for constraint in problem.constraints},
    )
    diagnostics = Diagnostics(
        portfolio=risk_report(problem, weights),
        active=(
            risk_report(problem, weights, active=True) if problem.benchmark is not None else None
        ),
        beta=float(context.beta @ weights_vector) if context.beta is not None else None,
        turnover=float(sum(abs(trade) for trade in trades.values())),
        constraints=reports,
        binding=[report.row for report in reports if report.binding],
        relaxed=[report.row for report in reports if report.mode != "hard" and report.violated],
        penalty=float(sum(report.penalty for report in reports)),
        alpha=alpha_report(problem, weights),
        costs=cost_report(problem, weights),
    )
    return Result(
        status=status,
        solver=settings.solver,
        solve_seconds=seconds,
        objective_value=objective_value,
        weights=weights,
        trades=trades,
        diagnostics=diagnostics,
        message=message,
    )


def solve(problem: Problem) -> Result:
    """Solve a problem and return its weights, diagnostics and status.

    The solver is chosen by the problem settings. A solver that is not
    installed, or OSQP asked for a problem with second-order cone rows or a cone objective term, raises
    because they are configuration errors; an infeasible, unbounded or failed
    solve is a status with a message and no portfolio.

    Parameters
    ----------
    problem : Problem
        The validated problem to solve.

    Returns
    -------
    Result
        Status, solver, solve seconds and, for the two optimal statuses, the
        objective value, weights, trades and diagnostics. solve_seconds counts
        the solver call only, not compilation or measurement.

    Raises
    ------
    SolverNotAvailableError
        If the requested solver is not installed ("solver {name} is not
        installed (installed: [...])").
    SolverCapabilityError
        If the solver is OSQP and the problem has cone rows or a cone objective
        term ("OSQP solves QPs only; ..."), or if the problem has a
        share-of-risk cap and the solver is OSQP ("OSQP solves QPs only; the
        share-of-risk subproblems ...").

    Notes
    -----
    A problem with a GroupRiskShareCap constraint is not convex; it goes
    through opoise.sca, which iterates convex subproblems and reports whether
    it converged. The result then also carries a ScaReport.

    A problem with a prioritised constraint is first solved as stated. If that
    is infeasible, opoise.hierarchy relaxes the priority levels one at a time
    and solves the problem again with every level held at its best value; the
    result then carries a HierarchyReport, and the status is optimal when that
    last solve is. Any other outcome of the first solve is returned as it is,
    with a HierarchyReport that says nothing was relaxed.

    With settings.post_trade set, the result also carries a PostTradeReport:
    the solve runs as stated first, then opoise.post_trade removes the trades
    smaller than min_trade and measures the filtered portfolio. The status,
    weights and diagnostics of the result stay those of the unfiltered
    optimum; the filtered portfolio is in post_trade.weights.

    Examples
    --------
    >>> from opoise import Budget, Problem, RiskTerm, solve, synthetic_data
    >>> data = synthetic_data()
    >>> result = solve(Problem(universe=data.universe, risk_model=data.risk_model,
    ...                        objective=[RiskTerm(aversion=1.0)],
    ...                        constraints=[Budget(name="budget")]))
    >>> result.status, len(result.weights)
    ('optimal', 20)
    """
    settings = problem.settings
    installed = cp.installed_solvers()
    if settings.solver not in installed:
        raise SolverNotAvailableError(
            f"solver {settings.solver} is not installed (installed: {sorted(installed)})"
        )
    spec = settings.post_trade
    if spec is not None:
        from .post_trade import apply_post_trade

        core = problem.model_copy(
            update={"settings": settings.model_copy(update={"post_trade": None})}
        )
        # shortcut: model_copy skips re-validation; only post_trade changed
        return apply_post_trade(problem, solve(core), spec)
    if any(getattr(constraint, "requires_integer", False) for constraint in problem.constraints):
        from .mip import solve_mip

        return solve_mip(problem)
    if any(constraint.requires_sca for constraint in problem.constraints):
        from .sca import solve_sca

        return solve_sca(problem)
    compiled = compile_problem(problem)
    if settings.solver == "OSQP" and not compiled.cvx.is_qp():
        raise SolverCapabilityError(
            "OSQP solves QPs only; this problem has cone rows "
            "(risk_cap, group_risk_cap, or a transaction_cost_cap with market impact) "
            "or a cone objective term (alpha_uncertainty, risk_std, or transaction_cost with impact_power 1.5); "
            "use CLARABEL, SCS or MOSEK"
        )
    raw, seconds, error = run(compiled.cvx, settings)
    prioritised = any(constraint.priority is not None for constraint in problem.constraints)
    from .hierarchy import _as_stated, solve_hierarchy

    if raw == "solver_error":
        result = Result(status="error", solver=settings.solver, solve_seconds=seconds, message=error)
        return _as_stated(problem, result) if prioritised else result
    status = map_status(raw)
    if status in ("optimal", "optimal_inaccurate"):
        result = _optimal_result(
            problem,
            compiled,
            status,
            seconds,
            float(cast(float, compiled.cvx.value)),
            "solver reported reduced accuracy" if status == "optimal_inaccurate" else "",
        )
        return _as_stated(problem, result) if prioritised else result
    if status == "infeasible":
        if prioritised:
            return solve_hierarchy(problem, seconds)
        if settings.diagnose_infeasibility:
            report = find_conflict(problem)
            return Result(
                status="infeasible",
                solver=settings.solver,
                solve_seconds=seconds,
                infeasibility=report,
                message=report.message,
            )
        return Result(
            status="infeasible",
            solver=settings.solver,
            solve_seconds=seconds,
            message="infeasible (diagnosis disabled)",
        )
    result = Result(
        status=status, solver=settings.solver, solve_seconds=seconds, message=f"solver status {raw}"
    )
    return _as_stated(problem, result) if prioritised else result
