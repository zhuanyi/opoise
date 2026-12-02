"""Compile a Problem into a cvxpy problem, and call the solver.

Each constraint builds its own Row (a scalar or a vector of expressions with
element-wise bounds) and the compiler emits cvxpy constraints from it:
equalities, lower and upper inequalities, one vector constraint per non-empty
index set. Each objective term builds its own cvxpy expression; the compiler
checks that it is a scalar and convex (or affine) and minimises the sum. The
built-in terms are aversion times a squared norm of the risk parts, so built-in
problems are quadratic or second-order cone programs.

run() is the only place the package calls a solver; optimize.solve and the
infeasibility diagnosis both go through it.
"""
from __future__ import annotations

import time
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import cvxpy as cp
import numpy as np

from .context import CompileContext, Row
from .errors import OpoiseError
from .models import Problem, SolverSettings
from .soft import SoftSpec

if TYPE_CHECKING:
    from .constraints import ConstraintBase
    from .objectives import ObjectiveBase


def _curvature(expr: cp.Expression) -> str:
    """Return the curvature of an expression as one short word."""
    if expr.is_affine():
        return "affine"
    if expr.is_convex():
        return "convex"
    if expr.is_concave():
        return "concave"
    return "neither convex nor concave"


def _check_row(constraint: ConstraintBase, row: Row) -> None:
    """Check that a constraint built the row the compiler needs.

    Parameters
    ----------
    constraint : ConstraintBase
        The constraint whose build() produced the row.
    row : Row
        The row to check.

    Raises
    ------
    OpoiseError
        If the row names another constraint, if its labels and expression do
        not share their length, if the expression shape is not one-dimensional
        with one element per label ("constraint '<name>' of type '<tag>':
        build() returned an expression of shape ..."), or if the expression is
        neither affine nor a convex row with upper bounds only ("constraint
        '<name>' of type '<tag>': build() returned a non-DCP row (...)...").
    """
    tag = constraint.type
    if row.constraint != constraint.name:
        raise OpoiseError(
            f"constraint '{constraint.name}' of type '{tag}': "
            f"build() returned a row for constraint '{row.constraint}'"
        )
    shape = getattr(row.expr, "shape", None)
    if shape != (len(row.labels),):
        raise OpoiseError(
            f"constraint '{constraint.name}' of type '{tag}': build() returned an expression "
            f"of shape {shape} for {len(row.labels)} labels; "
            "it must be 1-D with one element per label"
        )
    if len({len(row.labels), len(row.lower), len(row.upper)}) != 1:
        raise OpoiseError(
            f"constraint '{constraint.name}' of type '{tag}': build() returned "
            f"{len(row.labels)} labels, {len(row.lower)} lower bounds and "
            f"{len(row.upper)} upper bounds"
        )
    curvature = _curvature(row.expr)
    if curvature != "affine" and not (row.convex and curvature == "convex"):
        raise OpoiseError(
            f"constraint '{constraint.name}' of type '{tag}': build() returned a non-DCP row "
            f"({curvature}); a row must be affine, or convex with upper bounds only"
        )


def _check_labels(constraint: ConstraintBase, row: Row, owners: dict[str, str]) -> None:
    """Check that the labels of a row are new, so every label keys one report.

    Parameters
    ----------
    constraint : ConstraintBase
        The constraint whose build() produced the row.
    row : Row
        The row to check.
    owners : dict of str to str
        Constraint name that owns each label seen so far; updated in place.

    Raises
    ------
    OpoiseError
        If a label repeats inside the row ("constraint '<name>' of type
        '<tag>': row label '<label>' appears more than once in its row") or
        belongs to a constraint compiled earlier ("constraint '<name>' of
        type '<tag>': row label '<label>' is already used by constraint
        '<other>'").
    """
    tag = constraint.type
    for label in row.labels:
        owner = owners.get(label)
        if owner == constraint.name:
            raise OpoiseError(
                f"constraint '{constraint.name}' of type '{tag}': "
                f"row label '{label}' appears more than once in its row"
            )
        if owner is not None:
            raise OpoiseError(
                f"constraint '{constraint.name}' of type '{tag}': "
                f"row label '{label}' is already used by constraint '{owner}'"
            )
        owners[label] = constraint.name


def _objective_term(index: int, term: ObjectiveBase, context: CompileContext) -> cp.Expression:
    """Build one objective term and check that Minimize can take it.

    Parameters
    ----------
    index : int
        Position of the term in the objective, for the error message.
    term : ObjectiveBase
        The term to build; any registered objective type.
    context : CompileContext
        Compilation context of the problem.

    Returns
    -------
    cvxpy.Expression
        The term's convex expression.

    Raises
    ------
    OpoiseError
        If build() returns something that is not a cvxpy expression
        ("objective term <i> of type '<tag>': build() must return a cvxpy
        expression, got <type>"), a non-scalar expression ("objective term <i>
        of type '<tag>': build() must return a scalar expression, got shape
        <shape>"), or a non-convex expression ("objective term <i> of type
        '<tag>': build() returned a non-convex expression (<curvature>);
        Minimize needs a convex term").
    """
    expression = term.build(context)
    if not isinstance(expression, cp.Expression):
        raise OpoiseError(
            f"objective term {index} of type '{term.type}': build() must return a "
            f"cvxpy expression, got {type(expression).__name__}"
        )
    if not expression.is_scalar():
        raise OpoiseError(
            f"objective term {index} of type '{term.type}': build() must return a "
            f"scalar expression, got shape {expression.shape}"
        )
    curvature = _curvature(expression)
    if curvature not in ("affine", "convex"):
        raise OpoiseError(
            f"objective term {index} of type '{term.type}': build() returned a non-convex "
            f"expression ({curvature}); Minimize needs a convex term"
        )
    return expression


RowKind = Literal["equality", "lower", "upper"]
"""Kind of one emitted constraint part."""


@dataclass
class RowPart:
    """One cvxpy constraint emitted from a row, and the labels it covers.

    Attributes
    ----------
    kind : str
        "equality" for elements whose bounds are equal, "lower" for elements
        with a finite lower bound only and "upper" for elements with a finite
        upper bound only.
    positions : numpy.ndarray
        Integer indices of the row's labels that this part covers, in
        ascending order.
    constraint : cvxpy.Constraint
        The emitted vector constraint over the selected elements.
    slack : cvxpy.Variable or None
        Elastic slack variable of a soft part, or None for a hard part.
    """

    kind: RowKind
    positions: np.ndarray
    constraint: cp.Constraint
    slack: cp.Variable | None = None


@dataclass
class CompiledProblem:
    """A cvxpy problem together with the rows it was built from.

    Attributes
    ----------
    cvx : cvxpy.Problem
        The assembled problem, ready for a solver.
    rows : list of Row
        Logical rows in problem order (a subset when constraint names were
        given); the result report and the row evaluation read them back.
    constraint_map : dict of str to list of cvxpy.Constraint
        Emitted cvxpy constraints per constraint name.
    context : CompileContext
        The context holding the weight variable and the sliced data.
    parts : dict of str to list of RowPart
        Emitted parts per constraint name, with the kind and index set of each
        one; row_duals reads them back.
    penalty : cvxpy.Expression or float
        Sum of the penalties of the soft rows, already part of the objective
        unless feasibility is set, in which case it is left out; 0.0 when no
        row is soft.
    """

    cvx: cp.Problem
    rows: list[Row]
    constraint_map: dict[str, list[cp.Constraint]]
    context: CompileContext
    parts: dict[str, list[RowPart]] = field(default_factory=dict)
    penalty: cp.Expression | float = 0.0


def emit_parts(row: Row) -> list[RowPart]:
    """Turn one Row into parts that keep the cvxpy constraint and its indices.

    Elements that are equal on both sides become equalities, the rest become
    lower and upper inequalities; each kind is emitted as one vector
    constraint over the elements of that kind, and the part records which
    labels that constraint covers.

    Parameters
    ----------
    row : Row
        The row to emit.

    Returns
    -------
    list of RowPart
        One part per non-empty index set, in equality, lower, upper order;
        empty when every element is unbounded (which no builder produces).

    Raises
    ------
    OpoiseError
        If the row is convex and carries a lower bound, which would not be a
        convex constraint ("constraint '<name>': convex row with a lower
        bound").
    """
    lower = np.asarray(row.lower, dtype=float)
    upper = np.asarray(row.upper, dtype=float)
    has_lower = np.isfinite(lower)
    has_upper = np.isfinite(upper)
    if row.convex and bool(has_lower.any()):
        raise OpoiseError(f"constraint '{row.constraint}': convex row with a lower bound")
    equality = has_lower & has_upper & (lower == upper)
    kinds: tuple[tuple[np.ndarray, RowKind], ...] = (
        (equality, "equality"),
        (has_lower & ~equality, "lower"),
        (has_upper & ~equality, "upper"),
    )
    emitted: list[RowPart] = []
    for mask, kind in kinds:
        positions = np.flatnonzero(mask)
        if positions.size == 0:
            continue
        selected = row.expr[positions]
        if kind == "equality":
            constraint = selected == lower[positions]
        elif kind == "lower":
            constraint = selected >= lower[positions]
        else:
            constraint = selected <= upper[positions]
        emitted.append(RowPart(kind, positions, constraint))
    return emitted


def emit(row: Row) -> list[cp.Constraint]:
    """Turn one Row into the cvxpy constraints that express its bounds.

    Elements that are equal on both sides become equalities, the rest become
    lower and upper inequalities; each kind is emitted as one vector
    constraint over the elements of that kind.

    Parameters
    ----------
    row : Row
        The row to emit.

    Returns
    -------
    list of cvxpy.Constraint
        One constraint per non-empty index set; empty when every element is
        unbounded (which no builder produces).

    Raises
    ------
    OpoiseError
        If the row is convex and carries a lower bound, which would not be a
        convex constraint ("constraint '<name>': convex row with a lower
        bound").
    """
    return [part.constraint for part in emit_parts(row)]


def emit_elastic(row: Row, spec: SoftSpec | None) -> tuple[list[RowPart], cp.Expression | float]:
    """Turn one Row into parts whose bounds may be violated at a price.

    Every finite lower bound gets a non-negative slack in ``expr >= lower -
    slack`` and every finite upper bound one in ``expr <= upper + slack``, so
    an element with both bounds (an equality included) is emitted as two
    inequalities with a slack each.

    Parameters
    ----------
    row : Row
        The row to emit.
    spec : SoftSpec or None
        The penalty on the slacks; None leaves them free (no penalty), which is
        how a relaxed row is built when a caller asks for it by name.

    Returns
    -------
    tuple
        The parts, each carrying its slack variable, and the penalty to add to
        the objective: ``penalty / scale`` times the sum of the slacks for the
        "l1" norm, ``penalty / scale ** 2`` times the sum of their squares for
        the "l2" norm, and 0.0 without a spec. A spec with penalty 0 emits
        nothing and returns ([], 0.0): the row is only monitored.

    Raises
    ------
    OpoiseError
        If the row is convex and carries a lower bound ("constraint '<name>':
        convex row with a lower bound").
    """
    lower = np.asarray(row.lower, dtype=float)
    upper = np.asarray(row.upper, dtype=float)
    has_lower = np.isfinite(lower)
    has_upper = np.isfinite(upper)
    if row.convex and bool(has_lower.any()):
        raise OpoiseError(f"constraint '{row.constraint}': convex row with a lower bound")
    if spec is not None and spec.penalty == 0:
        return [], 0.0
    parts: list[RowPart] = []
    positions_lower = np.flatnonzero(has_lower)
    positions_upper = np.flatnonzero(has_upper)
    if positions_lower.size:
        slack = cp.Variable(positions_lower.size, nonneg=True)
        constraint = row.expr[positions_lower] >= lower[positions_lower] - slack
        parts.append(RowPart("lower", positions_lower, constraint, slack))
    if positions_upper.size:
        slack = cp.Variable(positions_upper.size, nonneg=True)
        constraint = row.expr[positions_upper] <= upper[positions_upper] + slack
        parts.append(RowPart("upper", positions_upper, constraint, slack))
    penalty: cp.Expression | float = 0.0
    if spec is not None:
        for part in parts:
            if spec.norm == "l1":
                penalty = penalty + (spec.penalty / spec.scale) * cp.sum(part.slack)
            else:
                penalty = penalty + (spec.penalty / spec.scale**2) * cp.sum_squares(part.slack)
    return parts, penalty


def compile_problem(
    problem: Problem,
    constraint_names: Sequence[str] | None = None,
    feasibility: bool = False,
    w_ref: np.ndarray | None = None,
    relax: Collection[str] = (),
) -> CompiledProblem:
    """Compile a problem into a cvxpy problem.

    Parameters
    ----------
    problem : Problem
        The validated problem to compile.
    constraint_names : sequence of str or None
        Restrict the compiled constraints to these names (in problem order);
        None compiles every constraint of the problem.
    feasibility : bool
        Minimise the zero objective instead of the problem objective, which
        turns the problem into a pure feasibility question.
    w_ref : numpy.ndarray or None
        Linearisation point, in universe order, for a share-of-risk cap; the
        sequential approximation passes its previous iterate and a call
        without one fails on such a constraint.
    relax : collection of str
        Names of constraints to emit with free slacks and no penalty, on top of
        the constraints that are soft; every name must belong to the problem.

    Returns
    -------
    CompiledProblem
        The cvxpy problem, its rows in problem order, the emitted constraints
        per name and the compilation context.

    Raises
    ------
    ValueError
        If constraint_names or relax names a constraint the problem does not
        have ("unknown constraint name(s): ...").
    OpoiseError
        If a constraint builds a malformed or non-DCP row ("constraint
        '<name>' of type '<tag>': ..."), an objective term does not build a
        scalar convex cvxpy expression ("objective term <i> of type '<tag>':
        ..."), a share-of-risk
        cap has no linearisation point ("internal: group_risk_share_cap needs
        a linearisation point; call solve()"), two rows share a label
        ("constraint '<name>' of type '<tag>': row label '<label>' is already
        used by constraint '<other>'", or "... appears more than once in its
        row"), or the compiled problem is not DCP ("internal: compiled problem
        is not DCP").
    """
    context = CompileContext(problem, w_ref)
    selected = problem.constraints
    if constraint_names is not None:
        wanted = set(constraint_names)
        unknown = sorted(wanted - {constraint.name for constraint in problem.constraints})
        if unknown:
            raise ValueError(f"unknown constraint name(s): {', '.join(unknown)}")
        selected = [constraint for constraint in problem.constraints if constraint.name in wanted]
    unknown_relax = sorted(set(relax) - {constraint.name for constraint in problem.constraints})
    if unknown_relax:
        raise ValueError(f"unknown constraint name(s): {', '.join(unknown_relax)}")
    rows: list[Row] = []
    compiled_parts: dict[str, list[RowPart]] = {}
    constraint_map: dict[str, list[cp.Constraint]] = {}
    constraints: list[cp.Constraint] = []
    label_owner: dict[str, str] = {}
    penalty: cp.Expression | float = 0.0
    for constraint in selected:
        row = constraint.build(context)
        _check_row(constraint, row)
        _check_labels(constraint, row, label_owner)
        if constraint.soft is not None or constraint.name in relax:
            row_parts, extra = emit_elastic(row, constraint.soft)
            penalty = penalty + extra
        else:
            row_parts = emit_parts(row)
        emitted = [part.constraint for part in row_parts]
        rows.append(row)
        compiled_parts[constraint.name] = row_parts
        constraint_map[constraint.name] = emitted
        constraints.extend(emitted)
    constraints.extend(context.structural)
    if feasibility:
        objective = cp.Minimize(0)
    else:
        objective = cp.Minimize(
            sum(_objective_term(index, term, context) for index, term in enumerate(problem.objective))
            + penalty
        )
    cvx = cp.Problem(objective, constraints)
    if not cvx.is_dcp():
        raise OpoiseError("internal: compiled problem is not DCP")
    return CompiledProblem(
        cvx=cvx,
        rows=rows,
        constraint_map=constraint_map,
        context=context,
        parts=compiled_parts,
        penalty=penalty,
    )


def row_duals(compiled: CompiledProblem) -> dict[str, float | None]:
    """Return one shadow price per row label of a solved problem.

    Each label's dual is the sum over the parts that cover it, with the sign
    of the bound: an equality contributes minus its multiplier, a lower bound
    plus it and an upper bound minus it, so the result is the rate of change
    of the optimal objective when the bound that binds at the label moves up
    by one unit.

    Parameters
    ----------
    compiled : CompiledProblem
        A compiled problem whose solver call has returned optimal values and
        multipliers.

    Returns
    -------
    dict of str to float or None
        Dual per row label; None when the solver returned no multiplier for a
        contributing part, or when the row has no part at all.
    """
    duals: dict[str, float | None] = {}
    for row in compiled.rows:
        parts = compiled.parts.get(row.constraint, [])
        index = [{int(p): i for i, p in enumerate(part.positions)} for part in parts]
        values: list[np.ndarray | None] = []
        for part in parts:
            raw = part.constraint.dual_value
            values.append(None if raw is None else np.asarray(raw, dtype=float).reshape(-1))
        for position, label in enumerate(row.labels):
            total = 0.0
            found = False
            missing = False
            for part, lookup, value in zip(parts, index, values):
                i = lookup.get(position)
                if i is None:
                    continue
                found = True
                if value is None:
                    missing = True
                    continue
                multiplier = float(value[i])
                total += multiplier if part.kind == "lower" else -multiplier
            duals[label] = None if (missing or not found) else total
    return duals


def slack_total(compiled: CompiledProblem, names: Iterable[str]) -> cp.Expression:
    """Return the total slack of the elastic rows of the named constraints.

    The total is the sum of every slack variable of every part of the named
    constraints, so it is the plain sum of their violations in the units of
    their rows. A name with no slack (a hard row, or a monitor-only soft row)
    contributes nothing.

    Parameters
    ----------
    compiled : CompiledProblem
        A problem compiled with these constraints relaxed or soft, so that
        their parts carry slack variables.
    names : iterable of str
        Constraint names; every name must be a key of compiled.parts.

    Returns
    -------
    cvxpy.Expression
        The affine sum of the slack variables, or ``Constant(0.0)`` when the
        named constraints carry none.

    Raises
    ------
    KeyError
        If a name is not a constraint of the compiled problem.
    """
    total: cp.Expression = cp.Constant(0.0)
    for name in names:
        for part in compiled.parts[name]:
            if part.slack is not None:
                total = total + cp.sum(part.slack)
    return total


def run(cvx: cp.Problem, settings: SolverSettings) -> tuple[str, float, str]:
    """Call the solver on a compiled problem and report its raw outcome.

    The returned status is the solver's own status string, so a status the
    result mapping does not know (for instance "user_limit") stays visible.
    Solver failures never propagate as exceptions: a cvxpy SolverError and an
    option the solver rejects both come back as the status "solver_error" with
    the solver's message.

    Parameters
    ----------
    cvx : cvxpy.Problem
        The compiled problem to solve.
    settings : SolverSettings
        Solver name, options and verbose flag.

    Returns
    -------
    tuple
        (raw status, seconds spent in the solver call, message). The message
        is empty unless the status is "solver_error".

    Raises
    ------
    TypeError
        From the solver call when it rejects an argument with no
        solver_options set; such a call is a bug, not an input error.
    ValueError
        Same, for a solver that reports a bad call that way.
    """
    started = time.perf_counter()
    try:
        if cvx.is_mixed_integer():
            from .models import MipSettings
            mip = settings.mip if settings.mip is not None else MipSettings()
            scip_params = dict(mip.options)
            scip_params["limits/gap"] = mip.gap
            if mip.time_limit is not None:
                scip_params["limits/time"] = mip.time_limit
            cvx.solve(solver=mip.solver, verbose=settings.verbose, scip_params=scip_params)
        else:
            cvx.solve(solver=settings.solver, verbose=settings.verbose, **settings.solver_options)
    except cp.SolverError as error:
        return "solver_error", time.perf_counter() - started, str(error)
    except (TypeError, ValueError) as error:
        if not settings.solver_options:
            raise
        rejected = sorted(settings.solver_options)
        return (
            "solver_error",
            time.perf_counter() - started,
            f"{settings.solver} rejected solver_options {rejected}: {error}",
        )
    return cvx.status, time.perf_counter() - started, ""
