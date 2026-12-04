"""Scenario sweeps: solve many variants of one base problem and collect one record per scenario.

A sweep takes a ``Problem`` and a collection of parameter overrides, builds a
validated copy of the problem for each scenario, solves it, and returns the
status, metrics and full result.  Two input forms are supported: a dict of
lists (Cartesian product) or a list of dicts (explicit scenarios).

A parameter is named by a dotted path with optional bracket selectors:
``constraints[turnover].limit``, ``objective[risk].aversion``,
``settings.solver_options[max_iter]``.  Constraints are addressed by their
unique name; objective terms by position or unique type tag.

numpy and the standard library only at import; cvxpy is imported inside the
worker function so that ``import opoise`` leaves cvxpy unloaded.
"""
from __future__ import annotations

import itertools
import math
import multiprocessing
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from .models import Problem
from .result import Result, Status

__all__ = [
    "METRICS",
    "ScenarioRecord",
    "ScenarioResults",
    "apply_scenario",
    "run_scenarios",
    "scenario_frontier",
]

METRICS: tuple[str, ...] = (
    "objective_value",
    "total_risk",
    "active_risk",
    "expected_return",
    "active_expected_return",
    "turnover",
    "n_holdings",
    "transaction_cost",
    "beta",
    "solve_seconds",
)
"""Names of the ten metric fields on every :class:`ScenarioRecord`, in order."""

_SOLVED = ("optimal", "optimal_inaccurate")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class ScenarioRecord:
    """One scenario of a sweep: its parameters, status, metrics and full result.

    A record is frozen so it can be shared across worker processes and used as
    a dictionary key.  ``result`` carries the complete :class:`~opoise.Result`
    when ``keep_results`` was true and a solve ran; the metric fields are
    copies of the corresponding ``Result`` / ``Diagnostics`` values so that
    callers can compare scenarios without navigating the result tree.

    Attributes
    ----------
    index : int
        Position of the scenario in the input (product order for a dict of
        lists).
    params : dict[str, Any]
        The parameter key-value pairs as given by the caller.
    status : str
        One of ``"optimal"``, ``"optimal_inaccurate"``, ``"infeasible"``,
        ``"unbounded"``, ``"error"``.
    message : str
        Solver message, or ``"<ExceptionType>: <text>"`` for an error record.
    objective_value : float | None
        ``result.objective_value`` when solved.
    total_risk : float | None
        ``diagnostics.portfolio.total_risk`` when solved.
    active_risk : float | None
        ``diagnostics.active.total_risk`` when solved with a benchmark.
    expected_return : float | None
        ``diagnostics.alpha.expected_return`` when solved with alpha.
    active_expected_return : float | None
        ``diagnostics.alpha.active_expected_return`` with alpha and benchmark.
    turnover : float | None
        ``diagnostics.turnover`` (two-way) when solved.
    n_holdings : int | None
        Count of ``abs(weight) > holdings_tol`` when solved.
    transaction_cost : float | None
        ``diagnostics.costs.total`` when solved with a cost model.
    beta : float | None
        ``diagnostics.beta`` when solved with a benchmark.
    solve_seconds : float | None
        ``result.solve_seconds`` when a solve ran (``None`` for a build error).
    result : Result | None
        The full result object, or ``None`` when ``keep_results=False`` or no
        solve ran.
    """

    index: int
    params: dict[str, Any]
    status: Status
    message: str = ""
    objective_value: float | None = None
    total_risk: float | None = None
    active_risk: float | None = None
    expected_return: float | None = None
    active_expected_return: float | None = None
    turnover: float | None = None
    n_holdings: int | None = None
    transaction_cost: float | None = None
    beta: float | None = None
    solve_seconds: float | None = None
    result: Result | None = field(default=None, repr=False)

    @property
    def solved(self) -> bool:
        """True when the scenario has a portfolio (``optimal`` or ``optimal_inaccurate``)."""
        return self.status in _SOLVED

    def metrics(self) -> dict[str, float | None]:
        """Return the ten metric fields as a ``{name: value}`` dict."""
        return {name: getattr(self, name) for name in METRICS}


@dataclass(frozen=True)
class ScenarioResults:
    """The outcome of :func:`run_scenarios`: a list-like of :class:`ScenarioRecord`.

    Supports ``len``, iteration, integer indexing and slicing.  ``solved()``
    filters to the records that have a portfolio; ``to_rows()`` flattens each
    record into a dict suitable for ``pandas.DataFrame`` or ``csv.DictWriter``.

    Attributes
    ----------
    records : list[ScenarioRecord]
        The records in input order.
    n_requested : int
        How many scenarios were requested (may exceed ``len(records)`` after
        an interrupt).
    interrupted : bool
        True when the sweep was interrupted and some records are missing.
    """

    records: list[ScenarioRecord]
    n_requested: int
    interrupted: bool = False

    def __len__(self) -> int:
        """Return the number of records."""
        return len(self.records)

    def __iter__(self):
        """Iterate over the records."""
        return iter(self.records)

    def __getitem__(self, item):
        """Index or slice the records."""
        return self.records[item]

    def solved(self) -> list[ScenarioRecord]:
        """Return only the records whose status is ``optimal`` or ``optimal_inaccurate``."""
        return [r for r in self.records if r.solved]

    def to_rows(self) -> list[dict[str, Any]]:
        """Flatten each record into a dict: index, status, message, params, metrics.

        The result is ready for ``pandas.DataFrame(rows)`` or
        ``csv.DictWriter``.  Parameter keys appear in their original order and
        never collide with the fixed columns because they contain ``.`` or
        ``[``.
        """
        return [
            {"index": r.index, "status": r.status, "message": r.message, **r.params, **r.metrics()}
            for r in self.records
        ]


# ---------------------------------------------------------------- paths


def _fail(key: str, reason: str) -> ValueError:
    return ValueError(f"scenarios: key '{key}': {reason}")


def _parse(key: str) -> list[tuple[str, list[str]]]:
    steps: list[tuple[str, list[str]]] = []
    pos = 0
    while True:
        match = _IDENT.match(key, pos)
        if match is None:
            raise _fail(key, "malformed path (expected e.g. constraints[name].limit)")
        pos = match.end()
        selectors: list[str] = []
        while pos < len(key) and key[pos] == "[":
            end = key.find("]", pos)
            if end < 0 or end == pos + 1:
                raise _fail(key, "malformed path (expected e.g. constraints[name].limit)")
            selectors.append(key[pos + 1 : end])
            pos = end + 1
        steps.append((match.group(), selectors))
        if pos == len(key):
            return steps
        if key[pos] != ".":
            raise _fail(key, "malformed path (expected e.g. constraints[name].limit)")
        pos += 1


def _resolve(problem: Problem, key: str) -> tuple[tuple[str, Any], ...]:
    path: list[tuple[str, Any]] = []
    obj: Any = problem
    previous = "problem"
    for name, selectors in _parse(key):
        if obj is None:
            raise _fail(key, f"'{previous}' is None; nothing to address inside it")
        if not isinstance(obj, BaseModel):
            raise _fail(key, f"cannot address field '{name}' inside a {type(obj).__name__}")
        fields = list(type(obj).model_fields)
        if name not in fields:
            raise _fail(key, f"unknown field '{name}' on {type(obj).__name__} (fields: {', '.join(fields)})")
        parent_is_problem = isinstance(obj, Problem)
        path.append(("field", name))
        obj = getattr(obj, name)
        previous = name
        for selector in selectors:
            if obj is None:
                raise _fail(key, f"'{name}' is None; nothing to address inside it")
            if isinstance(obj, list):
                if parent_is_problem and name == "constraints":
                    names = [c.name for c in obj]
                    if selector not in names:
                        raise _fail(key, f"no constraint named '{selector}' (constraints: {', '.join(names)})")
                    index = names.index(selector)
                elif parent_is_problem and name == "objective" and not selector.isdigit():
                    tags = [getattr(t, "type", type(t).__name__) for t in obj]
                    hits = [i for i, tag in enumerate(tags) if tag == selector]
                    if not hits:
                        listing = ", ".join(f"{i}:{tag}" for i, tag in enumerate(tags))
                        raise _fail(key, f"no objective term '{selector}' (terms: {listing})")
                    if len(hits) > 1:
                        raise _fail(
                            key,
                            f"ambiguous objective term '{selector}' (indices {', '.join(map(str, hits))}); "
                            "use objective[<index>]",
                        )
                    index = hits[0]
                elif selector.isdigit():
                    index = int(selector)
                    if index >= len(obj):
                        raise _fail(key, f"index {index} of '{name}' is out of range (0..{len(obj) - 1})")
                else:
                    raise _fail(key, f"'{selector}' is not an index of the list '{name}'")
                path.append(("index", index))
                obj = obj[index]
            elif isinstance(obj, dict):
                if selector not in obj:
                    raise _fail(key, f"no key '{selector}' in '{name}' (keys: {', '.join(map(str, obj))})")
                path.append(("key", selector))
                obj = obj[selector]
            else:
                raise _fail(key, f"cannot select '[{selector}]' inside a {type(obj).__name__}")
    return tuple(path)


def _set(obj: Any, path: Sequence[tuple[str, Any]], value: Any) -> Any:
    if not path:
        return value
    (kind, ref), rest = path[0], path[1:]
    if kind == "field":
        data = {name: getattr(obj, name) for name in type(obj).model_fields}
        data[ref] = _set(data[ref], rest, value)
        return type(obj).model_validate(data)
    if kind == "index":
        items = list(obj)
        items[ref] = _set(items[ref], rest, value)
        return items
    mapping = dict(obj)
    mapping[ref] = _set(mapping[ref], rest, value)
    return mapping


def apply_scenario(problem: Problem, params: Mapping[str, Any]) -> Problem:
    """Build a validated copy of *problem* with the parameter overrides in *params*.

    Each key is a dotted path (``constraints[turnover].limit``); the target
    field is replaced and every model on the path is rebuilt through
    ``model_validate``, so all cross-field checks run.  The base problem is
    never mutated.

    Parameters
    ----------
    problem : Problem
        The base problem.
    params : Mapping[str, Any]
        ``{path: value}`` overrides.

    Returns
    -------
    Problem
        A new problem equal to one constructed by hand with the same values.

    Raises
    ------
    ValueError
        A path is malformed, references an unknown field or constraint name,
        or two keys address overlapping parameters.
    pydantic.ValidationError
        A value fails the target model's validation.
    """
    paths = _resolve_all(problem, [list(params)])
    return _build(problem, dict(params), paths)


def _build(problem: Problem, params: dict[str, Any], paths: dict[str, tuple]) -> Problem:
    data = {name: getattr(problem, name) for name in type(problem).model_fields}
    for key, value in params.items():
        path = paths[key]
        top = path[0][1]
        data[top] = _set(data[top], path[1:], value)
    return Problem.model_validate(data)


def _overlap(a: tuple, b: tuple) -> bool:
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def _resolve_all(problem: Problem, key_sets: Iterable[Iterable[str]]) -> dict[str, tuple]:
    paths: dict[str, tuple] = {}
    for keys in key_sets:
        for key in keys:
            if key not in paths:
                paths[key] = _resolve(problem, key)
    for keys in key_sets:
        ordered = list(keys)
        for i, first in enumerate(ordered):
            for second in ordered[i + 1 :]:
                if _overlap(paths[first], paths[second]):
                    raise ValueError(f"scenarios: keys '{first}' and '{second}' address overlapping parameters")
    return paths


# ---------------------------------------------------------------- input


def _values(key: Any, values: Any) -> list[Any]:
    if isinstance(values, np.ndarray) and values.ndim == 1:
        return values.tolist()
    if isinstance(values, (list, tuple, range)):
        return list(values)
    raise ValueError(f"scenarios: key '{key}': expected a list of values")


def _expand(scenarios: Any, max_scenarios: int) -> list[dict[str, Any]]:
    if isinstance(scenarios, Mapping):
        if not scenarios:
            raise ValueError("scenarios: no scenarios given")
        columns: dict[str, list[Any]] = {}
        for key, values in scenarios.items():
            if not isinstance(key, str):
                raise ValueError(f"scenarios: key {key!r} is not a string")  # noqa: TRY004 - contract is ValueError
            columns[key] = _values(key, values)
            if not columns[key]:
                raise ValueError(f"scenarios: key '{key}': empty list of values")
        count = math.prod(len(v) for v in columns.values())
        _guard(count, max_scenarios)
        names = list(columns)
        return [dict(zip(names, combo)) for combo in itertools.product(*columns.values())]
    if isinstance(scenarios, Sequence) and not isinstance(scenarios, (str, bytes)):
        if not scenarios:
            raise ValueError("scenarios: no scenarios given")
        _guard(len(scenarios), max_scenarios)
        out = []
        for i, item in enumerate(scenarios):
            if not isinstance(item, Mapping):
                raise ValueError(f"scenarios[{i}]: expected a dict of parameters")  # noqa: TRY004 - contract is ValueError
            for key in item:
                if not isinstance(key, str):
                    raise ValueError(f"scenarios[{i}]: key {key!r} is not a string")  # noqa: TRY004 - contract is ValueError
            out.append({k: (v.tolist() if isinstance(v, np.generic) else v) for k, v in item.items()})
        return out
    raise ValueError("scenarios: expected a dict of lists or a list of dicts")


def _guard(count: int, limit: int) -> None:
    if count > limit:
        raise ValueError(
            f"scenarios: {count} scenarios exceed max_scenarios={limit}; pass a larger max_scenarios to run them"
        )


# ---------------------------------------------------------------- one scenario


def _metrics(result: Result, tol: float) -> dict[str, Any]:
    out: dict[str, Any] = {"objective_value": result.objective_value, "solve_seconds": result.solve_seconds}
    diag = result.diagnostics
    if diag is not None:
        out["total_risk"] = diag.portfolio.total_risk
        out["active_risk"] = diag.active.total_risk if diag.active is not None else None
        out["turnover"] = diag.turnover
        out["beta"] = diag.beta
        if diag.alpha is not None:
            out["expected_return"] = diag.alpha.expected_return
            out["active_expected_return"] = diag.alpha.active_expected_return
        if diag.costs is not None:
            out["transaction_cost"] = diag.costs.total
    if result.weights is not None:
        out["n_holdings"] = sum(1 for w in result.weights.values() if abs(w) > tol)
    return out


def _run_one(
    base: Problem, index: int, params: dict[str, Any], paths: dict[str, tuple], keep: bool, tol: float
) -> ScenarioRecord:
    try:
        problem = _build(base, params, paths)
        from .optimize import solve

        result = solve(problem)
    except Exception as error:  # noqa: BLE001 - failure isolation: every Exception becomes a record
        return ScenarioRecord(index=index, params=params, status="error", message=f"{type(error).__name__}: {error}")
    return ScenarioRecord(
        index=index,
        params=params,
        status=result.status,
        message=result.message,
        result=result if keep else None,
        **_metrics(result, tol),
    )


_BASE: Problem | None = None


def _init_worker(problem: Problem) -> None:
    global _BASE
    _BASE = problem


def _task(index: int, params: dict[str, Any], paths: dict[str, tuple], keep: bool, tol: float) -> ScenarioRecord:
    if _BASE is None:
        raise RuntimeError("scenarios: worker was not initialised")
    return _run_one(_BASE, index, params, paths, keep, tol)


def _check_picklable_types(problem: Problem) -> None:
    for item in [*problem.constraints, *problem.objective]:
        if type(item).__module__ == "__main__":
            raise ValueError(
                f"n_jobs: {type(item).__name__} is defined in __main__ and cannot be sent to worker processes; "
                "define it in an importable module or use n_jobs=1"
            )


def _terminate(executor: ProcessPoolExecutor) -> None:
    terminate = getattr(executor, "terminate_workers", None)
    if terminate is not None:
        terminate()
    else:  # shortcut: Python < 3.14 has no public terminate; revisit when 3.12/3.13 support is dropped
        for process in list(getattr(executor, "_processes", {}).values()):
            process.terminate()


def run_scenarios(
    problem: Problem,
    scenarios: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]],
    *,
    n_jobs: int = 1,
    max_scenarios: int = 10_000,
    keep_results: bool = True,
    holdings_tol: float = 1e-6,
    on_interrupt: Literal["return", "raise"] = "return",
) -> ScenarioResults:
    """Solve many variants of one problem and return one record per scenario.

    *scenarios* is either a dict of lists (Cartesian product, first key
    slowest) or a list of dicts (explicit scenarios in order).  Each key is a
    dotted path into the problem, for example ``constraints[turnover].limit``
    or ``objective[risk].aversion``.  Every scenario is a validated copy of
    the base problem; an invalid value, an infeasible solve or a solver error
    becomes a record with ``status="error"`` or the solver's own status; the
    sweep never aborts on a single-scenario failure.

    Parameters
    ----------
    problem : Problem
        The base problem.  It is never mutated.
    scenarios : Mapping[str, Sequence] | Sequence[Mapping]
        A dict of lists (product) or a list of dicts (explicit).
    n_jobs : int, default 1
        Number of worker processes.  ``1`` (default) runs serially in-process.
        ``> 1`` uses ``spawn`` worker processes; results are identical to the
        serial run and in input order.
    max_scenarios : int, default 10000
        Refuse to expand a product larger than this.  The count is computed
        from the lengths before anything is materialised.
    keep_results : bool, default True
        When False, ``record.result`` is ``None`` on every record (the metrics
        are still copied).
    holdings_tol : float, default 1e-6
        Threshold for ``n_holdings``: count of ``abs(weight) > holdings_tol``.
    on_interrupt : {"return", "raise"}, default "return"
        ``"return"``: return the records finished so far with
        ``interrupted=True`` and a ``RuntimeWarning``.  ``"raise"``: re-raise
        the ``KeyboardInterrupt``.

    Returns
    -------
    ScenarioResults
        A list-like of :class:`ScenarioRecord` in input order.

    Raises
    ------
    ValueError
        Bad ``n_jobs``, ``max_scenarios`` or ``on_interrupt``; wrong shape of
        *scenarios*; empty container; non-string key; a value list is not a
        list/tuple/range/1-D array; an empty value list; too many scenarios;
        a path is malformed or references an unknown field, constraint name or
        objective tag; two keys address overlapping parameters; a
        ``__main__``-defined class with ``n_jobs > 1``.
    """
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs < 1:
        raise ValueError("n_jobs: expected an integer >= 1")
    if isinstance(max_scenarios, bool) or not isinstance(max_scenarios, int) or max_scenarios < 1:
        raise ValueError("max_scenarios: expected an integer >= 1")
    if on_interrupt not in ("return", "raise"):
        raise ValueError("on_interrupt: expected 'return' or 'raise'")
    expanded = _expand(scenarios, max_scenarios)
    paths = _resolve_all(problem, [list(p) for p in expanded])
    count = len(expanded)
    if n_jobs > 1 and count > 1:
        _check_picklable_types(problem)
    records: dict[int, ScenarioRecord] = {}
    interrupted = False
    if n_jobs == 1 or count == 1:
        try:
            for index, params in enumerate(expanded):
                records[index] = _run_one(problem, index, params, paths, keep_results, holdings_tol)
        except KeyboardInterrupt:
            interrupted = True
    else:
        executor = ProcessPoolExecutor(
            max_workers=min(n_jobs, count),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(problem,),
        )
        futures: list[Any] = []
        try:
            futures = [executor.submit(_task, i, p, paths, keep_results, holdings_tol) for i, p in enumerate(expanded)]
            for index, future in enumerate(futures):
                try:
                    records[index] = future.result()
                except Exception as error:  # noqa: BLE001 - failure isolation: every Exception becomes a record
                    records[index] = ScenarioRecord(
                        index=index,
                        params=expanded[index],
                        status="error",
                        message=f"{type(error).__name__}: {error}",
                    )
            executor.shutdown(wait=True)
        except KeyboardInterrupt:
            interrupted = True
            for future in futures:
                future.cancel()
            _terminate(executor)
            for index, future in enumerate(futures):
                if future.done() and not future.cancelled() and future.exception() is None:
                    records[index] = future.result()
            executor.shutdown(wait=False, cancel_futures=True)
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
    interrupted = interrupted and len(records) < count
    if interrupted:
        if on_interrupt == "raise":
            raise KeyboardInterrupt
        warnings.warn(
            f"run_scenarios interrupted after {len(records)} of {count} scenarios",
            RuntimeWarning,
            stacklevel=2,
        )
    return ScenarioResults([records[i] for i in sorted(records)], count, interrupted)


# ---------------------------------------------------------------- frontier


def scenario_frontier(
    records: Iterable[ScenarioRecord],
    metrics: Mapping[str, Literal["min", "max"]],
    *,
    tol: float = 1e-5,
) -> list[ScenarioRecord]:
    """Return the non-dominated records for the chosen metrics.

    A record *p* dominates *q* when it is not worse in any chosen metric and
    strictly better in at least one.  Two values are considered equal when
    ``abs(a - b) <= tol * max(1, abs(a), abs(b))``; equal records do not
    dominate each other and are all kept.  Only solved records with every
    chosen metric not ``None`` are eligible; the rest are skipped silently.

    Parameters
    ----------
    records : Iterable[ScenarioRecord]
        The records to filter (a :class:`ScenarioResults` or any iterable).
    metrics : Mapping[str, {"min", "max"}]
        At least two metric names from :data:`METRICS` with a direction.
    tol : float, default 1e-5
        Relative tolerance for equality.  ``0.0`` is exact comparison.

    Returns
    -------
    list[ScenarioRecord]
        The non-dominated records in input order.

    Raises
    ------
    ValueError
        Fewer than two metrics, an unknown metric name, or a direction that is
        not ``"min"`` or ``"max"``.
    """
    if len(metrics) < 2:
        raise ValueError("metrics: expected at least two metrics")
    for name, direction in metrics.items():
        if name not in METRICS:
            raise ValueError(f"metrics: unknown metric '{name}' (metrics: {', '.join(METRICS)})")
        if direction not in ("min", "max"):
            raise ValueError(f"metrics: '{name}': direction must be 'min' or 'max'")
    names = list(metrics)
    sign = [1.0 if metrics[n] == "min" else -1.0 for n in names]
    rows = []
    for record in records:
        values = [getattr(record, n) for n in names]
        if record.solved and all(v is not None for v in values):
            rows.append((record, [s * float(v) for s, v in zip(sign, values)]))

    def equal(a: float, b: float) -> bool:
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))

    def dominates(a: list[float], b: list[float]) -> bool:
        better = False
        for x, y in zip(a, b):
            if equal(x, y):
                continue
            if x > y:
                return False
            better = True
        return better

    return [r for r, v in rows if not any(dominates(u, v) for _, u in rows if u is not v)]
