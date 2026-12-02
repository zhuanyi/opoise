"""Mixed-integer solve path: MIP solve, pattern extraction, polish, assembly.

A problem with discrete constraints is first solved by a mixed-integer solver
(SCIP), then polished: the discrete pattern (which names are held, which are
traded) is fixed and the remaining convex problem is re-solved by the
continuous solver, which returns accurate weights and conditional duals.
"""
from __future__ import annotations

import time
from typing import Literal, cast

import cvxpy as cp
import numpy as np

from .compiler import compile_problem, run
from .constraints import (
    Cardinality,
    GroupCardinality,
    MinHolding,
    MinTradeSize,
    RoundLots,
    TradeCount,
)
from .constraints.holding import AssetBounds, Bounds
from .errors import SolverCapabilityError, SolverNotAvailableError
from .models import MipSettings, Problem
from .result import ConstraintRowReport, Diagnostics, MipReport, Result
from .soft import penalty_value

PATTERN_TOL = 1e-6
"""Threshold for held/traded pattern detection from weights."""


class _PolishConflict(Exception):
    """Raised when held/traded pins produce lo > hi for one asset after all pins."""

    def __init__(self, asset_id: str) -> None:
        self.asset_id = asset_id
        super().__init__(asset_id)

# Map cvxpy 1.9.3 SCIP raw statuses to MipReport.stop
_SCIP_STOP = {
    "optimal": "optimal",
    "gaplimit": "gap",
    "timelimit": "time_limit",
    "nodelimit": "node_limit",
    "totalnodelimit": "node_limit",
    "stallnodelimit": "node_limit",
    "memlimit": "other",
}


def _outcome(cvx: cp.Problem) -> dict:
    """Read SCIP's raw outcome from cvxpy's solver_stats.

    shortcut: this reads cvxpy's SCIP interface internals pinned at 1.9.3;
    revisit on a cvxpy upgrade.
    """
    if cvx.solver_stats is None:
        # No solver stats available (e.g. time limit with no feasible point)
        return {
            "raw_status": cvx.status or "other",
            "stop": _SCIP_STOP.get(cvx.status or "other", "other"),
            "solver_gap": None,
            "best_bound": None,
            "solver_objective": None,
            "nodes": None,
        }
    extra = cast(dict, cvx.solver_stats.extra_stats)
    model = extra.get("model")
    raw_status = extra.get("scip_status", cvx.status)
    result = {
        "raw_status": raw_status,
        "stop": _SCIP_STOP.get(raw_status, "other"),
        "solver_gap": None,
        "best_bound": None,
        "solver_objective": None,
        "nodes": None,
    }
    if model is not None:
        try:
            result["solver_gap"] = model.getGap()
        except Exception:  # noqa: BLE001, S110
            pass
        try:
            result["best_bound"] = model.getDualbound()
        except Exception:  # noqa: BLE001, S110
            pass
        try:
            result["solver_objective"] = model.getPrimalbound()
        except Exception:  # noqa: BLE001, S110
            pass
        try:
            result["nodes"] = model.getNNodes()
        except Exception:  # noqa: BLE001, S110
            pass
    return result


def _pattern(problem: Problem, weights_vec: np.ndarray) -> tuple[list[str], list[str]]:
    """Extract held and traded names from weights."""
    ids = problem.universe.ids()
    holdings = problem.initial_holdings
    w0 = np.fromiter(
        (holdings.get(asset_id, 0.0) for asset_id in ids),
        dtype=float, count=len(ids),
    )
    held = [asset_id for asset_id, w in zip(ids, weights_vec) if abs(w) > PATTERN_TOL]
    traded = [asset_id for asset_id, w, w0_i in zip(ids, weights_vec, w0)
              if abs(w - w0_i) > PATTERN_TOL]
    return held, traded


def _minimum_holdings(problem: Problem) -> dict[str, float] | None:
    """Return per-asset minimum holding sizes from MinHolding constraints.

    When several MinHolding constraints cover the same asset the largest
    size wins.  Returns a dict mapping asset_id to its minimum size, or
    None if no MinHolding constraint exists.  Assets exempted (size 0)
    are not included in the returned dict.
    """
    result: dict[str, float] = {}
    ids = problem.universe.ids()
    for c in problem.constraints:
        if getattr(c, "type", None) == "min_holding":
            c = cast(MinHolding, c)
            for asset_id in ids:
                size = c.per_asset.get(asset_id, c.size)
                if size > 0:
                    result[asset_id] = max(result.get(asset_id, 0.0), size)
    return result if result else None


def _minimum_trades(problem: Problem) -> dict[str, float] | None:
    """Return per-asset minimum trade sizes from MinTradeSize constraints.

    When several MinTradeSize constraints cover the same asset the largest
    size wins.  Returns a dict mapping asset_id to its minimum size, or
    None if no MinTradeSize constraint exists.  Assets exempted (size 0)
    are not included in the returned dict.
    """
    result: dict[str, float] = {}
    ids = problem.universe.ids()
    for c in problem.constraints:
        if getattr(c, "type", None) == "min_trade_size":
            c = cast(MinTradeSize, c)
            for asset_id in ids:
                size = c.per_asset.get(asset_id, c.size)
                if size > 0:
                    result[asset_id] = max(result.get(asset_id, 0.0), size)
    return result if result else None


def _lot_sizes(problem: Problem) -> dict[str, float] | None:
    """Return per-asset lot sizes from RoundLots constraints.

    V9 (models.py) refuses more than one RoundLots covering the same asset,
    so each asset here has exactly one lot source.  Returns a dict mapping
    asset_id to its lot size, or None if no RoundLots constraint exists.
    """
    result: dict[str, float] = {}
    ids = problem.universe.ids()
    for c in problem.constraints:
        if getattr(c, "type", None) == "round_lots":
            c = cast(RoundLots, c)
            default_lot = getattr(c, "lot", None)
            for asset_id in ids:
                lot_val = c.per_asset.get(asset_id, default_lot)
                if lot_val is not None and lot_val > 0:
                    result[asset_id] = lot_val
    return result if result else None


def _discrete_reports(
    problem: Problem,
    ids: list[str],
    weights_vec: np.ndarray,
    settings,
) -> list[ConstraintRowReport]:
    """Build ConstraintRowReport entries for discrete constraints.

    Handles ``cardinality`` and ``group_cardinality``.  MinHolding produces
    no rows.  The tolerance scale matches ``optimize.evaluate_rows``: the
    slack is measured against the tighter side and the scale is
    ``binding_tol * max(1, |bound|)`` on that side.
    """
    reports: list[ConstraintRowReport] = []
    for constraint in problem.constraints:
        if not getattr(constraint, "requires_integer", False):
            continue
        ctype = getattr(constraint, "type", None)
        if ctype == "trade_count":
            constraint = cast(TradeCount, constraint)
            w0_vec = np.fromiter(
                (problem.initial_holdings.get(aid, 0.0) for aid in ids),
                dtype=float, count=len(ids),
            )
            value = sum(1 for i in range(len(ids)) if abs(weights_vec[i] - w0_vec[i]) > PATTERN_TOL)
            upper_val = float(constraint.upper)
            slack = upper_val - value
            tolerance = settings.binding_tol * max(1.0, abs(upper_val))
            binding = abs(slack) <= tolerance
            violated = slack < -tolerance
            mode = "soft" if constraint.soft is not None else ("priority" if constraint.priority is not None else "hard")
            violation = max(0.0, -float(slack))
            penalty_val = 0.0 if constraint.soft is None else penalty_value(constraint.soft, violation)
            reports.append(ConstraintRowReport(
                constraint=constraint.name,
                row=constraint.name,
                value=float(value),
                lower=None,
                upper=upper_val,
                slack=float(slack),
                binding=binding,
                violated=violated,
                dual=None,
                mode=mode,
                violation=violation,
                penalty=penalty_val,
                priority=constraint.priority,
            ))
        elif ctype == "cardinality":
            constraint = cast(Cardinality, constraint)
            exclude_set = set(constraint.exclude)
            counted = [i for i, aid in enumerate(ids) if aid not in exclude_set]
            value = sum(1 for i in counted if abs(weights_vec[i]) > PATTERN_TOL)
            lower_val = -np.inf if constraint.lower is None else float(constraint.lower)
            upper_val = np.inf if constraint.upper is None else float(constraint.upper)
            sides: list[tuple[float, float]] = []
            if np.isfinite(lower_val):
                sides.append((value - lower_val, lower_val))
            if np.isfinite(upper_val):
                sides.append((upper_val - value, upper_val))
            if not sides:
                continue
            slack, bound = min(sides, key=lambda s: s[0])
            tolerance = settings.binding_tol * max(1.0, abs(bound))
            binding = abs(slack) <= tolerance
            violated = slack < -tolerance
            mode = "soft" if constraint.soft is not None else ("priority" if constraint.priority is not None else "hard")
            violation = max(0.0, -float(slack))
            penalty_val = 0.0 if constraint.soft is None else penalty_value(constraint.soft, violation)
            reports.append(ConstraintRowReport(
                constraint=constraint.name,
                row=constraint.name,
                value=float(value),
                lower=lower_val if np.isfinite(lower_val) else None,
                upper=upper_val if np.isfinite(upper_val) else None,
                slack=float(slack) if np.isfinite(slack) else float("inf"),
                binding=binding,
                violated=violated,
                dual=None,
                mode=mode,
                violation=violation,
                penalty=penalty_val,
                priority=constraint.priority,
            ))
        elif ctype == "group_cardinality":
            constraint = cast(GroupCardinality, constraint)
            for label, cb in constraint.bounds.items():
                group_indices = [
                    i for i, asset in enumerate(problem.universe.assets)
                    if asset.attributes.get(constraint.attribute) == label
                ]
                value = sum(1 for i in group_indices if abs(weights_vec[i]) > PATTERN_TOL)
                lower_val = -np.inf if cb.lower is None else float(cb.lower)
                upper_val = np.inf if cb.upper is None else float(cb.upper)
                sides = []
                if np.isfinite(lower_val):
                    sides.append((value - lower_val, lower_val))
                if np.isfinite(upper_val):
                    sides.append((upper_val - value, upper_val))
                if not sides:
                    continue
                slack, bound = min(sides, key=lambda s: s[0])
                tolerance = settings.binding_tol * max(1.0, abs(bound))
                binding = abs(slack) <= tolerance
                violated = slack < -tolerance
                mode = "soft" if constraint.soft is not None else ("priority" if constraint.priority is not None else "hard")
                violation = max(0.0, -float(slack))
                penalty_val = 0.0 if constraint.soft is None else penalty_value(constraint.soft, violation)
                reports.append(ConstraintRowReport(
                    constraint=constraint.name,
                    row=f"{constraint.name}[{label}]",
                    value=float(value),
                    lower=lower_val if np.isfinite(lower_val) else None,
                    upper=upper_val if np.isfinite(upper_val) else None,
                    slack=float(slack) if np.isfinite(slack) else float("inf"),
                    binding=binding,
                    violated=violated,
                    dual=None,
                    mode=mode,
                    violation=violation,
                    penalty=penalty_val,
                    priority=constraint.priority,
                ))
    return reports


def _build_polish_bounds(problem: Problem, weights_vec: np.ndarray) -> dict:
    """Build per-asset polish bounds from held and traded patterns.

    Intersects held/unheld pins with traded/untraded pins and lot pins.
    """
    ids = problem.universe.ids()
    w0 = np.fromiter(
        (problem.initial_holdings.get(asset_id, 0.0) for asset_id in ids),
        dtype=float, count=len(ids),
    )
    min_holdings = _minimum_holdings(problem)
    min_trades = _minimum_trades(problem)
    lot_sizes = _lot_sizes(problem)
    per_asset = {}
    for i, asset_id in enumerate(ids):
        w_i = float(weights_vec[i])
        w0_i = float(w0[i])
        is_held = abs(w_i) > PATTERN_TOL
        is_traded = abs(w_i - w0_i) > PATTERN_TOL
        lo_v = -np.inf
        hi_v = np.inf
        # Held/unheld pins
        if is_held:
            m_i = min_holdings.get(asset_id, 0.0) if min_holdings else 0.0
            if w_i > 0:
                lo_v = max(lo_v, m_i)
            else:
                hi_v = min(hi_v, -m_i)
        else:
            lo_v = 0.0
            hi_v = 0.0
        # Traded/untraded pins
        if is_traded:
            s_i = min_trades.get(asset_id, 0.0) if min_trades else 0.0
            t_i = w_i - w0_i
            if t_i > 0:  # bought
                lo_v = max(lo_v, w0_i + s_i)
            else:  # sold
                hi_v = min(hi_v, w0_i - s_i)
        else:
            # Untraded: pin to w0. When the asset is also not-held with
            # 0 < |w0| <= PATTERN_TOL, the held pin sets (lo, hi) = (0, 0)
            # but the untraded pin sets lo = w0, hi = w0, producing lo > hi.
            # The untraded pin wins: the asset stays at w0 exactly.
            lo_v = w0_i
            hi_v = w0_i
        # Lot pin: a traded lotted asset is pinned at its MIP weight.
        # An untraded lotted asset is already pinned to w0 by the untraded
        # pin above; applying the lot pin on top would force w = w_i (the
        # MIP weight, which may differ from w0 by < PATTERN_TOL) and raise
        # a spurious _PolishConflict when |w_i - w0_i| is tiny.
        if is_traded and lot_sizes and asset_id in lot_sizes:
            lo_v = max(lo_v, w_i)
            hi_v = min(hi_v, w_i)
        if lo_v > hi_v:
            raise _PolishConflict(asset_id)
        per_asset[asset_id] = Bounds(
            lower=float(lo_v) if np.isfinite(lo_v) else None,
            upper=float(hi_v) if np.isfinite(hi_v) else None,
        )
    return per_asset


def _check_heuristic_capability(problem: Problem) -> None:
    """Refuse constraints the heuristic cannot handle (§3.8)."""
    for c in problem.constraints:
        if not getattr(c, "requires_integer", False):
            continue
        ctype = getattr(c, "type", None)
        cardinality = cast(Cardinality, c)
        group_cardinality = cast(GroupCardinality, c)
        # Lower name counts
        if ctype == "cardinality" and cardinality.lower is not None and cardinality.lower > 0:
            raise SolverCapabilityError(
                f"the heuristic method cannot handle constraint '{c.name}' "
                f"(a lower name count); use method='exact'"
            )
        if ctype == "group_cardinality":
            for cb in group_cardinality.bounds.values():
                if cb.lower is not None and cb.lower > 0:
                    raise SolverCapabilityError(
                        f"the heuristic method cannot handle constraint '{c.name}' "
                        f"(a lower name count); use method='exact'"
                    )
        # Round lots
        if ctype == "round_lots":
            raise SolverCapabilityError(
                f"the heuristic method cannot handle constraint '{c.name}' "
                f"(round lots); use method='exact'"
            )
        # Soft or prioritised count constraints
        if (ctype in ("cardinality", "group_cardinality", "trade_count")
                and (c.soft is not None or c.priority is not None)):
            raise SolverCapabilityError(
                f"the heuristic method cannot handle constraint '{c.name}' "
                f"(a soft or prioritised count); use method='exact'"
            )


def _heuristic(problem: Problem) -> Result:
    """Relax-and-fix heuristic: no MIP solver needed (§4.8)."""
    from .optimize import solve as _solve_continuous

    _check_heuristic_capability(problem)

    settings = problem.settings
    mip = settings.mip if settings.mip is not None else MipSettings()
    ids = problem.universe.ids()
    n = len(ids)
    w0 = np.fromiter(
        (problem.initial_holdings.get(aid, 0.0) for aid in ids),
        dtype=float, count=n,
    )
    min_holdings = _minimum_holdings(problem)
    min_trades = _minimum_trades(problem)

    # Collect upper counts per constraint
    # (name, upper, kind, extra) where kind is "card", "group", or "trade".
    # For "card", extra is the exclude set (frozenset); for "group", a string
    # "attribute:label"; for "trade", None.
    upper_counts: list[tuple[str, int, str, frozenset[str] | str | None]] = []
    for c in problem.constraints:
        if not getattr(c, "requires_integer", False):
            continue
        ctype = getattr(c, "type", None)
        cardinality = cast(Cardinality, c)
        group_cardinality = cast(GroupCardinality, c)
        trade_count = cast(TradeCount, c)
        if ctype == "cardinality" and cardinality.upper is not None:
            upper_counts.append((c.name, cardinality.upper, "card", frozenset(cardinality.exclude)))
        elif ctype == "group_cardinality":
            for label, cb in group_cardinality.bounds.items():
                if cb.upper is not None:
                    upper_counts.append((c.name, cb.upper, "group", f"{group_cardinality.attribute}:{label}"))
        elif ctype == "trade_count":
            upper_counts.append((c.name, trade_count.upper, "trade", None))

    # Pass 0: solve without discrete constraints
    kept = [c for c in problem.constraints if not getattr(c, "requires_integer", False)]
    relaxed_problem = problem.model_copy(update={"constraints": kept})
    t0 = time.perf_counter()
    pass0_result = _solve_continuous(relaxed_problem)
    continuous_seconds = time.perf_counter() - t0

    if pass0_result.status not in ("optimal", "optimal_inaccurate") or not pass0_result.weights:
        return Result(
            status="error",
            solver=settings.solver,
            solve_seconds=continuous_seconds,
            message=f"relaxation returned status {pass0_result.status}",
        )

    best_bound = pass0_result.objective_value
    w_current = np.array([pass0_result.weights[i] for i in ids])

    # Fixed set: asset_id -> weight to pin
    fixed: dict[str, float] = {}
    iterations = 0
    pass_result = pass0_result  # fallback when no fix pass runs

    def _infeasible_msg(k: int) -> str:
        return (
            f"relax-and-fix reached an infeasible pattern after pass {k}; "
            f"use method='exact'"
        )

    def _check_cap_infeasible(k: int) -> str | None:
        """Return an error message if fixed assets alone exceed a cap."""
        for _name, upper, kind, extra in upper_counts:
            if kind == "card":
                exclude = extra if isinstance(extra, frozenset) else frozenset()
                n_fixed_held = sum(
                    1 for aid, val in fixed.items()
                    if abs(val) > PATTERN_TOL and aid not in exclude
                )
                if n_fixed_held > upper:
                    return _infeasible_msg(k)
            elif kind == "trade":
                n_fixed_traded = sum(
                    1 for aid, val in fixed.items()
                    if abs(val - w0[ids.index(aid)]) > PATTERN_TOL
                )
                if n_fixed_traded > upper:
                    return _infeasible_msg(k)
        return None

    for pass_num in range(1, mip.max_iter + 1):
        new_fixes: dict[str, float] = {}

        # Derive fixes from current weights
        held_indices = [i for i in range(n) if abs(w_current[i]) > PATTERN_TOL]
        traded_indices = [i for i in range(n) if abs(w_current[i] - w0[i]) > PATTERN_TOL]

        # Held weight below minimum -> fix at 0
        if min_holdings:
            for i in held_indices:
                aid = ids[i]
                if aid in fixed:
                    continue
                m_i = min_holdings.get(aid, 0.0)
                if m_i > 0 and abs(w_current[i]) < m_i - PATTERN_TOL:
                    new_fixes[aid] = 0.0

        # Group cardinality fixes FIRST (per §4.8: per group first, then overall)
        group_fixed_this_pass: set[str] = set()
        for _name, upper, kind, extra in upper_counts:
            if kind == "group":
                # Group cardinality: extra is "attribute:label"
                attr_name, label = cast(str, extra).split(":", 1)
                group_indices = [
                    i for i, asset in enumerate(problem.universe.assets)
                    if asset.attributes.get(attr_name) == label
                ]
                group_set = set(group_indices)
                # Fixed assets with nonzero pin take slots first
                n_fixed_group_held = sum(
                    1 for aid, val in fixed.items()
                    if abs(val) > PATTERN_TOL and ids.index(aid) in group_set
                )
                if n_fixed_group_held > upper:
                    return Result(
                        status="error", solver=settings.solver,
                        solve_seconds=continuous_seconds,
                        message=_infeasible_msg(pass_num),
                    )
                remaining = upper - n_fixed_group_held
                # Unfixed held names in group
                group_held = [
                    (i, abs(w_current[i])) for i in group_indices
                    if abs(w_current[i]) > PATTERN_TOL
                    and ids[i] not in fixed
                    and ids[i] not in new_fixes
                ]
                group_held.sort(key=lambda x: x[1], reverse=True)
                for i, _ in group_held[remaining:]:
                    aid = ids[i]
                    new_fixes[aid] = 0.0
                    group_fixed_this_pass.add(aid)

        # Overall cardinality fixes (after group; per §4.8)
        for _name, upper, kind, extra in upper_counts:
            if kind == "card":
                exclude = extra if isinstance(extra, frozenset) else frozenset()
                # Fixed assets with nonzero pin (that the cap counts) take slots first
                n_fixed_held = sum(
                    1 for aid, val in fixed.items()
                    if abs(val) > PATTERN_TOL and aid not in exclude
                )
                if n_fixed_held > upper:
                    return Result(
                        status="error", solver=settings.solver,
                        solve_seconds=continuous_seconds,
                        message=_infeasible_msg(pass_num),
                    )
                remaining = upper - n_fixed_held
                # Unfixed held names, excluding: already-fixed, already-in-new_fixes,
                # excluded, and assets just fixed to 0 by group caps this pass
                counted_held = [
                    (i, abs(w_current[i])) for i in range(n)
                    if abs(w_current[i]) > PATTERN_TOL
                    and ids[i] not in fixed
                    and ids[i] not in new_fixes
                    and ids[i] not in exclude
                    and ids[i] not in group_fixed_this_pass
                ]
                counted_held.sort(key=lambda x: x[1], reverse=True)
                for i, _ in counted_held[remaining:]:
                    aid = ids[i]
                    new_fixes[aid] = 0.0

        # Trade count fixes
        for _name, upper, kind, extra in upper_counts:
            if kind == "trade":
                # Fixed assets whose pin differs from w0 (forced trades) take slots first
                n_fixed_traded = sum(
                    1 for aid, val in fixed.items()
                    if abs(val - w0[ids.index(aid)]) > PATTERN_TOL
                )
                # Also count forced trades pinned this pass (assets in new_fixes pinned to 0 with |w0| > PATTERN_TOL)
                n_new_forced_trades = sum(
                    1 for aid, val in new_fixes.items()
                    if abs(val) <= PATTERN_TOL and abs(w0[ids.index(aid)]) > PATTERN_TOL
                )
                total_traded = n_fixed_traded + n_new_forced_trades
                if total_traded > upper:
                    return Result(
                        status="error", solver=settings.solver,
                        solve_seconds=continuous_seconds,
                        message=_infeasible_msg(pass_num),
                    )
                remaining = upper - total_traded
                # Unfixed traded names
                traded_with_size = [
                    (i, abs(w_current[i] - w0[i])) for i in traded_indices
                    if ids[i] not in fixed and ids[i] not in new_fixes
                ]
                traded_with_size.sort(key=lambda x: x[1], reverse=True)
                for i, _ in traded_with_size[remaining:]:
                    aid = ids[i]
                    new_fixes[aid] = float(w0[i])

        # Trade below minimum -> fix at w0
        if min_trades:
            for i in traded_indices:
                aid = ids[i]
                if aid in fixed or aid in new_fixes:
                    continue
                s_i = min_trades.get(aid, 0.0)
                if s_i > 0 and abs(w_current[i] - w0[i]) < s_i - PATTERN_TOL:
                    new_fixes[aid] = float(w0[i])

        # No new fixes -> check for violated hard discrete rows
        if not new_fixes:
            discrete_reps = _discrete_reports(problem, ids, w_current, settings)
            violated_hard = [r for r in discrete_reps if r.violated and r.mode == "hard"]
            if violated_hard:
                return Result(
                    status="error", solver=settings.solver,
                    solve_seconds=continuous_seconds,
                    message=_infeasible_msg(pass_num),
                )
            break

        # Add new fixes to the fixed set (first pin wins; never overwrite)
        for aid, val in new_fixes.items():
            if aid not in fixed:
                fixed[aid] = val
        iterations += 1

        # Check if fixed assets alone exceed a cap
        cap_err = _check_cap_infeasible(pass_num)
        if cap_err is not None:
            return Result(
                status="error", solver=settings.solver,
                solve_seconds=continuous_seconds,
                message=cap_err,
            )

        # Build problem with fixed assets pinned
        per_asset = {}
        for aid in ids:
            if aid in fixed:
                per_asset[aid] = Bounds(lower=fixed[aid], upper=fixed[aid])
        fixed_bounds = AssetBounds(name="mip_fixed", per_asset=per_asset)
        # shortcut: model_copy skips re-validation; only constraints changed
        fixed_problem = problem.model_copy(update={
            "constraints": kept + [fixed_bounds]
        })

        # Re-solve
        t_pass = time.perf_counter()
        pass_result = _solve_continuous(fixed_problem)
        continuous_seconds += time.perf_counter() - t_pass

        if pass_result.status not in ("optimal", "optimal_inaccurate") or not pass_result.weights:
            if pass_result.status == "infeasible":
                return Result(
                    status="error",
                    solver=settings.solver,
                    solve_seconds=continuous_seconds,
                    message=_infeasible_msg(pass_num),
                )
            return Result(
                status="error",
                solver=settings.solver,
                solve_seconds=continuous_seconds,
                message=f"pass {pass_num} returned status {pass_result.status}",
            )

        w_current = np.array([pass_result.weights[i] for i in ids])
    else:
        # Reached max_iter without converging
        # Build violated-label list: discrete reports + local min-trade scan
        discrete_reps = _discrete_reports(problem, ids, w_current, settings)
        violated_labels = [r.row for r in discrete_reps if r.violated and r.mode == "hard"]
        # Local min-trade scan (MinTradeSize produces no report rows)
        for c in problem.constraints:
            if not getattr(c, "requires_integer", False):
                continue
            if getattr(c, "type", None) == "min_trade_size":
                c = cast(MinTradeSize, c)
                for i in range(n):
                    aid = ids[i]
                    s_i = c.per_asset.get(aid, c.size)
                    if s_i > 0:
                        t_i = abs(w_current[i] - w0[i])
                        if PATTERN_TOL < t_i < s_i - PATTERN_TOL:
                            violated_labels.append(f"{c.name}[{aid}]")

        msg = f"heuristic reached max_iter ({mip.max_iter})"
        if violated_labels:
            msg += f"; violated: {', '.join(violated_labels[:5])}"
            if len(violated_labels) > 5:
                msg += f" (+{len(violated_labels) - 5} more)"

        return _assemble_heuristic_result(
            problem, ids, w_current, pass_result, best_bound,
            continuous_seconds, iterations, "max_iter", "optimal_inaccurate", msg,
            discrete_reps,
        )

    # Converged: all discrete constraints satisfied (hard rows checked above)
    # A converged pattern is reported as optimal unless the last continuous solve itself was inaccurate
    converged_status = "optimal" if pass_result.status == "optimal" else "optimal_inaccurate"
    converged_discrete_reps = _discrete_reports(problem, ids, w_current, settings)
    return _assemble_heuristic_result(
        problem, ids, w_current, pass_result, best_bound,
        continuous_seconds, iterations, "converged", converged_status, None,
        converged_discrete_reps,
    )


def _assemble_heuristic_result(
    problem: Problem,
    ids: list[str],
    w_current: np.ndarray,
    pass_result: Result,
    best_bound: float | None,
    continuous_seconds: float,
    iterations: int,
    stop: Literal["converged", "max_iter"],
    status: str,
    message: str | None,
    discrete_reports: list[ConstraintRowReport],
) -> Result:
    """Build the final Result for the heuristic (shared by converged/max_iter)."""
    settings = problem.settings
    held, traded = _pattern(problem, w_current)
    all_reports = list(cast(Diagnostics, pass_result.diagnostics).constraints) + discrete_reports
    binding_list = [r.row for r in all_reports if r.binding]
    relaxed_list = [r.row for r in all_reports if r.mode != "hard" and r.violated]
    total_penalty = sum(r.penalty for r in all_reports)
    new_diag = cast(Diagnostics, pass_result.diagnostics).model_copy(update={
        "constraints": all_reports, "binding": binding_list,
        "relaxed": relaxed_list, "penalty": total_penalty,
    })
    discrete_penalty = sum(r.penalty for r in discrete_reports)
    obj_with_penalty = (pass_result.objective_value or 0.0) + discrete_penalty
    gap = (
        (obj_with_penalty - best_bound) / max(abs(obj_with_penalty), 1e-12)
        if best_bound is not None else None
    )
    mip_report = MipReport(
        method="heuristic", solver=settings.solver, stop=stop,
        gap=gap, solver_gap=None, best_bound=best_bound, solver_objective=None,
        polished=True, held=held, traded=traded,
        seconds=continuous_seconds, nodes=None, iterations=iterations,
    )
    update: dict = {
        "mip": mip_report, "solver": settings.solver,
        "solve_seconds": continuous_seconds, "diagnostics": new_diag,
        "objective_value": obj_with_penalty,
        "status": status, "message": message,
    }
    return pass_result.model_copy(update=update)



def solve_mip(problem: Problem) -> Result:
    """Solve a mixed-integer problem: MIP stage, optional polish, assembly."""
    from .optimize import _optimal_result, map_status
    from .optimize import solve as _solve_continuous

    settings = problem.settings
    mip = settings.mip if settings.mip is not None else MipSettings()

    # Dispatch to heuristic
    if mip.method == "heuristic":
        return _heuristic(problem)

    # Check solver availability (exact method only)
    if mip.solver not in cp.installed_solvers():
        installed = sorted(cp.installed_solvers())
        discrete_names = [c.name for c in problem.constraints if getattr(c, "requires_integer", False)]
        raise SolverNotAvailableError(
            f"mixed-integer solver {mip.solver} is not installed "
            f"(installed: {installed}); constraints {discrete_names} need it: "
            f"install the extra with pip install 'opoise[mip]', "
            f"or set settings.mip.method='heuristic'"
        )

    polish_conflict_asset = None  # Set when _build_polish_bounds raises _PolishConflict

    # MIP stage
    compiled = compile_problem(problem)
    mip_started = time.perf_counter()
    raw, _seconds, error = run(compiled.cvx, settings)
    mip_seconds = time.perf_counter() - mip_started

    # Read outcome
    outcome = _outcome(compiled.cvx)
    stop = outcome["stop"]
    solver_gap = outcome["solver_gap"]
    best_bound = outcome["best_bound"]
    solver_objective = outcome["solver_objective"]
    nodes = outcome["nodes"]

    # Handle solver error
    if raw == "solver_error":
        if "time" in error.lower() and mip.time_limit is not None and mip_seconds >= 0.99 * mip.time_limit:
            return Result(
                status="error",
                solver=mip.solver,
                solve_seconds=mip_seconds,
                message=f"no feasible point within the time limit of {int(mip.time_limit)} s",
            )
        return Result(
            status="error",
            solver=mip.solver,
            solve_seconds=mip_seconds,
            message=error,
        )

    status = map_status(raw)

    # Handle infeasible
    if status == "infeasible":
        prioritised = any(c.priority is not None for c in problem.constraints)
        if prioritised:
            from .hierarchy import solve_hierarchy
            hier_result = solve_hierarchy(problem, mip_seconds)
            # Polish the hierarchy result if it has weights and mip.polish is True
            if mip.polish and hier_result.status in ("optimal", "optimal_inaccurate") and hier_result.weights:
                ids = problem.universe.ids()
                weights_vec = np.array([hier_result.weights[i] for i in ids])
                # Build polished problem: remove discrete constraints, pin pattern
                try:
                    per_asset = _build_polish_bounds(problem, weights_vec)
                except _PolishConflict as exc:
                    per_asset = None
                    polish_conflict_asset = exc.asset_id
                else:
                    polish_conflict_asset = None
                if per_asset is not None:
                    kept = [c for c in problem.constraints if not getattr(c, "requires_integer", False)]
                    fixed_bounds = AssetBounds(name="mip_fixed", per_asset=per_asset)
                    polished_problem = problem.model_copy(update={"constraints": kept + [fixed_bounds]})
                    from .optimize import solve as _solve_continuous
                    polish_started = time.perf_counter()
                    polished_result = _solve_continuous(polished_problem)
                    polish_seconds = time.perf_counter() - polish_started
                    if polished_result.status in ("optimal", "optimal_inaccurate"):
                        # Merge hierarchy report into polished result
                        final_ids = problem.universe.ids()
                        final_weights_vec = np.array([cast(dict[str, float], polished_result.weights)[i] for i in final_ids])
                        held_final, traded_final = _pattern(problem, final_weights_vec)
                        mip_report = MipReport(
                            method="exact", solver=mip.solver, stop=stop if stop != "other" else "optimal",
                            gap=None, solver_gap=None, best_bound=None, solver_objective=None,
                            polished=True, held=held_final, traded=traded_final,
                            seconds=mip_seconds, nodes=None,
                        )
                        # Build discrete constraint reports and append to diagnostics
                        discrete_reports = _discrete_reports(problem, final_ids, final_weights_vec, settings)
                        all_reports = list(cast(Diagnostics, polished_result.diagnostics).constraints) + discrete_reports
                        binding_list = [r.row for r in all_reports if r.binding]
                        relaxed_list = [r.row for r in all_reports if r.mode != "hard" and r.violated]
                        total_penalty = sum(r.penalty for r in all_reports)
                        new_diag = cast(Diagnostics, polished_result.diagnostics).model_copy(update={
                            "constraints": all_reports, "binding": binding_list,
                            "relaxed": relaxed_list, "penalty": total_penalty,
                        })
                        # The polish objective already contains continuous soft penalties;
                        # only add discrete penalties to avoid double-counting.
                        discrete_penalty = sum(r.penalty for r in discrete_reports)
                        obj_with_penalty = (polished_result.objective_value or 0.0) + discrete_penalty
                        return polished_result.model_copy(update={
                            "mip": mip_report, "solver": mip.solver,
                            "solve_seconds": mip_seconds + polish_seconds,
                            "hierarchy": hier_result.hierarchy,
                            "diagnostics": new_diag,
                            "objective_value": obj_with_penalty,
                        })
            # Build MipReport for the hierarchy result (spec §3.6 step 7, §3.7)
            if hier_result.weights:
                hier_ids = problem.universe.ids()
                hier_weights_vec = np.array([hier_result.weights[i] for i in hier_ids])
                held_hier, traded_hier = _pattern(problem, hier_weights_vec)
            else:
                held_hier, traded_hier = [], []
            hier_mip_report = MipReport(
                method="exact", solver=mip.solver,
                stop=stop if stop != "other" else "optimal",
                gap=None, solver_gap=None, best_bound=None, solver_objective=None,
                polished=False, held=held_hier, traded=traded_hier,
                seconds=mip_seconds, nodes=None,
            )
            hier_msg = hier_result.message or ""
            if polish_conflict_asset is not None:
                conflict_note = f"polish skipped: pattern for '{polish_conflict_asset}' conflicts with its bounds"
                hier_msg = f"{hier_msg}; {conflict_note}" if hier_msg else conflict_note
            return hier_result.model_copy(update={
                "mip": hier_mip_report,
                "solver": mip.solver,
                "message": hier_msg,
            })
        if settings.diagnose_infeasibility:
            from .infeasibility import find_conflict
            report = find_conflict(problem)
            return Result(
                status="infeasible",
                solver=mip.solver,
                solve_seconds=mip_seconds,
                infeasibility=report,
                message=report.message,
            )
        return Result(
            status="infeasible",
            solver=mip.solver,
            solve_seconds=mip_seconds,
            message="infeasible (diagnosis disabled)",
        )

    if status == "unbounded":
        return Result(
            status="unbounded",
            solver=mip.solver,
            solve_seconds=mip_seconds,
            message=f"solver status {raw}",
        )

    # Check for no feasible point in SCIP's view (spec §3.6 step 4)
    no_feasible_point = (
        solver_objective is not None
        and np.isfinite(solver_objective)
        and solver_objective >= 1e19
    )
    if no_feasible_point:
        stop = "other"
        if not mip.polish:
            return Result(
                status="error",
                solver=mip.solver,
                solve_seconds=mip_seconds,
                message="the mixed-integer solver returned no feasible point",
            )

    # Extract pattern from weights
    w_value = compiled.context.w.value
    if w_value is None:
        return Result(
            status="error",
            solver=mip.solver,
            solve_seconds=mip_seconds,
            message="the mixed-integer solver returned no solution",
        )
    weights_vec = np.asarray(w_value, dtype=float).reshape(-1)
    held, traded = _pattern(problem, weights_vec)

    # Polish
    polished = False
    polish_seconds = 0.0
    final_result = None
    polish_conflict_asset = None

    if mip.polish and status in ("optimal", "optimal_inaccurate"):
        # Build per-asset bounds from pattern (held + traded pins)
        ids = problem.universe.ids()
        try:
            per_asset = _build_polish_bounds(problem, weights_vec)
        except _PolishConflict as exc:
            # Pin conflict: skip polish, fall back to unpolished result.
            per_asset = None
            polish_conflict_asset = exc.asset_id
        else:
            polish_conflict_asset = None
        if per_asset is not None:
            # Build polished problem: remove discrete constraints, add fixed bounds
            kept = [c for c in problem.constraints if not getattr(c, "requires_integer", False)]
            fixed_bounds = AssetBounds(name="mip_fixed", per_asset=per_asset)
            # shortcut: model_copy skips re-validation; only constraints changed
            # and the new AssetBounds is built valid
            polished_problem = problem.model_copy(
                update={"constraints": kept + [fixed_bounds]}
            )
            polish_started = time.perf_counter()
            polished_result = _solve_continuous(polished_problem)
            polish_seconds = time.perf_counter() - polish_started

            if polished_result.status in ("optimal", "optimal_inaccurate"):
                polished = True
                final_result = polished_result
                final_weights_vec = np.array([cast(dict[str, float], final_result.weights)[i] for i in ids])
                held, traded = _pattern(problem, final_weights_vec)

    if final_result is None:
        # Build unpolished result
        obj_val = float(cast(float, compiled.cvx.value)) if compiled.cvx.value is not None else 0.0
        final_result = _optimal_result(
            problem, compiled, status, mip_seconds, obj_val, "",
        )
        if not mip.polish:
            # No polish requested: every dual is None
            new_constraints = []
            for rr in cast(Diagnostics, final_result.diagnostics).constraints:
                new_constraints.append(rr.model_copy(update={"dual": None}))
            new_diag = cast(Diagnostics, final_result.diagnostics).model_copy(update={"constraints": new_constraints})
            # Row check: any hard row violated?
            violated_labels = [rr.row for rr in new_constraints
                               if rr.violated and rr.mode == "hard"]
            msg = ""
            new_status = status
            if violated_labels:
                new_status = "optimal_inaccurate"
                msg = f"the mixed-integer solver's point violates {', '.join(violated_labels)}"
            final_result = final_result.model_copy(update={
                "diagnostics": new_diag,
                "status": new_status,
                "message": msg,
            })

    # Compute gap from polished objective
    obj = final_result.objective_value if final_result.objective_value is not None else 0.0
    if best_bound is not None and np.isfinite(best_bound):
        gap = (obj - best_bound) / max(abs(obj), 1e-12)
    else:
        gap = None

    # Build MipReport
    mip_report = MipReport(
        method="exact",
        solver=mip.solver,
        stop=stop,
        gap=gap if gap is not None else (solver_gap if solver_gap is not None and np.isfinite(solver_gap) else None),
        solver_gap=solver_gap if solver_gap is not None and np.isfinite(solver_gap) else None,
        best_bound=best_bound if best_bound is not None and np.isfinite(best_bound) else None,
        solver_objective=solver_objective if solver_objective is not None and np.isfinite(solver_objective) else None,
        polished=polished,
        held=held,
        traded=traded,
        seconds=mip_seconds,
        nodes=nodes,
    )

    # Build message
    message = final_result.message
    result_status = final_result.status
    time_limit_val = mip.time_limit if mip.time_limit is not None else mip.options.get("limits/time")
    time_limit_int = int(time_limit_val) if time_limit_val is not None else 0
    if no_feasible_point and polished:
        # Spec §3.6 step 4: no feasible point but polish succeeded
        result_status = "optimal_inaccurate"
        message = "the mixed-integer solver returned no feasible point; weights are from the polish"
        gap = None
    elif stop == "time_limit" and polished:
        gap_str = f"{gap:.2e}" if gap is not None else "unknown"
        message = f"stopped at the time limit ({time_limit_int} s) with gap {gap_str}"
        result_status = "optimal_inaccurate"
    elif stop == "gap" and polished:
        # Spec §3.6 table: gaplimit → after polish → optimal
        result_status = "optimal"
        message = ""
    elif stop == "gap" and not polished:
        # Unpolished path: keep the row-check status/message from final_result
        pass
    elif stop == "time_limit" and not polished:
        result_status = "optimal_inaccurate"
        message = f"no feasible point within the time limit of {time_limit_int} s"

    # Append polish-conflict note if polish was skipped due to a pattern/bounds conflict
    if polish_conflict_asset is not None:
        conflict_note = f"polish skipped: pattern for '{polish_conflict_asset}' conflicts with its bounds"
        message = f"{message}; {conflict_note}" if message else conflict_note

    # Evaluate discrete constraint rows at final weights and append to diagnostics
    # Only append for polished path: unpolished path already has them from compiled.rows

    final_ids = problem.universe.ids()
    final_weights_vec = np.array([cast(dict[str, float], final_result.weights)[i] for i in final_ids])

    discrete_reports = []
    if not polished:
        # Unpolished path: discrete reports already in final_result.diagnostics.constraints
        # from _optimal_result(compiled.rows). Don't duplicate.
        all_reports = list(cast(Diagnostics, final_result.diagnostics).constraints)
        binding_list = [r.row for r in all_reports if r.binding]
        relaxed_list = [r.row for r in all_reports if r.mode != "hard" and r.violated]
        total_penalty = sum(r.penalty for r in all_reports)
        new_diag = cast(Diagnostics, final_result.diagnostics).model_copy(update={
            "constraints": all_reports,
            "binding": binding_list,
            "relaxed": relaxed_list,
            "penalty": total_penalty,
        })
        # Unpolished path: objective_value already includes penalties
        result_out = final_result.model_copy(update={
            "mip": mip_report,
            "solver": mip.solver,
            "solve_seconds": mip_seconds + polish_seconds,
            "status": result_status,
            "message": message,
            "diagnostics": new_diag,
        })
    else:
        # Polished path: build discrete reports and append
        discrete_reports = _discrete_reports(problem, final_ids, final_weights_vec, settings)

        # Append to diagnostics
        all_reports = list(cast(Diagnostics, final_result.diagnostics).constraints) + discrete_reports
        binding_list = [r.row for r in all_reports if r.binding]
        relaxed_list = [r.row for r in all_reports if r.mode != "hard" and r.violated]
        total_penalty = sum(r.penalty for r in all_reports)
        new_diag = cast(Diagnostics, final_result.diagnostics).model_copy(update={
            "constraints": all_reports,
            "binding": binding_list,
            "relaxed": relaxed_list,
            "penalty": total_penalty,
        })
        # The polish objective already contains continuous soft penalties;
        # only add discrete penalties to avoid double-counting.
        discrete_penalty = sum(r.penalty for r in discrete_reports)
        obj_with_penalty = (final_result.objective_value or 0.0) + discrete_penalty
        result_out = final_result.model_copy(update={
            "mip": mip_report,
            "solver": mip.solver,
            "solve_seconds": mip_seconds + polish_seconds,
            "status": result_status,
            "message": message,
            "diagnostics": new_diag,
            "objective_value": obj_with_penalty,
        })

    # Attach hierarchy report for prioritised problems (spec §3.6 step 7)
    prioritised = any(c.priority is not None for c in problem.constraints)
    if prioritised and result_out.hierarchy is None:
        from .hierarchy import _as_stated
        result_out = _as_stated(problem, result_out)

    return result_out
