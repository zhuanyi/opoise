"""Opoise: convex portfolio construction engine on cvxpy.

The package exposes declarative problem models (universe, factor risk model,
objectives, constraints, solver settings), JSON/YAML workspace files with a
loader protocol, a risk model provider protocol and an alpha provider
protocol, a synthetic data generator, risk analytics for any portfolio, scenario sweeps over one problem and a solve entry point.
Importing the package does not import cvxpy: solve, compile_problem and
CompiledProblem are loaded on first use.
"""
from typing import TYPE_CHECKING

from .alpha import AlphaSignal
from .constraints import (
    AssetBounds,
    BetaBounds,
    Bounds,
    Budget,
    Cardinality,
    Constraint,
    ConstraintBase,
    CountBounds,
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
    TradeCount,
    TransactionCostCap,
    Turnover,
    constraint_types,
    lot_size,
    register_constraint,
    unregister_constraint,
)
from .costs import (
    AssetCost,
    TransactionCostModel,
    curve_cost,
    is_convex,
    lower_convex_envelope,
    spread_commission,
    square_root_impact,
)
from .diagnostics import alpha_report, cost_report, predicted_beta, risk_report
from .errors import (
    OpoiseError,
    SolverCapabilityError,
    SolverNotAvailableError,
    WorkspaceFormatError,
)
from .models import (
    Asset,
    FactorRiskModel,
    MipSettings,
    PostTrade,
    Problem,
    SolverSettings,
    Universe,
)
from .objectives import (
    AlphaTerm,
    AlphaUncertaintyTerm,
    EpoTerm,
    ObjectiveBase,
    ObjectiveTerm,
    RiskStdTerm,
    RiskTerm,
    TransactionCostTerm,
    objective_types,
    register_objective,
    unregister_objective,
)
from .providers import AlphaProvider, RiskModelProvider, TransactionCostProvider
from .registry import Category, categories, register_category, unregister_category
from .result import (
    AlphaReport,
    ConstraintRowReport,
    CostReport,
    Diagnostics,
    HierarchyReport,
    InfeasibilityReport,
    LevelReport,
    MipReport,
    PostTradeAsset,
    PostTradeReport,
    Result,
    RiskReport,
    ScaReport,
)
from .risk import portfolio_risk, portfolio_risk_report
from .scenarios import (
    ScenarioRecord,
    ScenarioResults,
    apply_scenario,
    run_scenarios,
    scenario_frontier,
)
from .soft import SoftSpec
from .synthetic import SyntheticData, synthetic_data
from .workspace import (
    NativeWorkspaceLoader,
    WorkspaceLoader,
    load_workspace,
    save_workspace,
)

if TYPE_CHECKING:
    from .compiler import CompiledProblem, compile_problem
    from .optimize import solve

__version__ = "0.11.0"

_LAZY = {"solve": "optimize", "compile_problem": "compiler", "CompiledProblem": "compiler"}
"""Public names that need cvxpy, and the module that defines them."""


def __getattr__(name: str):
    """Import a cvxpy-backed public name on first access and cache it.

    Parameters
    ----------
    name : str
        Attribute requested from the package.

    Returns
    -------
    object
        The named object, imported from its module and cached in the package
        globals, so a second access does not repeat the import.

    Raises
    ------
    AttributeError
        If the package has no such attribute ("module 'opoise' has no
        attribute '...'").
    """
    if name in _LAZY:
        import importlib

        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AlphaProvider",
    "AlphaReport",
    "AlphaSignal",
    "AlphaTerm",
    "AlphaUncertaintyTerm",
    "Asset",
    "AssetBounds",
    "AssetCost",
    "BetaBounds",
    "Bounds",
    "Budget",
    "Cardinality",
    "Category",
    "CompiledProblem",
    "Constraint",
    "ConstraintBase",
    "ConstraintRowReport",
    "CostReport",
    "CountBounds",
    "Diagnostics",
    "EpoTerm",
    "FactorExposureBounds",
    "FactorRiskModel",
    "GroupBounds",
    "GroupCardinality",
    "GroupRiskCap",
    "GroupRiskShareCap",
    "HierarchyReport",
    "InfeasibilityReport",
    "LevelReport",
    "LinearBounds",
    "MinHolding",
    "MinTradeSize",
    "MipReport",
    "MipSettings",
    "NativeWorkspaceLoader",
    "ObjectiveBase",
    "ObjectiveTerm",
    "OpoiseError",
    "PostTrade",
    "PostTradeAsset",
    "PostTradeReport",
    "Problem",
    "Result",
    "RiskCap",
    "RiskModelProvider",
    "RiskReport",
    "RiskStdTerm",
    "RiskTerm",
    "RoundLots",
    "ScaReport",
    "ScenarioRecord",
    "ScenarioResults",
    "SoftSpec",
    "SolverCapabilityError",
    "SolverNotAvailableError",
    "SolverSettings",
    "SyntheticData",
    "TradeBounds",
    "TradeCount",
    "TransactionCostCap",
    "TransactionCostModel",
    "TransactionCostProvider",
    "TransactionCostTerm",
    "Turnover",
    "Universe",
    "WorkspaceFormatError",
    "WorkspaceLoader",
    "__version__",
    "alpha_report",
    "apply_scenario",
    "categories",
    "compile_problem",
    "constraint_types",
    "cost_report",
    "curve_cost",
    "is_convex",
    "load_workspace",
    "lot_size",
    "lower_convex_envelope",
    "objective_types",
    "portfolio_risk",
    "portfolio_risk_report",
    "predicted_beta",
    "register_category",
    "register_constraint",
    "register_objective",
    "risk_report",
    "run_scenarios",
    "save_workspace",
    "scenario_frontier",
    "solve",
    "spread_commission",
    "square_root_impact",
    "synthetic_data",
    "unregister_category",
    "unregister_constraint",
    "unregister_objective",
]
