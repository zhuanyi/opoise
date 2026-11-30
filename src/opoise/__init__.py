"""Opoise: convex portfolio construction engine on cvxpy.

The package exposes declarative problem models (universe, factor risk model,
objectives, constraints, solver settings), JSON/YAML workspace files with a
loader protocol, a risk model provider protocol and an alpha provider
protocol, a synthetic data generator, risk analytics and a solve entry point.
Importing the package does not import cvxpy: solve, compile_problem and
CompiledProblem are loaded on first use.
"""
from .alpha import AlphaSignal
from .constraints import (
    AssetBounds,
    BetaBounds,
    Bounds,
    Budget,
    Constraint,
    ConstraintBase,
    FactorExposureBounds,
    GroupBounds,
    GroupRiskCap,
    GroupRiskShareCap,
    LinearBounds,
    RiskCap,
    TradeBounds,
    TransactionCostCap,
    Turnover,
    constraint_types,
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
from .models import Asset, FactorRiskModel, PostTrade, Problem, SolverSettings, Universe
from .objectives import (
    AlphaTerm,
    AlphaUncertaintyTerm,
    EpoTerm,
    ObjectiveBase,
    ObjectiveTerm,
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
    PostTradeAsset,
    PostTradeReport,
    Result,
    RiskReport,
    ScaReport,
)
from .soft import SoftSpec
from .synthetic import SyntheticData, synthetic_data
from .workspace import (
    NativeWorkspaceLoader,
    WorkspaceLoader,
    load_workspace,
    save_workspace,
)

__version__ = "0.8.0"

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
    "Category",
    "CompiledProblem",
    "Constraint",
    "ConstraintBase",
    "ConstraintRowReport",
    "CostReport",
    "Diagnostics",
    "EpoTerm",
    "FactorExposureBounds",
    "FactorRiskModel",
    "GroupBounds",
    "GroupRiskCap",
    "GroupRiskShareCap",
    "HierarchyReport",
    "InfeasibilityReport",
    "LevelReport",
    "LinearBounds",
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
    "RiskTerm",
    "ScaReport",
    "SoftSpec",
    "SolverCapabilityError",
    "SolverNotAvailableError",
    "SolverSettings",
    "SyntheticData",
    "TradeBounds",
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
    "categories",
    "compile_problem",
    "constraint_types",
    "cost_report",
    "curve_cost",
    "is_convex",
    "load_workspace",
    "lower_convex_envelope",
    "objective_types",
    "predicted_beta",
    "register_category",
    "register_constraint",
    "register_objective",
    "risk_report",
    "save_workspace",
    "solve",
    "spread_commission",
    "square_root_impact",
    "synthetic_data",
    "unregister_category",
    "unregister_constraint",
    "unregister_objective",
]
