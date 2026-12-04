# Changelog

All notable changes to this project are documented in this file. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-03

### Added

- `run_scenarios` solves many variants of one problem and returns one record per scenario with the status, the parameter values, the metrics of the result (objective, risk, active risk, expected return, active expected return, turnover, number of holdings, cost, beta, solve time) and the full result. Scenarios come as a dict of lists (every combination) or a list of dicts; a parameter is named by a path such as `constraints[turnover].limit` or `objective[risk].aversion`. Infeasible scenarios and errors are recorded and the sweep goes on; `n_jobs` solves scenarios in worker processes with identical results. `scenario_frontier` returns the non-dominated scenarios for two or more chosen metrics, and `apply_scenario` builds the problem of one scenario. No existing behaviour changes.

## [0.10.0] - 2026-12-03

### Added

- `RiskStdTerm` (type `risk_std`): an objective term on risk as a standard deviation, `aversion * sqrt(x' Σ x)`, with the `measure`, `active`, `factors` and `weights` fields and rules of `RiskCap`. It expresses objectives such as expected return minus a multiple of volatility or of tracking error, which a variance term matches only at an aversion that depends on the solution. It is a second-order cone term, so OSQP refuses problems that contain it. `RiskTerm`, `RiskCap` and existing problems, files and results are unchanged.
- `portfolio_risk` and `portfolio_risk_report` evaluate the risk of any portfolio from a risk model alone, without a problem or a solve, for example holdings that have not been rebalanced. `portfolio_risk` takes the `measure`, `factors` and `weights` of `RiskCap` and `RiskStdTerm` and a `benchmark` for active risk, and returns the number the optimizer computes for that configuration. The risk algebra now lives in one module, `opoise.risk` (`FactorRisk`), which the compiler, `risk_report` and the new functions share; compiled problems, results and reports are unchanged.

### Changed

- Type annotations in the package now pass pyright with no errors; CI checks
  this on every push. Nothing changes at run time.

## [0.9.1] - 2026-12-01

### Fixed

- A cardinality lower bound of zero (`Cardinality(lower=0)` or
  `CountBounds(lower=0)`) no longer requires a `MinHolding` constraint and
  is accepted by the heuristic method, matching the behaviour of an unset
  lower bound.
- The `register_constraint` and `register_objective` decorators now preserve
  the decorated class's type for type checkers.
- `ConstraintBase` and `ObjectiveBase` now declare the type tag for type
  checkers, so `.type` on a value typed as either base (for example an entry
  of `problem.constraints` or `problem.objective`) is a `str` instead of an
  unknown attribute. Type checkers also see both classes and their subclasses
  as frozen, which they already are at run time, so assigning to a field of a
  constraint or an objective term is reported as a type error. Nothing changes
  at run time and dumps are unchanged.
- `Row.expr` is annotated as `cvxpy.Expression`, `CompiledProblem.penalty` as
  `cvxpy.Expression | float`, and `opoise.registry.dispatch` takes and returns
  `object`; all three were `Any`. Code that uses the result of `dispatch` as a
  specific type must now narrow it first, for example with `isinstance`.

## [0.9.0] - 2026-12-01

### Added

- Mixed-integer plumbing and `Cardinality` constraint. Problems with
  discrete constraints (binary or integer variables) are solved by SCIP
  through the optional extra `opoise[mip]` (PySCIPOpt 6.3.0), then polished:
  the discrete pattern is fixed and the remaining convex problem is re-solved
  by the continuous solver, returning accurate weights and conditional duals.
  `MipSettings` on `SolverSettings.mip` controls the MIP solver (time limit,
  gap, polish). `Result.mip: MipReport` reports the stop reason, gap, held
  and traded names. `Cardinality` caps the number of held names.
  Big-M rows come from the problem's own hard weight bounds; validation
  refuses discrete constraints without finite bounds (V3). Share-of-risk caps
  cannot be combined with discrete constraints (V4). The 3/2-power market
  impact switches to a SOC tower in the MIP stage (SCIP refuses the power
  cone) and back to the power cone in the polish.
- `MinHolding` constraint: semicontinuous weights, every covered weight is
  zero or at least `size` in absolute value. `Cardinality` gains a `lower`
  field; a lower count requires a `MinHolding` covering every counted asset
  (V7). `GroupCardinality` constraint: count bounds per attribute group.
  `CountBounds` helper model for group count bounds.
- `MinTradeSize` constraint: every covered trade is zero or at least `size`
  in absolute value. `TradeCount` constraint: at most K assets traded;
  relaxable (soft/priority allowed). Trade indicators share one cached split
  of t = w − w0 with binaries built once. The polish pins traded/untraded
  assets the same way it pins held/unheld assets. `PostTrade` cannot be
  combined with `MinTradeSize` (V8): the constraint already enforces the
  minimum in the solve.
- `RoundLots` constraint: every lotted trade is a whole number of lots
  (t = lot × k, k integer). `lot_size(shares, price, portfolio_value)`
  converts adapter inputs to a NAV fraction. With `allow_close=True`
  (default) a position may be closed in full whatever its size (odd-lot
  liquidation). The polish pins lotted held assets at their MIP weight.
- Relax-and-fix heuristic (`MipSettings(method="heuristic")`): solver-free
  method for problems with discrete constraints. Pass 0 solves the
  relaxation; each pass fixes assets that violate the discrete rules and
  re-solves. Handles upper name counts, minimum holdings, minimum trades
  and trade counts; refuses lower name counts and round lots. `MipReport`
  gains `iterations` (fix passes) and `stop` gains `"converged"` and
  `"max_iter"`.
- Version 0.9.0: new public surface (discrete constraints, heuristic),
  every 0.8.0 problem and file unchanged.

### Fixed

- Polished mixed-integer objective no longer double-counts continuous soft
  penalties.  The polish solve's objective already contains continuous soft
  penalties; only discrete constraint penalties are now added.

## [0.8.1] - 2026-11-30

### Fixed

- Solver-reference assertions in the cost-curve and market-impact suites now
  use a `1e-6` tolerance instead of `1e-9`/`1e-8`, so the suite passes on
  x86-64 as well as aarch64. Tests only: no library behaviour change.

## [0.8.0] - 2026-11-30

### Added

- Transaction cost model: `AssetCost` (per-asset linear buy/sell costs),
  `TransactionCostModel` (default + per-asset overrides), `spread_commission`
  helper. `Problem.transaction_costs` carries the model; `TransactionCostTerm`
  charges `scale * cost(w - w0)` in the objective; `CostReport` on
  `result.diagnostics.costs` and the numpy function `cost_report` measure the
  cost of any portfolio. `TransactionCostProvider` protocol for data
  adapters. Linear costs produce the Grinold & Kahn (1999, ch. 14) no-trade
  band: an asset is traded only when its marginal value of trading exceeds its
  cost.
- `TransactionCostCap` constraint: caps the total transaction cost of the
  trades at a fraction of NAV. The dual of a binding cap is the sensitivity
  of the objective to the limit. With buy = sell = 1 the cap is equivalent to
  a `Turnover` constraint with the same limit.
- Market impact: `AssetCost.impact` coefficient $k$ in $k\,|t|^p$ with
  `TransactionCostModel.impact_power` ($1.5$ or $2.0$). `square_root_impact`
  computes $k$ from daily volatility, ADV and portfolio value (Grinold &
  Kahn 1999, Eq. 16.4). With $p = 3/2$ the problem is a cone program;
  with $p = 2$ it is a QP as a term but a cone row when capped.
- Piecewise-linear cost curves: `AssetCost.curve` as a list of (trade size,
  marginal cost) points. `curve_cost`, `is_convex` and `lower_convex_envelope`
  helpers. A non-convex curve is replaced by its lower convex envelope for
  the solve and flagged in `CostReport.convexified` with `envelope_gap`
  quantifying the distortion. Grinold & Kahn (1999, ch. 16) suggests
  approximating the square-root law by a piecewise-linear curve in the
  region of expected trade sizes, which keeps the problem a QP.

### Changed

- OSQP capability error message now names the new cone forms: transaction cost
  cap with market impact and transaction cost with impact_power 1.5.

## [0.7.0] - 2026-11-29

### Changed

- `AlphaUncertaintyTerm.omega` default changed from `"signal"` to `"diagonal"`
  (Pedersen-Babu-Levine's canonical $\Lambda \propto V$ choice), so
  `AlphaUncertaintyTerm(kappa=...)` works on an alpha without per-asset
  standard errors. The `omega="signal"` validation error now hints at the
  `"diagonal"` and `"risk"` alternatives. Pass `omega="signal"` to keep the
  previous behaviour.

### Fixed

- Formulation and user-guide docs: disambiguated EPO $\theta$ (PBL's $w$)
  from Ledoit-Wolf covariance shrinkage; noted that opoise implements
  fixed-aversion EPO (Eq. 18/20), not the endogenous-$\gamma$ variant
  (Eq. 21-22); replaced "worst-case alpha shortfall" with "worst-case alpha";
  added Goldfarb & Iyengar (2003) and Ceria & Stubbs (2006) citations for
  the robust term; added typical $\kappa$ guidance per `omega` value.

## [0.6.0] - 2026-11-29

### Added

- Expected returns: `AlphaSignal` on `Problem.alpha`, the `alpha` objective
  term, `Diagnostics.alpha` and `alpha_report`, and the `AlphaProvider`
  protocol.
- Enhanced portfolio optimisation: `EpoTerm` shrinks correlations toward zero
  by a factor theta and optionally pulls the portfolio toward an anchor
  (Pedersen, Babu & Levine 2021).
- Robust alpha: `AlphaUncertaintyTerm` adds a worst-case penalty for alpha
  uncertainty over an ellipsoidal set, with three uncertainty shapes
  (`omega="signal"`, `"diagonal"`, `"risk"`).

### Changed

- The OSQP capability message now mentions cone objective terms
  (`alpha_uncertainty`) in addition to cone rows.

## [0.5.0] - 2026-11-28

### Added

- Factor groups: `FactorRiskModel.factor_groups` names disjoint groups of
  factors. `RiskCap(factors=[...])` caps the risk of the selected groups or
  factors with their own covariance block; `RiskCap(weights={"factor": a,
  "specific": b})` caps `sqrt(a * factor variance + b * specific variance)`.
  Both are second-order cones and work with duals, soft constraints, priorities
  and the post-trade filter. The risk report adds each group's stand-alone
  risk (`factor_group_risk`) and Euler contribution (`by_factor_group`). Files
  and results that do not use these fields are unchanged.

## [0.4.0] - 2026-11-28

### Added

- Minimum trade size: the solver setting `post_trade` (`PostTrade(min_trade, mode, max_iter)`) removes trades smaller than `min_trade` after the solve. `drop` sets them to zero and reports any constraint breach and budget gap; `nearest` moves the remaining trades as little as possible (least squares) to satisfy the constraints again; `resolve` solves the problem again with the small trades held at zero. `Result.post_trade` (`PostTradeReport`, `PostTradeAsset`) reports the filtered portfolio next to the optimum, the dropped trades and their turnover, every constraint row, and the objective before and after; the optimum stays in the result's main fields.

## [0.3.0] - 2026-11-28

### Added

- Shadow prices: every constraint row reports `dual`, the sensitivity of the optimal objective to its binding bound.
- Soft constraints: any constraint except a share-of-risk cap takes a `soft` specification (`SoftSpec`: an L1 or L2 penalty with a scale) and may then be violated at a price; every row report carries `mode`, `violation` and `penalty`, and `Diagnostics` lists the `relaxed` rows and the total `penalty`.
- Priority levels: any constraint except a share-of-risk cap takes a `priority` (an integer, 1 the most important). A problem that is infeasible as stated is relaxed level by level by lexicographic goal programming, and `Result.hierarchy` (`HierarchyReport`, `LevelReport`) reports each level's minimum, cap and violation; the new solver setting `hierarchy_tol` sets the tolerance of the level caps.

### Changed

- Workspace files are written with schema_version 2; files with schema_version 1 still load.
- Opoise now requires pydantic 2.12 or later.
- Compiling a problem in which two rows share a label, or one row repeats a label, raises an error that names the constraints; before, the second row silently overwrote the first row's dual.
- CI: update actions/checkout to v7.0.1 and astral-sh/setup-uv to v10.4.0 (Node.js 24).

## [0.2.0] - 2026-11-27

### Added

- Declarative problem models: universe and assets with grouping attributes, a
  factor risk model (exposures, factor covariance, specific variance), solver
  settings and the problem container, all validated at construction.
- Constraint models: budget, asset bounds, turnover, group bounds, group
  stand-alone risk caps, beta bounds, risk caps, factor exposure bounds and
  generic linear bounds.
- Objective terms: weighted total, factor or specific variance, absolute or
  active.
- A deterministic synthetic data generator for examples and tests.
- Workspace files: `save_workspace` and `load_workspace` write and read a
  problem as a portable JSON or YAML document (format `opoise-workspace`,
  schema version 1), with a `WorkspaceLoader` protocol for formats of your
  own.
- A `RiskModelProvider` protocol for connecting a risk data source; the
  package still never fetches data.
- Result models: `Result` with its status, weights, trades, objective value,
  solve time and message, plus `Diagnostics`, `RiskReport`,
  `ConstraintRowReport` and `InfeasibilityReport`.
- Risk analytics in numpy: `risk_report` decomposes the total or active risk
  into Euler contributions by asset, by factor and by group (assets without the
  attribute under `UNASSIGNED`), and `predicted_beta` gives the beta of any
  weight vector against the benchmark, without a solver.
- Documentation: a `formulation` page with the notation, the factor form of
  the risk model and the derivation of the risk decomposition, and a
  "Reading a result" section in the user guide.
- Solving: `solve` compiles a problem, calls the chosen solver and returns a
  `Result` with the weights, the trades against the initial holdings, the
  objective value, the solve time, the risk decomposition and a constraint
  report with slack, binding and violated flags per row.
- The compiler: `CompileContext` slices the risk model to the universe and
  factorises the factor covariance so a variance is a squared norm;
  `compile_problem` builds a DCP cvxpy problem, exposing each logical
  constraint as a `Row` and turning its bounds into cvxpy constraints with
  `emit`; `run` is the single place a solver is called and reports a rejected
  solver option as an error status instead of an exception.
- Row builders for `Budget`, `AssetBounds` and `RiskCap`; the other constraint
  types compile in the next step.
- `solve`, `compile_problem` and `CompiledProblem` are lazy exports: importing
  `opoise` still does not import cvxpy.
- Documentation: the objective and the first three constraints on the
  formulation page, and a "Building and solving a problem" section in the user
  guide covering the solver choice, solver options and the statuses.
- Row builders for `Turnover`, `GroupBounds`, `GroupRiskCap`, `BetaBounds`,
  `FactorExposureBounds` and `LinearBounds`: every constraint type now
  compiles to a row and solves.
- Documentation: formulation entries for the six remaining constraints, with
  their formula, convexity class and compilation, and a "Constraint cookbook"
  section in the user guide with one runnable example per constraint type.
- Infeasibility diagnosis: an infeasible solve now runs a deletion filter over
  the constraint names, minimising zero on each subset, and returns an
  `InfeasibilityReport` with the conflict set, the number of feasibility
  solves and a message that names the constraints and warns when a subset
  solve was inconclusive. `SolverSettings(diagnose_infeasibility=False)`
  skips the extra solves.
- Documentation: a formulation section and a user-guide section on
  infeasibility diagnosis, and a README with install, development setup and a
  runnable quickstart. The user guide's "Extending Opoise" section covers risk
  model providers, file loaders and solver options.
- Sector share-of-risk caps (variant B): `GroupRiskShareCap` bounds a group's
  Euler share of the total or active risk. The constraint is not convex, so it
  compiles to a tangent at a linearisation point and solves by sequential
  convex approximation (Lipp and Boyd 2016) in the new `opoise.sca` module: the
  result carries an `ScaReport` with the convergence flag, the iteration count,
  the last weight change and the true shares, and running out of
  `SolverSettings.sca_max_iterations` reports `optimal_inaccurate` with
  `converged=False` instead of a silent optimum. `SolverSettings` gains
  `sca_max_iterations` and `sca_tol`; OSQP is refused because the subproblems
  have convex quadratic constraints.
- Documentation: a formulation entry deriving the convex-concave step, the
  inner-approximation and convergence properties and the compiled row, and a
  "Sector share-of-risk caps" section in the user guide on variant A versus B,
  the two solver settings and how to read `result.sca`.
- Documentation: the final home page (what the engine is, install with uv, a
  quickstart and links to every guide page and the changelog), a "Documentation"
  section in the README, and a `test_docs.py` gate that checks the pages and the
  mkdocs nav, the module coverage of the API reference, a formula and a
  `Convexity:` note for every objective term and constraint, and the changelog
  format and its links. The strict site build runs clean.
- Documentation: `result.sca` is now documented as a `ScaReport` only when the
  sequential approximation ran to a result; the user guide and the `Result`
  docstring say it is `None` for a problem without a share cap and on the
  failure paths (the solve without the share caps is not optimal, so that
  result is returned with a `"without the share caps: "` prefix; a subproblem
  returns a solver error; an iteration subproblem is not optimal and the
  result has status `error`).
- Documentation: the math review corrections. The shares sum to 1 only when
  total risk is positive; every iterate satisfies the true caps within solver
  tolerance because `optimal_inaccurate` results are accepted; the
  fixed-point/KKT statement names its constraint qualification and the
  gradient that can vanish where a cap binds; the convergence test is a
  stopping rule, not a proof; risks add in quadrature, not linearly; and the
  first subproblem can be infeasible for a feasible problem.
- Documentation: the extension notes for risk models, file loaders and solver
  options now live in the user guide's "Extending Opoise" section.
- A constraint registry: every constraint type is registered under its `type`
  tag and a category. A project declares a `Category` with
  `register_category`, subclasses `ConstraintBase` with a `build` method and
  decorates the class with `@register_constraint`; the new type then works in a
  problem, a JSON document and a workspace file while it is registered.
- Constraint categories, one module per category under `opoise.constraints`:
  `BUDGET`, `HOLDING`, `TRADE`, `TURNOVER`, `RISK`, `EXPOSURE` and `LINEAR`.
  The package imports every module in sorted order, so a new built-in category
  is one file. `categories()` and `constraint_types()` list what is
  registered.
- `TradeBounds`: per-asset lower and upper bounds on the trade against the
  initial holdings, w - w0, with per-asset overrides, compiled as one affine
  vector row.
- An objective registry: every objective term is registered under its `type`
  tag and a category. A project declares a `Category` with
  `register_category`, subclasses `ObjectiveBase` with a `build` method and
  decorates the class with `@register_objective`; the term then works in a
  problem, a JSON document and a workspace file while it is registered.
- Objective categories, one module per category under `opoise.objectives`:
  `RISK`. The package imports every module in sorted order, so a new built-in
  category is one file. `categories("objective")` and `objective_types()` list
  what is registered.
- Objective-term validation: the compiler raises `OpoiseError` naming the term
  index and type when a term's `build()` does not return a scalar cvxpy
  expression, or returns a non-convex one.

### Changed

- Constraints live in one module per category instead of one module;
  `opoise.constraints`, `opoise.context.Row` and every existing import path
  keep working.
- The compiler asks each constraint for its row through `build(ctx)` instead of
  dispatching on a builder table, and reports a malformed or non-DCP row with
  the constraint name and its type.
- A constraint declares whether it needs a linearisation point with
  `requires_sca`, which selects the sequential approximation without comparing
  type tags.
- Problem dumps keep the type tag and every subclass field of a constraint; an
  unknown tag raises a validation error that lists the registered tags.
  `Problem.add_constraint` and `Problem.remove_constraint` return a new
  validated problem.
- Constraint lists reject a dict without a `type` tag and a bare
  `ConstraintBase`, and accept a tuple of entries as well as a list. A row
  that is not one-dimensional with one element per label, or a
  `requires_sca` type other than `GroupRiskShareCap`, now fails with a
  message that names the constraint instead of a later crash.
- Objective terms live in one module per category instead of one module;
  `opoise.objectives` and every existing import path keep working.
- The compiler minimises the sum of the objective terms through `build(ctx)`
  instead of summing one fixed formula. A term that builds a non-convex
  expression fails with a message that names its position and type.
- The objective list dispatches tagged dicts through the registry like the
  constraint list: an unknown tag, a dict without a tag and a bare
  `ObjectiveBase` are rejected at validation, and a dump keeps the tag and
  every subclass field of each term.

### Fixed

- `docs/changelog.md` is a copy of the root file instead of a symlink, so it
  renders on GitHub; a test keeps the two identical.
- Documentation describes only the current release; forward-looking references
  were removed.
