# User guide

## Workspace files

A problem is data: a universe, a factor risk model, objective terms, constraints
and solver settings. Opoise writes that data to a **workspace file** so a
booking, a review or a production run can share one validated definition instead
of a script. The native format comes in two spellings, JSON and YAML, chosen by
the file suffix (.json, .yaml or .yml, in any case):

```python
import tempfile
from pathlib import Path

from opoise import Budget, Problem, RiskTerm, load_workspace, save_workspace, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=2.0)], constraints=[Budget(name="budget")])
path = Path(tempfile.mkdtemp()) / "problem.json"
save_workspace(problem, path)
print(load_workspace(path) == problem)
```

A native document is a mapping with three keys, in this order: `format` (always
`opoise-workspace`), `schema_version` (currently 2; files with 1 still load) and `problem`, the problem
model dumped to JSON values. JSON is written with two-space indentation and a
trailing newline, YAML without sorting keys, so the file diffs cleanly in
version control. Loading validates the document and then the problem exactly as
if it had been constructed in Python: a typo, an unknown constraint type or a
missing benchmark fails at load time, not at solve time.

The loader rejects a file it cannot parse (`cannot parse` in the message) and a
file that is not a native document at a supported schema version (`expected
format` in the message); both raise `WorkspaceFormatError` from
`opoise`. A problem that fails validation raises `pydantic.ValidationError`
unchanged, so the error message names the offending field.

### Loading a format of your own

`load_workspace` accepts any list of loaders and uses the first one whose
`can_load` returns True, so a project can add its own format without touching
the package. A loader is anything with those two methods; `WorkspaceLoader` is
the protocol it is checked against:

```python
import tempfile
from pathlib import Path

from opoise import Problem, RiskTerm, WorkspaceLoader, load_workspace, synthetic_data


class MyFormatLoader:
    """Read a project-specific problem format."""

    def can_load(self, path: Path) -> bool:
        return path.suffix == ".mine"

    def load(self, path: Path) -> Problem:
        data = synthetic_data()
        return Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                       objective=[RiskTerm(aversion=1.0)])


loader = MyFormatLoader()
print(isinstance(loader, WorkspaceLoader))
path = Path(tempfile.mkdtemp()) / "problem.mine"
path.write_text("our own format")
print(load_workspace(path, loaders=[loader]).objective[0].aversion)
```

A loader for another file format maps every element of that format to an engine
model and raises one error that lists the elements it cannot map, rather than
dropping them, so every gap in the translation is visible.

## Reading a result

```python
import numpy as np

from opoise import Problem, RiskTerm, predicted_beta, risk_report, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)])
B, F, d = data.risk_model.arrays()
w = np.linalg.solve(B @ F @ B.T + np.diag(d), np.ones(len(data.universe.assets)))
w = w / w.sum()
weights = {asset.id: float(value) for asset, value in zip(data.universe.assets, w)}

report = risk_report(problem, weights)
print(round(report.total_risk, 6), round(report.factor_risk, 6), round(report.specific_risk, 6))
print(round(sum(report.by_asset.values()), 6) == round(report.total_risk, 6))
print(sorted(report.by_group)[0], round(sum(report.by_group["sector"].values()), 6))
print(round(predicted_beta(problem, weights), 6))
```

A solve returns a `Result`: the `status`, the `solver` and `solve_seconds`, and,
when the status is `optimal` or `optimal_inaccurate`, the `objective_value`,
the `weights`, the `trades` against the initial holdings and a `Diagnostics`
object. Any other status leaves those four fields `None` and explains itself in
`message`: infeasible, unbounded and solver failures are outcomes, not
exceptions.

`Diagnostics` carries the absolute risk report `portfolio`, the `active` risk
report against the benchmark (or `None` without one), the predicted `beta`, the
two-way `turnover` (the sum of absolute trades), and `constraints`: one
`ConstraintRowReport` per compiled row, with the row label, the value taken, the
bounds, the `slack` and the `binding` and `violated` flags. The `binding` list
repeats the labels of the binding rows, so a report can state at a glance which
limits shaped the portfolio.

Every row report also carries `dual`, the shadow price of its label: the rate of
change of the optimal objective when the bound that binds at the label moves up
by one unit. A binding lower bound has a non-negative dual, a binding upper
bound a non-positive one, and a row that is not binding has a dual of about
zero. The example below prints the dual of a tracking-error cap that binds.

```python
from opoise import Budget, Problem, RiskCap, RiskTerm, solve, synthetic_data

data = synthetic_data()
caps = [Budget(name="budget"), RiskCap(name="te", active=True, limit=0.03)]
result = solve(Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                       objective=[RiskTerm(aversion=1.0)], constraints=caps))
print([round(row.dual, 6) for row in result.diagnostics.constraints if row.row == "te"])
```

A `RiskReport` splits the risk three ways: by asset, by factor plus a specific
contribution, and by group for every grouping attribute of the universe (assets
without the attribute appear under `UNASSIGNED`). The contributions at each
level sum to `total_risk`, which is the standard deviation in the risk model's
units; for a portfolio with zero risk all contributions are zero. `factor_risk`
and `specific_risk` are standard deviations, so they add in quadrature, not
linearly: `total_risk**2 == factor_risk**2 + specific_risk**2`. `risk_report` takes a problem; to evaluate a portfolio from a risk model alone,
see [Evaluating risk without optimizing](#evaluating-risk-without-optimizing).
`predicted_beta` gives a portfolio's beta against the benchmark.

## Evaluating risk without optimizing

`portfolio_risk` and `portfolio_risk_report` evaluate any portfolio — for
example holdings that have drifted since the last rebalance — from a
`FactorRiskModel` alone: no `Problem`, no objective, no solve. They use the
code the optimizer uses, so a solved portfolio evaluates to the value the
solver saw for a `RiskCap` row or a `RiskStdTerm`, and a `RiskTerm` is
`aversion` times its square.

```python
from opoise import portfolio_risk, portfolio_risk_report, synthetic_data

data = synthetic_data()
model = data.risk_model
holdings = {"A000": 0.30, "A003": 0.25, "A007": 0.25, "A012": 0.20}

print(round(portfolio_risk(model, holdings), 6))
print(round(portfolio_risk(model, holdings, benchmark=data.benchmark), 6))
print(round(portfolio_risk(model, holdings, measure="specific"), 6))
print(round(portfolio_risk(model, holdings, weights={"factor": 1.0, "specific": 0.5}), 6))
report = portfolio_risk_report(model, holdings, benchmark=data.benchmark, universe=data.universe)
print(round(report.total_risk, 6), {k: round(v, 6) for k, v in report.by_group["sector"].items()})

growth = {"A000": 1.10, "A003": 0.95, "A007": 1.02, "A012": 0.90}
value = {i: w * growth[i] for i, w in holdings.items()}
drifted = {i: v / sum(value.values()) for i, v in value.items()}
print(round(portfolio_risk(model, drifted, benchmark=data.benchmark), 6))
```

The lines print the total risk, the tracking error, the specific risk, a
weighted risk, the active report's total with its sector contributions, and
the tracking error after one period of drift:

```
0.191829
0.135973
0.115588
0.173546
0.135973 {'S0': 0.051109, 'S1': 0.006362, 'S2': 0.030264, 'S3': 0.048238}
0.134708
```

- `measure`, `factors` and `weights` take the values and the rules of the
  `RiskCap` and `RiskStdTerm` fields of the same names, so the configuration
  you optimize with measures the same thing:
  `portfolio_risk(model, w, benchmark=b, **cap.model_dump(include={"measure", "factors", "weights"}))`
  for an `active` cap. A `benchmark` gives active risk, the role of
  `active=True`. `universe` sets the assets and order of a problem and
  supplies the grouping attributes; without it the assets are those named in
  the portfolio and the benchmark, in risk-model order, and `by_group` is
  empty. `risk_report(problem, weights, active)` returns exactly
  `portfolio_risk_report(problem.risk_model, weights, benchmark=problem.benchmark if active else None, universe=problem.universe)`.
  `report.total_risk` and `portfolio_risk` agree to rounding (below 1e-15
  relative): the report's Euler decomposition uses $y^{\top} F y$,
  `portfolio_risk` the norm of the risk parts. Bad arguments raise
  `ValueError` with a message naming the asset, the finiteness problem, the
  factor selection or the `RiskCap` rule that failed.
- Inside a custom term's `build`, `ctx.risk` is the problem's `FactorRisk`;
  `ctx.risk.parts(x, ...)` accepts a cvxpy expression or a numpy vector.

## Building and solving a problem

`solve` takes a validated `Problem` and returns a `Result`. Everything else is
derived: the compiler slices the risk model to the universe, builds the weight
variable, turns each constraint into a row and each objective term into a
squared norm or a norm, and the solver only sees a quadratic or second-order cone
problem.

```python
from opoise import AssetBounds, Budget, Problem, RiskCap, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(
    universe=data.universe,
    risk_model=data.risk_model,
    benchmark=data.benchmark,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[
        Budget(name="budget"),
        AssetBounds(name="long_only", lower=0.0),
        RiskCap(name="te", active=True, limit=0.03),
    ],
)
result = solve(problem)
print(result.status, result.solver, result.objective_value is not None)
print(round(result.diagnostics.portfolio.total_risk, 6), round(result.diagnostics.active.total_risk, 6))
print(result.diagnostics.binding)
```

`diagnostics.binding` lists the row labels that sit on a bound. The tracking-error
cap appears there when it shapes the portfolio and is absent when another
constraint is the binding one.

### Choosing a solver

The default is Clarabel, which solves every problem the package builds. `OSQP` is faster
on the QP subset (no `risk_cap`, `group_risk_cap` or `group_risk_share_cap`
row, no `AlphaUncertaintyTerm` and no `RiskStdTerm`) and `solve` raises `SolverCapabilityError` rather than letting it fail
obscurely on a cone problem. `SCS` handles the same classes with looser
accuracy, and `MOSEK` is optional and licensed by the user: install it with
`uv pip install 'opoise[mosek]'`. Asking for a solver that is not installed
raises `SolverNotAvailableError`.

```python
from opoise import Budget, Problem, RiskTerm, SolverSettings, solve, synthetic_data

data = synthetic_data()
settings = SolverSettings(
    solver="OSQP",
    solver_options={"eps_abs": 1e-9, "eps_rel": 1e-9, "max_iter": 200000},
)
problem = Problem(
    universe=data.universe,
    risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget")],
    settings=settings,
)
result = solve(problem)
print(result.status, result.solver, result.solve_seconds >= 0.0)
```

`solver_options` go to the solver unchanged. Clarabel rejects an unknown option
with a `TypeError`, OSQP with a `SolverError` or a `ValueError` depending on
whether the problem was already solved; `solve` turns all three into a
`Result` with status `error` and the solver's message, never an exception.

Clarabel's default tolerances (1e-8) can leave a binding row about 1e-6 away
from its bound. When that matters, pass tighter `tol_gap_abs`, `tol_gap_rel`
and `tol_feas` values (for example 1e-9) in `solver_options`.

### Reading the status

A solve ends in one of five statuses:

- `optimal` and `optimal_inaccurate`: a portfolio came back. Only the second
  one means the solver stopped short of its target accuracy; the message says
  so, and a row may then show as violated.
- `infeasible`: no weight vector meets every constraint; the result carries a
  conflict set naming the constraints responsible, unless diagnosis is turned
  off.
- `unbounded`: the objective can be made arbitrarily small, usually a missing
  budget or bounds.
- `error`: the solver failed or rejected an option; the message carries its
  own text.

Except for the two optimal statuses, `objective_value`, `weights`, `trades` and
`diagnostics` are `None`:

```python
from opoise import AssetBounds, Budget, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(
    universe=data.universe,
    risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget"), AssetBounds(name="floor", lower=0.9)],
)
result = solve(problem)
print(result.status, result.weights, result.message)
```

`solve_seconds` times the solver call alone, so compilation, measurement and
the infeasibility diagnosis are excluded from it.

## Constraint cookbook

Every constraint is a frozen model with a unique `name`, and that name becomes
the prefix of the row labels in the report. Each block below is complete: it
builds a problem on `synthetic_data()`, solves it and prints the quantity the
constraint acts on.

### Every weight sums to a total (`Budget`)

```python
from opoise import Budget, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget", total=1.0)])
result = solve(problem)
print(result.status, round(sum(result.weights.values()), 9))
```

`total=0.0` asks for a dollar-neutral portfolio; the row value is the sum of
the weights.

### Per-asset limits (`AssetBounds`)

```python
from opoise import AssetBounds, Budget, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               AssetBounds(name="long_only", lower=0.0, upper=0.10)])
result = solve(problem)
w = result.weights.values()
print(result.status, min(w) >= -1e-9, max(w) <= 0.10 + 1e-9)
```

A `per_asset` entry overrides both default sides for one asset, and
`active=True` applies the limits to `w - benchmark` instead of `w`.

### Bounds on the trade (`TradeBounds`)

```python
from opoise import Budget, Problem, RiskTerm, TradeBounds, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               TradeBounds(name="trade", lower=-0.05, upper=0.05)],
                  initial_holdings=dict(data.benchmark))
result = solve(problem)
print(result.status, max(abs(value) for value in result.trades.values()) <= 0.05 + 1e-9)
```

The bound applies to the trade `w - w0` against the initial holdings, so no
benchmark is involved; a `per_asset` entry replaces both default sides for one
asset.

### Turnover against the initial holdings (`Turnover`)

```python
from opoise import Budget, Problem, RiskTerm, Turnover, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"), Turnover(name="turnover", limit=0.5)],
                  initial_holdings=dict(data.benchmark))
result = solve(problem)
print(result.status, round(result.diagnostics.turnover, 6))
```

The limit is **two-way** turnover, so one-way turnover is half of it.

### Cap the cost of a rebalance (`TransactionCostCap`)

```python
from opoise import (AssetCost, Budget, Problem, RiskTerm, TransactionCostCap,
                    TransactionCostModel, solve, synthetic_data)

data = synthetic_data()
costs = TransactionCostModel(default=AssetCost(buy=0.001, sell=0.002))
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"), TransactionCostCap(name="tc", limit=0.001)],
                  initial_holdings=dict(data.benchmark), transaction_costs=costs)
result = solve(problem)
print(result.status, round(result.diagnostics.costs.total, 6))
```

Output:

```
optimal 0.001
```

The limit is a fraction of NAV (0.001 = 10 bp); without the cap this rebalance
costs 0.001727. With buy = sell = 1 the cap is equivalent to a `Turnover`
constraint with the same limit.

### Group weight bounds (`GroupBounds`)

```python
from opoise import Budget, Bounds, GroupBounds, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
sector = {asset.id: asset.attributes["sector"] for asset in data.universe.assets}
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               GroupBounds(name="sectors", attribute="sector",
                                           bounds={"S0": Bounds(upper=0.30)})])
result = solve(problem)
print(result.status, round(sum(value for asset_id, value in result.weights.items()
                               if sector[asset_id] == "S0"), 6))
```

The bounds apply to the sum of the weights of the assets carrying the label;
`active=True` bounds the group's active weight instead.

### Group stand-alone risk caps (`GroupRiskCap`)

```python
import numpy as np

from opoise import Budget, GroupRiskCap, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
B, F, d = data.risk_model.arrays()
mask = np.array([asset.attributes["sector"] == "S0" for asset in data.universe.assets], dtype=float)
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               GroupRiskCap(name="srisk", attribute="sector", caps={"S0": 0.05})])
result = solve(problem)
x = mask * np.array([result.weights[asset.id] for asset in data.universe.assets])
print(result.status, round(float(np.sqrt(x @ (B @ F @ B.T + np.diag(d)) @ x)), 6))
```

This is the **stand-alone** risk of the group sub-portfolio, not the group's
contribution to total risk. `measure` picks total, factor or specific risk and
`active=True` measures it on `w - benchmark`.

### Beta bounds (`BetaBounds`)

```python
from opoise import BetaBounds, Budget, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               BetaBounds(name="beta", lower=0.8, upper=1.2)])
result = solve(problem)
print(result.status, round(result.diagnostics.beta, 6))
```

The bounds are on the portfolio beta $\beta^{\top} w$, with the per-asset
predicted beta computed from the benchmark; the constraint requires a
benchmark.

### Risk caps and tracking error (`RiskCap`)

```python
from opoise import Budget, Problem, RiskCap, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"), RiskCap(name="te", active=True, limit=0.03)])
result = solve(problem)
print(result.status, round(result.diagnostics.active.total_risk, 6))
```

`active=True` turns the cap into a tracking-error cap; `measure` picks total,
factor or specific risk. Caps are upper bounds only, because a floor on risk is
not convex.

A risk model may name **factor groups**: disjoint non-empty sets of its factors,
whose names are not factor ids. A cap then takes `factors`, a list of group
names or factor ids, and measures the risk of that selection with its own
covariance block. The covariance between the selected factors counts, the
covariance between the selection and the other factors does not, so the cap is
not a slice of the total factor risk. Without `measure` a cap with `factors`
means `measure="factor"`; `measure="total"` adds the specific risk of the
weights. A cap also takes `weights` on variance, `{"factor": a, "specific": b}`
with both keys required and non-negative, and then measures
`sqrt(a * factor variance + b * specific variance)` over all factors, or over
the selection when `factors` is also given.

```python
from opoise import AssetBounds, Budget, FactorRiskModel, Problem, RiskCap, RiskTerm, solve, synthetic_data

data = synthetic_data()
risk_model = FactorRiskModel(**data.risk_model.model_dump(),
                             factor_groups={"market": ["MARKET"], "style": ["STYLE1", "STYLE2"]})
problem = Problem(universe=data.universe, risk_model=risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
                               RiskCap(name="te_style", factors=["style"], active=True, limit=0.003),
                               RiskCap(name="wte", active=True, weights={"factor": 1.0, "specific": 0.25},
                                      limit=0.02)])
result = solve(problem)
print(result.status)
for label in ("te_style", "wte"):
    print(label, round(next(row.value for row in result.diagnostics.constraints if row.row == label), 6))
print({group: round(value, 6) for group, value in result.diagnostics.active.factor_group_risk.items()})
```

```
optimal
te_style 0.000871
wte 0.02
{'market': 0.010007, 'style': 0.000871}
```

The weighted cap is the binding one here; the style tracking-error cap has room
to spare, and `diagnostics.active.factor_group_risk` reports the stand-alone
risk of each named group. Its companion `by_factor_group` holds each group's
Euler contribution to the total risk; groups are disjoint, so those add up with
the ungrouped factors' contributions and the specific contribution. A weighted
factor and specific objective is two terms, `RiskTerm(measure="factor",
aversion=a)` plus `RiskTerm(measure="specific", aversion=b)`.

A file that uses `factor_groups`, `factors` or `weights` needs version 0.5.0 or
later to load; a file that does not use them keeps the current format.

### Factor exposure bounds (`FactorExposureBounds`)

```python
import numpy as np

from opoise import Budget, Bounds, FactorExposureBounds, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               FactorExposureBounds(name="fx",
                                                    bounds={"MARKET": Bounds(lower=1.0, upper=1.0)})])
result = solve(problem)
B, _, _ = data.risk_model.arrays()
print(result.status, round(float(B[:, 0] @ np.array([result.weights[asset.id]
                                                       for asset in data.universe.assets])), 6))
```

One bound per factor id; `active=True` measures the exposure of the active
weights.

### A general linear bound (`LinearBounds`)

```python
from opoise import Budget, LinearBounds, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
first, second = data.universe.assets[0].id, data.universe.assets[1].id
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               LinearBounds(name="pair", coefficients={first: 1.0, second: 1.0},
                                            lower=0.30)])
result = solve(problem)
print(result.status, round(result.weights[first] + result.weights[second], 6))
```

The coefficients name assets and default to 0, so the row bounds any basket,
funding split or hand-made exposure.

## Discrete constraints

A problem with a discrete constraint is a mixed-integer program. The available
discrete constraints are `Cardinality`, `MinHolding`, `GroupCardinality`,
`MinTradeSize`, `TradeCount` and `RoundLots`. Opoise solves it in two stages: a
mixed-integer solver finds the discrete pattern (which names are held, which
are traded), then the continuous solver polishes the weights with the pattern
fixed.

### Installing the solver

The mixed-integer solver is SCIP, an open-source solver bundled in the
`opoise[mip]` extra:

```bash
pip install 'opoise[mip]'
```

Without the extra, `import opoise` and every continuous solve work as before;
a problem with a discrete constraint raises `SolverNotAvailableError` with
install instructions. Alternatively, set `MipSettings(method="heuristic")` to
use the solver-free relax-and-fix heuristic, which handles upper name counts,
minimum holdings, minimum trades and trade counts (but not lower counts or
round lots).

### Cardinality: limit the number of names

```python
from opoise import (AssetBounds, Bounds, Budget, Cardinality, MipSettings,
                    Problem, RiskTerm, SolverSettings, solve, synthetic_data)

data = synthetic_data()
ids = [a.id for a in data.universe.assets]
bounds = AssetBounds(name="bounds", per_asset={i: Bounds(lower=0, upper=0.10) for i in ids})
problem = Problem(
    universe=data.universe, risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget"), bounds,
                 Cardinality(name="card", upper=30)],
    settings=SolverSettings(mip=MipSettings(time_limit=120)),
)
result = solve(problem)
print(result.status, result.mip.stop, len([w for w in result.weights.values() if abs(w) > 1e-8]))
```

Output:

```
optimal gap 17
```

`Cardinality(upper=30)` caps the portfolio at 30 names.

### Minimum holdings: semicontinuous weights

`MinHolding` enforces that every covered weight is either zero or at least
`size` in absolute value: semicontinuous weights. This prevents the solver
from holding tiny positions that are not worth the transaction cost.

```python
from opoise import (AssetBounds, Bounds, Budget, MinHolding, MipSettings,
                    Problem, RiskTerm, SolverSettings, solve, synthetic_data)

data = synthetic_data()
ids = [a.id for a in data.universe.assets]
bounds = AssetBounds(name="bounds", per_asset={i: Bounds(lower=0, upper=0.10) for i in ids})
problem = Problem(
    universe=data.universe, risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget"), bounds,
                 MinHolding(name="mh", size=0.01)],
    settings=SolverSettings(mip=MipSettings()),
)
result = solve(problem)
print(result.status, len([w for w in result.weights.values() if abs(w) > 1e-8]))
```

Output:

```
optimal 11
```

Every held name has weight at least 0.01 (1% of NAV). Use `per_asset` to set
different minimums per asset or to exempt an asset with size 0.

### Per-group counts

`GroupCardinality` bounds the count of held names per attribute group, e.g.
"at most 3 names per sector".

```python
from opoise import (AssetBounds, Bounds, Budget, CountBounds, GroupCardinality,
                    MipSettings, Problem, RiskTerm, SolverSettings, solve, synthetic_data)

data = synthetic_data()
ids = [a.id for a in data.universe.assets]
bounds = AssetBounds(name="bounds", per_asset={i: Bounds(lower=0, upper=0.10) for i in ids})
problem = Problem(
    universe=data.universe, risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget"), bounds,
                 GroupCardinality(name="gc", attribute="sector",
                                  bounds={"S0": CountBounds(upper=3),
                                          "S1": CountBounds(upper=3),
                                          "S2": CountBounds(upper=3)})],
    settings=SolverSettings(mip=MipSettings()),
)
result = solve(problem)
print(result.status)
```

Output:

```
optimal
```

### Why a lower count above zero needs a minimum

A `Cardinality(lower=L)` constraint says "hold at least L names". Without a
`MinHolding`, the solver could count a name with weight 1e-10 as "held".
With `MinHolding(size=m)`, every counted name has weight at least m, so the
count is meaningful. Opoise validates this: a `Cardinality` with a lower
bound above 0 requires a `MinHolding` covering every counted asset. A lower
bound of 0 constrains nothing and is accepted without a `MinHolding`.

### Minimum trade size: `MinTradeSize`

A `MinTradeSize` constraint enforces in the solve what the post-trade filter
approximates after it: every trade is either zero or at least `size` in
absolute value. Typical 0.001–0.005 (a few basis points of NAV, below which a
ticket is not worth the execution cost). Use the constraint when the filter's
heuristic leaves too much value on the table; the constraint is exact but
slower (a mixed-integer solve).

A `PostTrade` filter and a `MinTradeSize` constraint on the same problem are
refused: the constraint already enforces the minimum in the solve.

### Trade count: `TradeCount`

A `TradeCount(upper=K)` constraint limits the number of assets traded to at
most K. The constraint is relaxable: it can be soft (penalty per extra trade)
or prioritised. Typical: 40–100 trades for a large rebalance.

### Round lots: `RoundLots`

A `RoundLots` constraint requires every lotted trade to be a whole number of
lots. The lot size is shares per lot × price / NAV; the `lot_size` helper
converts adapter inputs:

```python
from opoise import lot_size
lot = lot_size(shares=100, price=50.0, portfolio_value=1_000_000)
# lot = 0.005
```

A budget equality with lots on every asset is hard to satisfy; use a cash
asset without a lot or a `LinearBounds` range on the total instead of an
exact `Budget`. With `allow_close=True` (the default) a position may also be
closed in full whatever its size (odd-lot liquidation).

### MipSettings

`SolverSettings.mip` controls the mixed-integer stage:

| Field | Default | Meaning |
|---|---|---|
| `solver` | `"SCIP"` | Mixed-integer solver; only SCIP is supported |
| `time_limit` | `60.0` | Wall-clock seconds per MIP solve; `None` for no limit |
| `gap` | `1e-4` | Relative optimality gap at which the solver may stop |
| `polish` | `True` | Re-solve with the continuous solver after fixing the pattern |
| `options` | `{}` | SCIP parameters passed through, e.g. `{"limits/nodes": 1000}` |
| `method` | `"exact"` | `"exact"` (branch-and-bound, needs SCIP) or `"heuristic"` (solver-free relax-and-fix) |
| `max_iter` | `10` | Maximum fix passes for the heuristic method |

### Choosing exact vs heuristic

The exact method (`method="exact"`) finds the proven optimum (to the stated
gap) but needs SCIP installed. The heuristic method (`method="heuristic"`)
works without SCIP and is faster for very large problems, but may not find
the optimum. The heuristic handles upper name counts, minimum holdings,
minimum trades and trade counts; it refuses lower name counts and round lots
with `SolverCapabilityError`. Reading `result.mip`: `method` reports which
path ran, `stop` is `"converged"` (every discrete rule holds) or
`"max_iter"` (status `optimal_inaccurate`, message lists the row labels
still violated), `best_bound` is the continuous relaxation optimum, `gap` is
the relative gap to the best bound, `iterations` counts the fix passes.

### Why tight bounds matter

Discrete constraints use big-M indicator rows: a binary variable `z` switches a
weight on or off. For a long-only asset, `0 ≤ w ≤ hi · z`, so `z = 0` forces
`w = 0` and `z = 1` lets `w` range up to its bound. The general case splits
the weight into positive and negative parts, each gated by its own binary. The
big-M is the bound itself, so **tight finite bounds on every asset are
required**. Without them the indicator rows are unbounded and the solver
cannot proceed.

Hard `AssetBounds` or `TradeBounds` supply the big-M; soft or prioritised
bounds do not count. A problem without finite bounds on every asset raises a
validation error that names the constraint, lists up to five missing assets
with their missing sides (then `(+N more)` if there are more), and suggests a
hard `AssetBounds` or `TradeBounds`.

### Polish and duals

With `polish=True` (the default), the continuous solver re-solves with the
discrete pattern fixed. The reported weights, objective and duals are the
polished ones: duals are the sensitivity of the optimal objective to the row
bounds, conditional on the pattern. Count rows and empty rows report
`dual=None`. Without polish, every dual is `None`. For the heuristic method,
the heuristic always ends on a continuous solve with the pattern fixed, so
`polish` is ignored and `MipReport.polished` is True.

At a bound where the optimal pattern switches, the value function has a kink
and no dual exists; the report gives the one-sided value of the current
pattern.

## When a problem is infeasible

An infeasible problem returns status `infeasible` with no weights, and, unless
`diagnose_infeasibility=False`, a report naming a conflict set:

```python
from opoise import AssetBounds, BetaBounds, Budget, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               AssetBounds(name="long_only", lower=0.0),
                               BetaBounds(name="beta_min", lower=5.0)])
result = solve(problem)
print(result.status)
print(result.infeasibility.conflict_set)
print(result.infeasibility.solves)
print(result.message)
```

The set is minimal with respect to the subset solves the filter completed:
dropping any member makes the rest feasible. It names one conflict only, so a
second, independent conflict elsewhere in the problem is not listed. When a
subset solve is inconclusive (a solver error, or reduced accuracy) the
constraint is kept in the set and the message warns that the set may not be
minimal. Set `SolverSettings(diagnose_infeasibility=False)` to skip the extra
solves; the result then carries `infeasibility=None` and the message
`"infeasible (diagnosis disabled)"`.

The diagnosis costs one feasibility solve per constraint plus one, so on a
large problem with many constraints turn it off when you only need the status.

## Sector share-of-risk caps

Two constraints limit how much risk one sector carries, and they mean different
things.

`GroupRiskCap` (variant A) caps the **stand-alone** risk of the sector
sub-portfolio: the sector's own covariance with every other asset weighted
zero. It is a second-order cone, so it solves in one convex pass to a global
optimum, and it is the right tool when you want to limit what the sector would
lose on its own.

`GroupRiskShareCap` (variant B) caps the sector's **share of the portfolio's
total or active risk**: its Euler contribution divided by the total risk. This
is the quantity risk attribution reports, but it is not convex, so `solve`
runs a sequential convex approximation instead of one solve. Every iterate
satisfies the true caps within solver tolerance. Subproblems that return status
`optimal_inaccurate` are accepted, so a cap can be missed by an amount of the
order of the solver tolerance. The answer is a local optimum that depends on
the starting point, which is the minimum of the problem without the share caps.
The first subproblem can report `error` even when the non-convex problem is
feasible, because the inner approximation at the starting point can be too
tight, so that status is not a proof of infeasibility.

```python
from opoise import Budget, GroupRiskShareCap, Problem, RiskTerm, solve, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model,
                  benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget"),
                               GroupRiskShareCap(name="share", attribute="sector",
                                                 caps={"S0": 0.30})])
result = solve(problem)
print(result.status, result.sca.converged, result.sca.iterations)
print({label: round(value, 6) for label, value in result.sca.shares["share"].items()})
print(result.diagnostics.binding)
```

Read the outcome from three places:

- `result.sca` is a `ScaReport` whenever the sequential approximation ran to
  a result (`status` `optimal` or `optimal_inaccurate`), and `None` otherwise:
  for a problem without a share cap, and on the failure paths, namely when
  the solve without the share caps is not optimal (that result is returned
  with a `"without the share caps: "` message prefix), when a subproblem
  hits a solver error, and when an iteration subproblem is not optimal (the
  result then has status `error`). `converged` is true only when the last
  iteration moved no weight by more than `sca_tol`; that is a stopping rule,
  not a certificate that the weights are optimal. `max_weight_change` is that
  movement and `iterations` counts the convex subproblems solved (the starting
  solve of the problem without the share caps is not one of them).
- `result.sca.shares[constraint_name]` holds the **true** share of every label
  of the attribute, in order of first appearance (`UNASSIGNED` included), and
  the values sum to 1 when the total risk is positive
  ($x^{\top} \Sigma x > 0$); when it is zero, every share is reported as 0.
  The row report for `name[label]` carries the same
  number as its value, the cap as its upper bound and no lower bound.
- `result.status` is `optimal` when the iteration converged on an exact
  optimum. Running out of `SolverSettings(sca_max_iterations=...)` gives
  `optimal_inaccurate` with `converged` false and a message naming the last
  weight change: the weights still satisfy the caps within solver tolerance,
  but they may be sub-optimal, and the result never claims otherwise.

`sca_max_iterations` (default 50) and `sca_tol` (default 1e-6) trade
accuracy for time: a loose cap needs a single iteration, a binding one typically
five to ten. Options besides CLARABEL, SCS or MOSEK do not apply here: OSQP is
refused with `SolverCapabilityError` because every subproblem has a convex
quadratic constraint and is not a QP.

## Soft constraints and priorities

### Soft constraints

A hard constraint is a wall: if the problem cannot meet it, the solve is
infeasible. A soft constraint may be violated at a price, which suits a limit
that is a preference rather than a rule. Give any constraint except a
`GroupRiskShareCap` a `soft` specification: `SoftSpec(penalty, norm, scale)`.
`penalty` is the objective cost of one unit of violation (`penalty=0` only
monitors the row), `norm` is `"l1"` (cost proportional to the violation, the
default) or `"l2"` (cost proportional to its square), and `scale` is the
violation that counts as one unit, in the unit of the row (a weight, a risk, a
beta; `docs/formulation.md` lists them).

To choose the penalty, solve the problem hard first and read the `dual` of the
row: with an L1 penalty, anything above `abs(dual) * scale` gives the hard
solution back, and anything below lets the constraint give way. Each row report
then carries `mode` (`"soft"`, `"priority"` or `"hard"`), `violation` (how far outside its
bounds the row ended, zero when it holds) and `penalty` (what the row adds to the
objective). `result.diagnostics.relaxed` lists the soft rows that ended violated,
`result.diagnostics.penalty` is the total penalty, and `result.objective_value`
includes it. A soft row held exactly at its bound is `binding`, not `relaxed`.

```python
from opoise import Budget, Problem, RiskCap, RiskTerm, SoftSpec, solve, synthetic_data

data = synthetic_data()


def build(**extra):
    caps = [Budget(name="budget"), RiskCap(name="te", active=True, limit=0.03, **extra)]
    return Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                   objective=[RiskTerm(aversion=1.0)], constraints=caps)


def te_row(result):
    return next(row for row in result.diagnostics.constraints if row.row == "te")


dual = te_row(solve(build())).dual
soft = solve(build(soft=SoftSpec(penalty=0.5 * abs(dual))))
row = te_row(soft)
print(round(dual, 6), row.mode, round(row.violation, 6), round(row.penalty, 6), soft.diagnostics.relaxed)
```

A soft constraint is never the cause of an infeasible result, so the conflict
search leaves it out. A problem cannot combine a soft or prioritised constraint
with a `GroupRiskShareCap`: it fails validation with a message that names the
first such constraint.

### Priority levels

A prioritised constraint is hard as long as the problem can be solved with it.
Give any constraint except a `GroupRiskShareCap` a `priority`, an integer of 1 or
more with 1 the most important; a constraint cannot have both a `priority` and a
`soft` specification. If the problem is infeasible as stated, Opoise relaxes the
levels one at a time: it finds the least violation of level 1 that the hard rows
allow, holds level 1 to that, finds the least violation of level 2, and so on,
and then optimises the objective with every level held. Constraints with the same
value form one level and the values need not be consecutive. The violations of a
level are added as they are, so give rows with different units different levels.

The example asks for a beta of at least 1.3 and a tracking error of at most 2%
with long-only weights, which cannot both hold. With the beta first, the beta
holds and the tracking error gives way; swap the priorities and the tracking
error holds:

```python
from opoise import AssetBounds, BetaBounds, Budget, Problem, RiskCap, RiskTerm, solve, synthetic_data

data = synthetic_data()


def build(beta_priority, te_priority):
    caps = [Budget(name="budget"), AssetBounds(name="long_only", lower=0.0),
            BetaBounds(name="beta_min", lower=1.3, priority=beta_priority),
            RiskCap(name="te", active=True, limit=0.02, priority=te_priority)]
    return Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                   objective=[RiskTerm(aversion=1.0)], constraints=caps)


for first, second in ((1, 2), (2, 1)):
    result = solve(build(first, second))
    report = result.hierarchy
    print(result.status, report.relaxed, report.solves, result.diagnostics.relaxed)
    print([(level.priority, level.constraints, round(level.violation, 4)) for level in report.levels])
```

`result.hierarchy` is `None` for a problem without a prioritised constraint. For
one, `relaxed` says whether any relaxation happened (false and `solves == 1` when
the problem was feasible as stated), and each `LevelReport` gives the level's
`priority`, its `constraints`, the best `minimum` violation it could reach, the
`cap` that later levels respect (`minimum` plus `hierarchy_tol` times the larger
of 1 and the minimum, with `hierarchy_tol` a solver setting that defaults to
`1e-6`) and the `violation` measured on the returned weights. A relaxed result
has status `optimal` (or `optimal_inaccurate` when a level or the last solve
reported reduced accuracy), a message that starts with `infeasible as stated`
and lists each level's violation, and the violated rows in `diagnostics.relaxed`.
The solve costs the levels plus two solver calls (`hierarchy.solves`). If the
hard constraints are infeasible on their own, no relaxation can help: the
status is `infeasible` and the conflict set names hard constraints only.

## Minimum trade size

An optimizer can leave trades too small to execute. There are two ways to
handle this. The post-trade filter described below is a heuristic that removes
every trade smaller than `min_trade` after the solve; it never changes the
main result. The `MinTradeSize` constraint is exact: it enforces the minimum
in the mixed-integer solve itself, so every trade in the reported weights is
either zero or at least `size`. The constraint is slower but gives a better
objective when small trades are costly.

### Post-trade filter

A post-trade specification
removes every trade smaller than `min_trade` (a fraction of NAV) after the
solve and reports the filtered portfolio next to the optimum. Three modes:

- `drop` sets the small trades to zero and keeps every other weight. The other
  trades stay exactly at the optimum, so constraint breaches and a budget gap
  are possible; both are measured and reported, never hidden.
- `nearest` moves the remaining trades as little as possible, in the
  least-squares sense, to satisfy the constraints again with the small trades
  held at zero. The squared distance has a unique minimum, so the filtered
  portfolio does not depend on the solver.
- `resolve` solves the problem again with the small trades held at zero, so the
  remaining trades follow the original objective. It moves more than
  `nearest` but reaches the best objective of the three.

A re-solve can shrink another trade below the threshold; `nearest` and
`resolve` then hold that trade at zero as well and repeat, up to `max_iter`
passes (default 10). Without initial holdings every trade is a weight, so the
filter becomes a minimum position size.

```python
from opoise import Budget, PostTrade, Problem, RiskCap, RiskTerm, SolverSettings, solve, synthetic_data

data = synthetic_data()
settings = SolverSettings(post_trade=PostTrade(min_trade=0.01, mode="resolve"))
problem = Problem(
    universe=data.universe,
    risk_model=data.risk_model,
    benchmark=data.benchmark,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget"), RiskCap(name="te", active=True, limit=0.05)],
    initial_holdings=dict(data.benchmark),
    settings=settings,
)
result = solve(problem)
print(result.post_trade.dropped)
print(round(result.post_trade.budget_gap, 12))
print(result.post_trade.violated)
print(round(result.post_trade.objective_before, 10), round(result.post_trade.objective_after, 10))
```

Reading the report:

- The main fields of the result (`status`, `weights`, `trades`,
  `objective_value`, `diagnostics`) stay those of the unfiltered optimum;
  `result.post_trade.weights` is the tradeable portfolio and
  `result.post_trade.assets` lines up every universe asset with its initial
  holding, original weight, filtered weight and both trades.
- `passes` counts the solves of `nearest` and `resolve` (a failed pass counts)
  and is 0 for `drop` and when no trade was small; `converged` says whether
  every remaining trade reaches `min_trade`, and `small_trades` names the ones
  that do not when `max_iter` runs out.
- `status` is the original status for `drop`. For `nearest` and `resolve` it
  is the status of the pass the report carries: a pass that fails on its first
  attempt gives that solve's status and no portfolio (`weights`,
  `diagnostics` and `objective_after` are `None`), while a pass that fails
  later keeps the previous pass, its weights and its remaining `small_trades`,
  with `converged` false.
- `fixed` lists the assets held at their initial holding and `dropped` those
  among them whose original trade was not exactly zero, solver residue
  included; `turnover_dropped` is the turnover those assets carried.
- `budget_gap` is the change in the sum of the weights, `distance` the L2
  distance to the optimum and `turnover_after` the two-way turnover of the
  filtered portfolio; `objective_before` and `objective_after` are the
  original objective at the optimum and at the filtered weights.
- `violated` lists every row the filtered portfolio breaks, in row order, and
  `diagnostics` measures every row at the filtered weights, soft and priority
  rows included. For `drop` these are the breaches the removal caused; for
  `nearest` they include any soft row the projection did not enforce (a weight
  distance and an objective penalty have no common unit, so soft rows are
  measured, not imposed); `resolve` re-solves with them penalised as before.

Only `resolve` reports duals, because only it re-solves the objective: they
are the sensitivities of the fixed-trade problem, so the fixed trades take part
in them. `drop` and `nearest` leave every `dual` at `None`, and a
share-of-risk row has no dual in any mode. The filter needs the constraint name
`post_trade_fixed` for itself, so a problem cannot use that name while
`post_trade` is set.

`apply_post_trade(problem, result, spec=None)` applies a filter to an existing
result, so the modes can be compared on one solve:

```python
from opoise import Budget, PostTrade, Problem, RiskTerm, solve, synthetic_data
from opoise.post_trade import apply_post_trade

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)],
                  constraints=[Budget(name="budget")], initial_holdings=dict(data.benchmark))
result = solve(problem)
for mode in ("drop", "nearest", "resolve"):
    filtered = apply_post_trade(problem, result, PostTrade(min_trade=0.01, mode=mode))
    print(mode, round(filtered.post_trade.objective_after, 9), filtered.post_trade.violated)
```

A trade pinned by another constraint at exactly `min_trade` can come back a
hair below it and be removed, which can make `nearest` or `resolve`
infeasible (for example a trade lower bound equal to `min_trade`); set
`min_trade` a little below such a bound. The comparison is strict, with no
tolerance of its own.

## Expected returns

An `AlphaSignal` carries per-asset expected returns, in fractions, over the
risk model's horizon (an annual covariance needs annual alphas). The signal is
declarative: the engine reads it, never estimates it. Build one from a dict
keyed by asset id, with an optional per-asset standard error:

```python
from opoise import AlphaSignal
sig = AlphaSignal(values={"A000": 0.02, "A001": 0.01},
                  uncertainty={"A000": 0.005, "A001": 0.004})
```

Universe assets absent from `values` are refused by default (`missing="error"`);
set `missing="zero"` to treat them as zero. The `uncertainty` dict, when given,
must have exactly the keys of `values`: an alpha without an uncertainty is
refused rather than silently given zero.

`scale` on `AlphaTerm` converts units (12 for monthly alphas with an annual
model) or sets the signal's weight against risk. Mean-variance in eight lines:

```python
from opoise import AlphaTerm, Budget, Problem, RiskTerm, solve
p = Problem(universe=data.universe, risk_model=data.risk_model,
            objective=[AlphaTerm(), RiskTerm(aversion=2.0)],
            constraints=[Budget(name="budget")], alpha=sig)
r = solve(p)
```

The closed form is $w^\star = \Sigma^{-1}s/(2\lambda)$; with a budget it is
$(2\lambda\Sigma)^{-1}(s + \nu 1)$. An `AlphaTerm` alone with no risk term and
no bounds is unbounded (a status, not an error): always add a risk term or
bounds.

`result.diagnostics.alpha` carries the expected return, the active expected
return against the benchmark, per-asset contributions and the uncertainty
($\lVert \sigma_\alpha \circ w \rVert_2$). `alpha_report(problem, weights)` does
the same on any portfolio, whether or not it came from a solve. A problem
without an alpha signal returns `None` from both.

Duals and soft penalties are in return-utility units: a soft penalty above
`|dual|` reproduces the hard solve.

### Return minus volatility or tracking error

`RiskStdTerm` adds a standard-deviation risk term to the objective:
`aversion * sqrt(x' Sigma_sel x)`, with the same `measure`, `active`,
`factors` and `weights` fields as `RiskCap`. A common use is expected
return minus a multiple of volatility or tracking error:

```python
from opoise import AlphaSignal, AlphaTerm, AssetBounds, Budget, Problem, RiskStdTerm, solve, synthetic_data

data = synthetic_data()
ids = data.universe.ids()
alpha = AlphaSignal(values={asset_id: 0.03 - 0.01 * i for i, asset_id in enumerate(ids)})
problem = Problem(
    universe=data.universe,
    risk_model=data.risk_model,
    benchmark=data.benchmark,
    alpha=alpha,
    objective=[AlphaTerm(), RiskStdTerm(aversion=0.5, active=True)],
    constraints=[
        Budget(name="budget"),
        AssetBounds(name="long_only", lower=0.0),
    ],
)
result = solve(problem)
print(result.status)
print(round(result.diagnostics.active.total_risk, 6))
```

With a budget only and no other constraints, `-alpha'w + k * sigma(w)` is
bounded iff $k \geq \tau = \sqrt{\alpha' P \alpha}$ where $P$ is built from
the selected risk matrix; below that threshold the status is `unbounded`.
A singular selected matrix (e.g. `measure="factor"` with no specific part)
is unbounded at every aversion with a budget only.

To translate a variance aversion $\gamma$ to a std aversion $k$: at the
optimum $k = 2 \gamma \sigma^*$, so $k$ depends on the solution.

### Enhanced portfolio optimisation

`EpoTerm` replaces `AlphaTerm` + `RiskTerm` with a single term that shrinks all
correlations toward zero by a factor $\theta$ and optionally pulls the portfolio
toward an anchor (Pedersen, Babu & Levine 2021). The shrunk covariance is
$\Sigma_\theta = (1-\theta)\Sigma + \theta V$, where $V = \mathrm{diag}(\Sigma)$;
no $n \times n$ matrix is formed.

```python
from opoise import AlphaSignal, Budget, EpoTerm, Problem, solve
sig = AlphaSignal(values={a.id: 0.01 for a in data.universe.assets},
                  uncertainty={a.id: 0.002 for a in data.universe.assets})
p = Problem(universe=data.universe, risk_model=data.risk_model,
            objective=[EpoTerm(aversion=2.0, shrinkage=0.75, anchor="benchmark")],
            constraints=[Budget(name="budget")], alpha=sig, benchmark=data.benchmark)
r = solve(p)
```

`shrinkage` is $\theta \in [0, 1]$: $\theta = 0$ is MVO (equals `AlphaTerm` +
`RiskTerm`); $\theta = 1$ with an anchor is $w = a$; $\theta = 1$ with
`anchor="none"` is the signal-weighted portfolio $w_i = s_i/(2\lambda V_i)$.
`anchor` is "none" (default), "benchmark" or "initial". The term is a convex QP
for every $\theta$; OSQP accepts it.

EPO changes the covariance **only inside its own objective term**. Risk caps,
`RiskTerm`s next to it, risk reports and duals use the risk model's $\Sigma$
unchanged. Combining `EpoTerm` and `AlphaTerm` in the same problem is refused
(the EPO term already contains the alpha); combining `EpoTerm` and `RiskTerm` is
allowed (the closed forms then no longer apply).

`shrinkage` ($\theta$) is the caller's choice: the paper's tests use values in
the 0.5–0.9 range and tune $\theta$ out of sample. Start near 0.75 and move
toward 0 only when you have a well-conditioned covariance estimate and a reason
to trust it. This is the return-uncertainty shrinkage (PBL's $w$), not a
covariance-estimation shrinkage.

### Robust alpha

`AlphaUncertaintyTerm` adds a worst-case penalty for alpha uncertainty. The
term is $\kappa\,\|\Omega^{1/2}(w - a)\|_2$, where $\kappa$ is `kappa`, $a$ is
the anchor, and $\Omega$ is the uncertainty shape (`omega`). With
`omega="diagonal"` (default), $\Omega = V = \mathrm{diag}(\Sigma)$;
with `omega="signal"`, $\Omega = \mathrm{diag}(\sigma_\alpha^2)$ from the
per-asset standard errors in `AlphaSignal.uncertainty`;
with `omega="risk"`, $\Omega = \Sigma$.

```python
from opoise import AlphaSignal, AlphaTerm, AlphaUncertaintyTerm, Budget, Problem, RiskTerm, solve
sig = AlphaSignal(values={a.id: 0.01 for a in data.universe.assets},
                  uncertainty={a.id: 0.002 for a in data.universe.assets})
p = Problem(universe=data.universe, risk_model=data.risk_model,
            objective=[AlphaTerm(), RiskTerm(aversion=2.0),
                       AlphaUncertaintyTerm(kappa=0.5, omega="signal", anchor="benchmark")],
            constraints=[Budget(name="budget")], alpha=sig, benchmark=data.benchmark)
```

The term is a second-order cone; OSQP cannot solve it (use Clarabel, SCS or
MOSEK). With `omega="diagonal"`, the robust minimiser traces EPO's portfolios
at an implied $\theta^\star$; the robust term has a dead zone (unconstrained,
$w^\star = a$ exactly when $\kappa$ is large enough), whereas EPO reaches the
anchor only at $\theta = 1$. Combining `EpoTerm` and `AlphaUncertaintyTerm` is
allowed but double-shrinks.

If the solver returns `optimal_inaccurate` near the kink (large $\kappa$),
loosen the tolerances rather than tighten them.

### Extending with alpha-aware terms

A project term that reads the signal sets `requires_alpha = True` on its class
and uses `ctx.alpha` (a float array in universe order, `None` without a signal;
validation refuses the term when the problem has no alpha). The context also
carries `ctx.alpha_sd` (the per-asset standard errors, `None` without
uncertainty) and `ctx.variance` ($\mathrm{diag}(\Sigma)$ in factor form).

## Transaction costs

A transaction cost model describes the cost of moving from the initial holdings
to a new portfolio. Costs are fractions of NAV (return units): a linear cost of
0.001 (10 bp) on a trade of 0.05 of NAV costs 0.00005 of NAV.

Build a model with `default` (cost of every asset) or `per_asset` (overrides
keyed by asset id), or both:

```python
from opoise import AssetCost, TransactionCostModel, spread_commission

# From half-spread, commission and fees
costs = TransactionCostModel(default=spread_commission(0.0005, 0.0002, sell_fee=0.001))

# Per-asset overrides
costs = TransactionCostModel(
    default=AssetCost(buy=0.001, sell=0.002),
    per_asset={"A003": AssetCost(buy=0.01, sell=0.01)}
)
```

Typical values are 0.0002-0.003 for liquid equities (half-spread + commission
+ fees). An `AssetCost()` with every field 0 is an explicitly free asset
(cash, a futures overlay).

`TransactionCostTerm.scale` amortises the one-off cost against the per-horizon
alpha and risk: for an annual alpha and an expected holding period of h years,
`scale = 1/h`. Default 1.0 charges the full cost against one horizon.

A complete example that builds a problem, solves it and reads the cost:

```python
from opoise import (
    Budget, Problem, RiskTerm, TransactionCostModel, TransactionCostTerm,
    solve, spread_commission, synthetic_data,
)

data = synthetic_data()
costs = TransactionCostModel(default=spread_commission(0.0005, 0.0002, sell_fee=0.001))
p = Problem(
    universe=data.universe, risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0), TransactionCostTerm()],
    constraints=[Budget(name="budget")],
    initial_holdings=data.benchmark,
    transaction_costs=costs,
)
result = solve(p)
print(result.diagnostics.costs.total)
```

Read the cost on any result:

```python
result.diagnostics.costs.total      # total cost, fraction of NAV
result.diagnostics.costs.by_asset   # cost per asset
```

Or on any portfolio, solved or not:

```python
from opoise import cost_report
report = cost_report(p, result.weights)
```

Linear costs already leave small trades undone (the no-trade band); use the
minimum-trade filter only for hard minimums.

### Cap the transaction cost

A `TransactionCostCap` limits the total cost of the trades:

```python
from opoise import (
    Budget, Problem, RiskTerm, TransactionCostCap, TransactionCostModel,
    AssetCost, solve, synthetic_data,
)

data = synthetic_data()
costs = TransactionCostModel(default=AssetCost(buy=0.001, sell=0.002))
p = Problem(
    universe=data.universe, risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0)],
    constraints=[Budget(name="budget"),
                 TransactionCostCap(name="tc", limit=0.001)],
    initial_holdings=data.benchmark,
    transaction_costs=costs,
)
result = solve(p)
tc = next(r for r in result.diagnostics.constraints if r.row == "tc")
print(tc.binding, round(tc.value, 6))
```

Output:

```
True 0.001
```

The limit is a fraction of NAV (0.001 = 10 bp). The cap uses the unscaled
cost; a `TransactionCostTerm`'s `scale` never affects it. With buy = sell = 1
the cap is equivalent to a `Turnover` constraint with the same limit.

### Market impact

The per-asset cost can include a market impact term $k\,|t|^p$ with $p = 1.5$
(square-root law) or $p = 2$ (quadratic). `square_root_impact` computes $k$
from daily volatility $\sigma$, average daily volume $\mathit{ADV}$, portfolio
value $V$ and a scaling factor $\eta$:

```python
from opoise import square_root_impact

# sigma daily vol fraction, ADV and NAV in currency, eta ~ 1
k = square_root_impact(0.02, 5e7, 1e9, eta=0.8)
print(round(k, 4))
```

Output:

```
0.0716
```

$\eta \approx 1$ is Grinold & Kahn's rule of thumb "it costs roughly one day's
volatility to trade one day's volume". Set `impact_power=2.0` on the model for
the quadratic (QP) approximation:

```python
from opoise import AssetCost, TransactionCostModel, square_root_impact

k = square_root_impact(0.02, 5e7, 1e9, eta=0.8)
costs = TransactionCostModel(
    default=AssetCost(buy=0.001, sell=0.002, impact=k),
    impact_power=2.0,  # quadratic (QP) approximation; the default 1.5 is the square-root law
)
print(costs.impact_power)
```

Output:

```
2.0
```

With $p = 3/2$ the problem is a cone program (Clarabel, SCS or MOSEK); with
$p = 2$ it is a QP as a term but a cone row when capped. Objectives with
$|t|^{3/2}$ are flat near the optimum in some directions: at tight tolerances
the objective matches closed forms to $\le 10^{-11}$ while weights match to
$\sim 10^{-6}$.

### Piecewise-linear cost curves

A cost curve is a list of (trade size, marginal cost) points. Trade sizes are
in fractions of NAV, starting at 0 and strictly increasing; the marginal cost
is per unit traded on each segment, the last applying up to infinity. The
curve is symmetric in buys and sells.

```python
from opoise import AssetCost, TransactionCostModel

# Convex curve: marginals are non-decreasing
curve = [(0.0, 0.0005), (0.02, 0.002), (0.05, 0.006)]
costs = TransactionCostModel(default=AssetCost(curve=curve))
```

A non-convex curve is accepted and replaced by its lower convex envelope for
the solve. The report flags which assets were convexified:

```python
from opoise import AssetCost, TransactionCostModel, Problem, RiskTerm, TransactionCostTerm, solve, synthetic_data

# Non-convex curve: marginal falls from 0.004 to 0.001
curve = [(0.0, 0.004), (0.02, 0.001), (0.06, 0.006)]
costs = TransactionCostModel(default=AssetCost(curve=curve))
data = synthetic_data()
p = Problem(
    universe=data.universe, risk_model=data.risk_model,
    objective=[RiskTerm(aversion=1.0), TransactionCostTerm()],
    constraints=[],
    initial_holdings=data.benchmark,
    transaction_costs=costs,
)
result = solve(p)
print(result.diagnostics.costs.convexified[:3])
print(round(result.diagnostics.costs.envelope_gap, 12))
```

Output:

```
['A000', 'A001', 'A002']
0.000343913338
```

`convexified` lists the assets whose curve was replaced by its envelope;
`envelope_gap` is the raw-curve cost minus the envelope cost at the reported
trades ($\ge 0$, None when nothing was convexified). Inspect `convexified` to
find assets where the fitted curve has a wiggle and fix it upstream.

## Scenario sweeps

A sweep solves many variants of one problem — different turnover limits,
risk caps, aversions — and returns one record per scenario so the results
can be compared side by side.  It is meant for exploration at a prompt or
in a notebook: results live in memory, nothing is stored on disk, and no
plot is made.

```python
from opoise import (
    AlphaSignal, AlphaTerm, AssetBounds, Budget, Problem, RiskCap, RiskTerm, Turnover,
    run_scenarios, scenario_frontier, synthetic_data,
)

data = synthetic_data(n_assets=12, n_factors=3, n_sectors=3, seed=3)
ids = data.universe.ids()
alpha = AlphaSignal(values={i: 0.002 * ((k * 5) % 7 - 3) for k, i in enumerate(ids)})
problem = Problem(
    universe=data.universe,
    risk_model=data.risk_model,
    benchmark=data.benchmark,
    alpha=alpha,
    initial_holdings={i: 1 / 12 for i in ids},
    objective=[AlphaTerm(scale=1.0), RiskTerm(aversion=5.0, active=True)],
    constraints=[
        Budget(name="budget"),
        AssetBounds(name="long_only", lower=0.0, upper=0.3),
        Turnover(name="turnover", limit=0.5),
        RiskCap(name="te", active=True, limit=0.05),
    ],
)

sweep = run_scenarios(problem, {
    "constraints[turnover].limit": [0.1, 0.3, 0.6],
    "constraints[te].limit": [0.03, 0.05],
})
for r in sweep:
    risk = "-" if r.active_risk is None else f"{r.active_risk:.4f}"
    print(r.index, list(r.params.values()), r.status, risk)

front = scenario_frontier(sweep, {"turnover": "min", "active_risk": "min"})
print([r.index for r in front])
rows = sweep.to_rows()
print(sorted(rows[0]))
```

The loop prints one line per scenario (the limits, the status, the active
risk of the solution); a scenario with limits that cannot all hold is
`infeasible` and the sweep goes on.  The next line is the indices of the
scenarios on the frontier of turnover against active risk (two scenarios
that give the same portfolio are both kept).  The last line lists the
columns of a flat row:

```
0 [0.1, 0.03] infeasible -
1 [0.1, 0.05] infeasible -
2 [0.3, 0.03] infeasible -
3 [0.3, 0.05] optimal 0.0376
4 [0.6, 0.03] optimal 0.0161
5 [0.6, 0.05] optimal 0.0161
[3, 4, 5]
['active_expected_return', 'active_risk', 'beta', 'constraints[te].limit', 'constraints[turnover].limit', 'expected_return', 'index', 'message', 'n_holdings', 'objective_value', 'solve_seconds', 'status', 'total_risk', 'transaction_cost', 'turnover']
```

**Naming a parameter.** A parameter is a dotted path with optional bracket
selectors.  A constraint is addressed by its unique name
(`constraints[turnover].limit`); an objective term by position
(`objective[1].aversion`) or by its type tag when the tag is unique
(`objective[risk].aversion`); a dict field by its key
(`settings.solver_options[max_iter]`).  Errors name the available options
when a name, index or key is not found.

**Input forms.** A dict of lists produces the Cartesian product (first key
slowest); a list of dicts runs the scenarios exactly as given, in order, and
the key sets may differ between dicts.  An empty dict `{}` is the base
problem unchanged.  numpy arrays and ranges are accepted as value lists;
numpy scalars are converted to Python scalars.

**What a record holds.** Each record carries the scenario index, the
parameter values, the status (`optimal`, `optimal_inaccurate`, `infeasible`,
`unbounded` or `error`), a message, ten metric fields (objective, total
risk, active risk, expected return, active expected return, turnover, number
of holdings, transaction cost, beta, solve time) and the full `Result`.
`apply_scenario(problem, record.params)` rebuilds the problem that scenario
solved.

**Failures.** An invalid value, an infeasible solve and a solver error each
become a record; the sweep never aborts on a single-scenario failure.
Ctrl-C returns the records finished so far with `interrupted=True` and a
warning; pass `on_interrupt="raise"` to re-raise instead.

**The frontier.** `scenario_frontier(records, {metric: "min"/"max", ...})`
returns the non-dominated records for two or more chosen metrics.  Two
values are considered equal within a relative tolerance (`tol=1e-5` by
default); records that are equal in every chosen metric do not dominate
each other and are all kept.  Only solved records with every chosen metric
present are eligible.

**Large sweeps.** `max_scenarios` (default 10 000) refuses to expand a
product larger than the limit; the count is computed from the lengths
before anything is materialised.  `keep_results=False` drops the full
`Result` from every record (the metrics are still copied), which keeps
memory down for big sweeps.  Setting `diagnose_infeasibility=False` in the
base problem's solver settings skips the per-constraint diagnosis and saves
one extra solve per infeasible scenario.  `n_jobs > 1` solves scenarios in
worker processes started with `spawn`; the results are identical to the
serial run and in input order.  Each worker takes about a second to start,
so `n_jobs` pays for itself only when one scenario takes seconds (MIP,
share-of-risk caps, hierarchy).  Classes defined in a notebook cell cannot
be sent to workers; define them in an importable module or use `n_jobs=1`.
Set `OMP_NUM_THREADS` to share cores between workers.

**Data frames.** `pandas.DataFrame(sweep.to_rows())` gives a frame of the
flat rows; pandas is not required by Opoise.

The package does not plot, store or version results.

## Extending Opoise

The engine has no knowledge of where its data comes from or how a file is
written. A project supplies its own sources and formats by implementing one of
the small protocols below; the package only consumes the declarative models
that come out.

### Risk model providers

`opoise.providers.RiskModelProvider` has one method,
`risk_model(asset_ids, as_of) -> FactorRiskModel`, and is matched structurally:
any object with that method is accepted. Return the model for exactly the
requested asset ids.

- Universe ids may not contain whitespace or brackets, because report rows are
  written as `name[id]`; translate the source's identifiers on the way in.
- Give exposures, factor covariance and specific variance in one consistent
  unit, and record the annualisation wherever the model is built. Opoise never
  rescales: a variance in is a variance out.
- `FactorRiskModel` validates the result: a symmetric positive semidefinite
  factor covariance, a specific variance of at least zero and matching shapes.
  Adjust an adapter that fails these checks rather than bypassing them.

### File loaders

A loader has `can_load(path)` and `load(path) -> Problem`, and matches
`opoise.providers.WorkspaceLoader`; `load_workspace` takes the first loader
whose `can_load` returns True, and [Loading a format of your
own](#loading-a-format-of-your-own) shows a complete one. Translating a format
means mapping each element to an engine model (the universe and its grouping
attributes, the risk model, the objective terms and each constraint) and
raising one error that names every element left unmapped, so nothing is
dropped silently.

### Custom constraints and objectives

The registries are open: a project adds a type in its own code, names a
category, and the type then works in a problem, a JSON document and a workspace
file while it is registered. A new built-in category is one module under
`opoise/constraints/` or `opoise/objectives/`; the package imports every
module there in sorted order.

A constraint declares its category first. A built-in one can be reused, for
example `opoise.constraints.holding.CATEGORY`, or a new one declared:

```python
from typing import Literal

from opoise import Category, ConstraintBase, register_category, register_constraint

MY_RISK = register_category(Category("MY_RISK", "Custom risk limits.", "constraint"))


@register_constraint
class BasketCap(ConstraintBase):
    category = MY_RISK
    type: Literal["basket_cap"] = "basket_cap"
    assets: list[str]
    limit: float

    def build(self, ctx):
        import cvxpy as cp
        import numpy as np

        from opoise.rows import Row

        mask = np.zeros(ctx.n)
        for asset_id in self.assets:
            mask[ctx.index[asset_id]] = 1.0
        return Row(constraint=self.name, labels=[self.name], expr=cp.hstack([mask @ ctx.w]),
                   lower=np.array([-np.inf]), upper=np.array([float(self.limit)]))
```

Every subclass declares its type tag in the class body with
`type: Literal[...] = ...`, sets `category` to a registered category of the
same kind, and overrides `build(self, ctx)`; `@register_constraint` accepts the
class or is applied as a decorator, and `register_constraint(MyClass,
replace=True)` replaces a tag. A row carries its labels, an affine expression,
or a convex one with upper bounds only; the compiler reports a malformed or
non-DCP row with the constraint name and its type. Row labels must be unique
across the problem, because the report and the duals are keyed by label; prefix
every label with the constraint name, as the built-in constraints do. A label
that repeats makes compilation fail with an error naming both constraints.

For a type checker, `ConstraintBase` and `ObjectiveBase` declare `type` as a
`str`, so `constraint.type` type-checks on any constraint and each class
narrows it to its own `Literal`. Both bases are also declared frozen, as they
are at run time: a subclass needs no extra keyword, and assigning to a field of
a constraint or an objective term is reported as an error. Both bases are for
subclassing only and are never constructed directly.

An objective term uses `ObjectiveBase` and `@register_objective`. The
compiler minimises the sum of the terms, so every term must build a convex
expression, and a non-convex one is reported with its position and type:

```python
from typing import Literal

from opoise import ObjectiveBase, register_objective
from opoise.objectives import risk as objective_risk


@register_objective
class HalfRisk(ObjectiveBase):
    category = objective_risk.CATEGORY
    type: Literal["half_risk"] = "half_risk"

    def build(self, ctx):
        import cvxpy as cp

        return 0.5 * cp.sum_squares(ctx.risk_parts(ctx.w, "total"))
```

A custom type is a frozen pydantic model like the built-ins, so `extra="forbid"`
and any field validator apply as usual. It is written to a workspace file and
read back while it is registered; loading a file whose tag is not registered
fails with a validation error that lists the registered tags.
`unregister_constraint` and `unregister_objective` remove a type, and a
document naming its tag no longer loads, though instances already built keep
working. Unregistering a built-in type is allowed and has the same effect.

### Custom terms with transaction costs

A project term that reads the cost model sets `requires_transaction_costs =
True` on its class and uses `ctx.transaction_cost()` (a scalar convex
expression, built once and cached per compilation). The context also carries
`ctx.cost_buy` and `ctx.cost_sell` (arrays in universe order, `None` without a
cost model). Validation refuses the term when the problem has no
`transaction_costs`.

```python
from typing import Literal

from opoise import ObjectiveBase, register_objective
from opoise.objectives import cost as objective_cost


@register_objective
class HalfCost(ObjectiveBase):
    category = objective_cost.CATEGORY
    requires_transaction_costs = True
    type: Literal["half_cost"] = "half_cost"

    def build(self, ctx):
        return 0.5 * ctx.transaction_cost()
```

### Holdings, benchmark and cash

- Weights are fractions of NAV and need not sum to one on input; a `Budget`
  constraint fixes the total.
- Explicit cash is an ordinary asset with zero exposures and zero specific
  variance, included in the weights. Implicit cash is the residual weight left
  unmodelled, with the budget sized to match.
- The benchmark is a weight map over the same universe with nonzero predicted
  variance, $b^{\top}\Sigma b > 0$. Predicted beta and active risk are
  undefined against a riskless or empty benchmark, so validation rejects one.

### Solvers

CLARABEL is the default and handles every problem the engine compiles; MOSEK is
optional and needs a licence of your own. [Choosing a
solver](#choosing-a-solver) gives the capability limits of each solver and
explains how options pass through.

