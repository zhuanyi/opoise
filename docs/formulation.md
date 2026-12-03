# Formulation

This page fixes the notation and derives the risk decomposition that every
report uses, then documents each objective term and constraint with its
formula, its convexity class and how it compiles.

## Notation and factor form

A problem invests a universe of $n$ assets. The decision variable is the weight
vector $w \in \mathbb{R}^n$, with weights as fractions of net asset value and
the universe order as the coordinate order. A benchmark is a vector $b$ on the
same universe. Where a term is measured against the benchmark it uses the
**active weights**

$$
x = \begin{cases} w & \text{absolute} \\ w - b & \text{active} \end{cases}
$$

The risk model is an input: exposures $B \in \mathbb{R}^{n \times k}$, a
symmetric positive semidefinite factor covariance $F \in \mathbb{R}^{k \times k}$
and a non-negative specific variance $d \in \mathbb{R}^n$. They define the asset
covariance

$$
\Sigma = B F B^{\top} + \operatorname{diag}(d).
$$

The engine never forms $\Sigma$. With the eigen-factor $L$ such that
$F = L L^{\top}$ (negative eigenvalues clipped to zero), every variance is
written as a squared norm of an affine map:

$$
x^{\top} \Sigma x = \lVert L^{\top} B^{\top} x \rVert_2^2 + \lVert \sqrt{d} \circ x \rVert_2^2
= \lVert \operatorname{parts}(x) \rVert_2^2,
\qquad
\operatorname{parts}(x) = \begin{bmatrix} L^{\top} B^{\top} x \\ \sqrt{d} \circ x \end{bmatrix}.
$$

A **factor group** names a non-empty set of factors of the model, and groups
are disjoint. A **selection** $S$ is the union of the named groups and factor
ids a risk cap lists. With $B_S$ the columns of $B$ in $S$ and $F_{SS}$ the
principal sub-block of $F$ on $S$, the variance of the selection uses its own
square root,

$$
x^{\top} B_S F_{SS} B_S^{\top} x = \lVert L_S^{\top} B_S^{\top} x \rVert_2^2,
\qquad
F_{SS} = L_S L_S^{\top},
$$

where $L_S$ is the eigen-factor of the sub-block. It keeps the covariance
between the selected factors and does not count the covariance between the
selection and the factors outside it, which no slice of $L^{\top} B^{\top}$
can express.

Risk is the standard deviation $\sigma(x) = \sqrt{x^{\top} \Sigma x}$ in the
units of the risk model, so an annual covariance gives an annual volatility.
Predicted beta against the benchmark is

$$
\beta = \frac{\Sigma b}{b^{\top} \Sigma b},
$$

a data vector; the portfolio beta is $\beta^{\top} w$ and the benchmark's own
beta is $1$. The denominator must be positive, which the problem validator
checks at construction.

## Risk decomposition

For $\sigma = \sqrt{x^{\top} \Sigma x} > 0$ the Euler decomposition splits the
total risk into additive contributions; for $\sigma = 0$ every contribution is
reported as $0$. Writing $y = B^{\top} x$ for the portfolio's factor exposures,
the three levels are

$$
\text{asset}_i = \frac{x_i (\Sigma x)_i}{\sigma},
\qquad
\text{factor}_f = \frac{y_f (F y)_f}{\sigma},
\qquad
\text{specific} = \frac{\sum_i d_i x_i^2}{\sigma}.
$$

Each level sums to the total risk. For assets, $\sum_i x_i (\Sigma x)_i = x^{\top} \Sigma x = \sigma^2$, so the sum is
$\sigma$. For factors and the specific part,
$x^{\top} \Sigma x = y^{\top} F y + \sum_i d_i x_i^2$, so the factor contributions plus the
specific contribution also sum to $\sigma$. The Euler contributions add, but
`factor_risk` and `specific_risk` are standard deviations and add in
quadrature, $\sigma^2 = factor\_risk^2 + specific\_risk^2$, not linearly. A
**group** contribution (a sector, a country) is the sum of its assets'
contributions, with assets that do not carry the attribute collected under
`UNASSIGNED`; it is the group's Euler
contribution and sums with the other groups of the same attribute to $\sigma$.

A **factor group** is reported two ways. Its stand-alone risk is
$\sqrt{y_g^{\top} F_{gg} y_g}$, the risk of the group's factors alone with
$y_g$ the portfolio's exposures to them; it is not additive, because a
group measured alone drops the covariance between it and the other factors.
Its Euler contribution is the sum of its factors' `by_factor` values. Groups
are disjoint, so the Euler contributions of the named groups plus the
ungrouped factors' contributions plus the specific contribution sum to
`total_risk`.

Every number is computed in numpy, in factor form, by `FactorRisk.report` in
`opoise.risk`, which `risk_report` (from a problem) and `portfolio_risk_report`
(from a risk model alone) both call; it does not depend on solver internals, so
it analyses any portfolio:

```python
import numpy as np

from opoise import Problem, RiskTerm, predicted_beta, risk_report, synthetic_data

data = synthetic_data()
problem = Problem(universe=data.universe, risk_model=data.risk_model, benchmark=data.benchmark,
                  objective=[RiskTerm(aversion=1.0)])
B, F, d = data.risk_model.arrays()
sigma = B @ F @ B.T + np.diag(d)
w = np.linalg.solve(sigma, np.ones(len(data.universe.assets)))
w = w / w.sum()
report = risk_report(problem, {asset.id: float(value) for asset, value in zip(data.universe.assets, w)})
print(round(sum(report.by_asset.values()) - report.total_risk, 12))
print(round(sum(report.by_factor.values()) + report.specific_contribution - report.total_risk, 12))
print(round(predicted_beta(problem, data.benchmark), 12))
```

The first two lines are zero up to rounding: the contributions add up to the
total risk at every level, and the benchmark's beta is one.

## Risk of any portfolio

With $x = w$ (absolute risk) or $x = w - b$ (active risk against a benchmark
$b$), a selection $S$ of factors (all factors when none is given) and variance
weights $(a, b)$ — from the `weights` argument, or $(1, 1)$ for total, $(1, 0)$
for factor, $(0, 1)$ for specific, as for `RiskCap` — the risk parts are

$$
\operatorname{parts}_{a,b,S}(x) = \begin{bmatrix} \sqrt{a}\, L_S^{\top} B_S^{\top} x \\ \sqrt{b}\, \sqrt{d} \circ x \end{bmatrix}
$$

(a block is omitted when its weight is zero) and the risk is their 2-norm:

$$
\sigma_{a,b,S}(x) = \lVert \operatorname{parts}_{a,b,S}(x) \rVert_2 = \sqrt{a\, x^{\top} B_S F_{SS} B_S^{\top} x + b\, x^{\top} \operatorname{diag}(d)\, x}.
$$

`opoise.risk.FactorRisk.parts` builds the parts for a numpy vector and for a
cvxpy expression from the same arrays, so `portfolio_risk`, `RiskCap`,
`RiskStdTerm`, `RiskTerm`, `GroupRiskCap` and `AlphaUncertaintyTerm(omega="risk")`
share one formula and agree exactly at equal weights.

The report's Euler decomposition uses the quadratic form $y^{\top} F y + \sum d_i x_i^2$
with $y = B^{\top} x$; `portfolio_risk` uses the norm of the parts. With a
positive-semidefinite $F$ the two routes give the same variance; in floating
point they differ by rounding. When $F$ has a slightly negative eigenvalue (the
model accepts down to $-10^{-10} \max(1, \lambda_{\max})$), the norm route
clips it to zero and the quadratic route keeps it; the difference is below
$10^{-10} \lVert y \rVert^2$.

Active risk without a universe: $x$ lives on the assets named in the portfolio
and the benchmark. An asset with zero weight in both contributes nothing to
$x$, so the value equals the evaluation over the full universe.

## Objective

The objective is a sum of convex terms; risk enters as a variance
(`RiskTerm`) or as a standard deviation (`RiskStdTerm`);
minimising it is the whole of a problem's preference. Every term is convex, so
any sum of them stays convex, and the minimisation has no factor of one half.

### Alpha signals

An alpha signal is a per-asset expected return, in fractions, over the risk
model's horizon (an annual covariance needs annual alphas). The signal is
declarative: the engine reads it, never estimates it. Units and horizon must
match the risk model; the engine cannot check this, so document the choice.
Reward terms enter the objective negated (the objective is minimised), so
`AlphaTerm.scale` converts units (12 for monthly alphas with an annual model)
or sets the signal's weight against risk.

### `RiskTerm`

Fields: `type` (constant "risk"), `measure` ("total", "factor" or "specific"),
`active`, `aversion` (strictly positive). With $x_t = w$ or $x_t = w - b$ when
`active`, and $\operatorname{parts}_t$ keeping the factor block, the specific
block or both according to `measure`:

$$
\min_w \sum_t a_t \lVert \operatorname{parts}_t(x_t) \rVert_2^2
= \sum_t a_t \, x_t^{\top} \Sigma_t x_t
$$

Convexity: convex QP. Each term is a positive multiple of a squared affine map,
so it is QP-representable, and OSQP is allowed as long as no cone row and no cone objective term is
present.

A term compiles to `aversion * cp.sum_squares(risk_parts(x, measure))`; the
measure picks the block, so `total` is the factor block and the specific block
stacked, and the sum of a `factor` term and a `specific` term with the same
aversion equals one `total` term. A weighted factor and specific objective is
those two terms with their own aversions,
`a * RiskTerm(measure="factor") + b * RiskTerm(measure="specific")`; no
factor selection is offered on `RiskTerm`; `RiskStdTerm` offers `factors` and
`weights`. For risk as a standard deviation use `RiskStdTerm`; `factors` and
`weights` are not offered on `RiskTerm` because two terms already weight
factor and specific variance.

### `RiskStdTerm`

Fields: `type` (constant `"risk_std"`), `measure` (`"total"`, `"factor"` or
`"specific"`), `active`, `aversion` (strictly positive), `factors` (optional
list of group names or factor ids), `weights` (optional dict with keys
`"factor"` and `"specific"`). The objective adds:

$$
k \sqrt{a \lVert L_S^{\top} B_S^{\top} x \rVert_2^2 + b \lVert \sqrt{d} \circ x \rVert_2^2}
$$

with $(a, b, S)$ as for `RiskCap`: without `factors` and `weights`,
`measure` gives $(1, 1)$ (`"total"`), $(1, 0)$ (`"factor"`) or $(0, 1)$
(`"specific"`) over every factor; `factors` alone defaults `measure` to
`"factor"` and gives $(1, 0)$ over the selection; `factors` with
`measure="total"` gives $(1, 1)$ over the selection; `weights` gives
$(w_f, w_s)$ and requires `measure="total"`.

Convexity: second-order cone; a norm of an affine map, convex; OSQP cannot
solve it (use Clarabel, SCS or MOSEK).

With a budget only, minimising $k\,\sigma(w)$ gives the minimum-variance
portfolio $w = \Sigma^{-1} 1 / 1^{\top} \Sigma^{-1} 1$ for every $k > 0$.

Where $\sigma_M(x^*) > 0$ the term is differentiable with gradient
$k M x / \sigma_M$, so $x^*$ also solves the problem with a `RiskTerm`-style
variance aversion $\gamma^* = k / (2 \sigma_M(x^*))$ — which depends on the
optimum, so no single variance term reproduces it.

With a budget only and $M$ positive definite (any `weights` with both entries
positive, `measure="specific"`, or `measure="total"` with `factors` unset),
$-\alpha'w + k \sigma_M(w)$ is bounded iff $k \geq \tau = \sqrt{\alpha' P \alpha}$,
$P = M^{-1} - M^{-1} 1 1' M^{-1} / 1' M^{-1} 1$; below $\tau$ the status is
`unbounded`. When $M$ is singular (a factor measure, a factor sub-block
without a specific part) there is a zero-risk direction with nonzero alpha,
so the problem is unbounded for every $k$ unless other rows bound the null
space of $M$.

At $\sigma_M(x) = 0$ (e.g. $w = b$ feasible) the term is not differentiable;
the cone solvers handle it and the duals there are one subgradient.

With `measure="total"` and no `factors`/`weights`, the term equals
`AlphaUncertaintyTerm(kappa=k, omega="risk")` with anchor `"none"` (or
`"benchmark"` when `active`); both compile to the same cone.

Units of `aversion`: objective units per unit of risk (`RiskTerm.aversion` is
per unit of variance).

### `AlphaTerm`

Fields: `type` (constant "alpha"), `scale` (strictly positive, default 1.0),
`active`. With $x = w$ or $x = w - b$ when `active`, and $s = \mathrm{scale} \cdot \alpha$ the scaled signal:

$$
-\,s^\top x
$$

Convexity: affine (LP); with a risk term a QP. With `RiskTerm(aversion=λ)` and
no constraints, the closed form is $w^\star = \Sigma^{-1}s/(2\lambda)$; with a
budget $1^\top w = 1$ the solution is $(2\lambda\Sigma)^{-1}(s + \nu 1)$ with
$\nu = (1 - 1^\top(2\lambda\Sigma)^{-1}s)/(1^\top(2\lambda\Sigma)^{-1}1)$. `active=True`
changes the objective by the constant $s^\top b$ only. An `AlphaTerm` alone with
no risk term and no bounds is unbounded (a status, not an error).

### `EpoTerm`

Fields: `type` (constant "epo"), `aversion` (strictly positive), `shrinkage`
(in $[0, 1]$), `anchor` (one of "none", "benchmark", "initial"; default "none"),
`scale` (strictly positive, default 1.0). Enhanced portfolio optimisation
objective from Pedersen, Babu & Levine (2021): shrinks all correlations toward
zero by $\theta$ and optionally pulls the portfolio toward an anchor $a$.
Here $\theta$ is PBL's EPO shrinkage $w$ toward a diagonal correlation matrix
(typical values 0.5–0.9; PBL report ~0.75 as typical); it is not a
Ledoit–Wolf covariance shrinkage intensity (usually 0.05–0.3). Let
$\lambda$ be `aversion`, $\theta$ be `shrinkage`, $s = \mathrm{scale} \cdot \alpha$
the scaled signal, $V = \mathrm{diag}(\Sigma)$, and $\Sigma_\theta = (1-\theta)\Sigma + \theta V$
the shrunk covariance.

With `anchor="none"` (the paper's Eq. 20):

$$
\lambda\, w^\top \Sigma_\theta\, w - s^\top w
$$

With `anchor="benchmark"` or `anchor="initial"` (the paper's Eq. 18 with $\Lambda = \lambda V$):

$$
(1-\theta)(\lambda\, w^\top \Sigma\, w - s^\top w) + \theta\lambda\, (w - a)^\top V\, (w - a)
$$

Convexity: convex QP for every $\theta \in [0, 1]$; OSQP accepted. Limits:
$\theta = 0$ is MVO (`EpoTerm` with `anchor="none"` equals `AlphaTerm` + `RiskTerm`);
$\theta = 1$ with an anchor is $w = a$; $\theta = 1$ with `anchor="none"` is the
signal-weighted portfolio $w_i = s_i/(2\lambda V_i)$. Under constraints there is
no closed form; the term is minimised subject to them. The risk model's $\Sigma$
is unchanged: risk caps, `RiskTerm`s, risk reports and duals use $\Sigma$, never
$\Sigma_\theta$. The objective is constructed so that Eq. 18 and Eq. 20 are its unconstrained
minimisers (verified by matching gradients). Opoise implements PBL Eq. 18 / Eq. 20
with fixed aversion $\lambda$ ($\gamma = 2\lambda$); the endogenous-$\gamma$
variant (PBL Eq. 21–22) is not implemented. The general unconstrained solutions
(Pedersen, Babu & Levine, "Enhanced Portfolio Optimization", *Financial
Analysts Journal*, Eq. 18 and 20) are:

$$
w^\star = \Sigma_\theta^{-1}\left[\frac{(1-\theta)\,s}{2\lambda} + \theta\, V\, a\right]
\qquad\text{(Eq. 18, anchored)},
$$

$$
w^\star = \frac{1}{2\lambda}\,\Sigma_\theta^{-1}\,s
\qquad\text{(Eq. 20, anchor "none")}.
$$

### `AlphaUncertaintyTerm`

Fields: `type` (constant "alpha_uncertainty"), `kappa` (strictly positive),
`omega` (one of "diagonal", "signal", "risk"; default "diagonal"), `anchor` (one
of "none", "benchmark", "initial"; default "none"). Robust alpha: worst-case
alpha over an ellipsoidal uncertainty set (Goldfarb & Iyengar, 2003;
Ceria & Stubbs, 2006, who default to $\Omega = \Sigma$). Let $\kappa$ be `kappa`,
$a$ the anchor, and $\Omega$ the uncertainty shape. The uncertainty set is
$U = \{\mu : \|\Omega^{-1/2}(\mu - s)\|_2 \leq \kappa\}$. The worst-case expected
active return of $w$ against the anchor is

$$
\min_{\mu \in U} \mu^\top(w - a) = s^\top(w - a) - \kappa\,\|\Omega^{1/2}(w - a)\|_2.
$$

Minimising the negative of it plus risk gives `AlphaTerm` + `RiskTerm` +
`AlphaUncertaintyTerm`, where the last is $\kappa\,\|\Omega^{1/2}(w - a)\|_2$.
With `omega="risk"` it is the same cone as `RiskStdTerm` and needs an alpha
signal.

How $\Omega$ is supplied (`omega`):

| `omega` | $\Omega$ | $\Omega^{1/2}x$ built as | Meaning of $\kappa$ |
|---|---|---|---|
| "signal" | $\mathrm{diag}(\sigma_\alpha^2)$ from `AlphaSignal.uncertainty` | $\sigma_\alpha \circ x$ | Number of standard deviations of the estimate (typical $\kappa \approx 1$–3) |
| "diagonal" | $V = \mathrm{diag}(\Sigma)$ | $\sqrt{V} \circ x$ | Alpha noise per unit of asset volatility ($\kappa$ in alpha-return units) |
| "risk" | $\Sigma$ | $\mathrm{risk\_parts}(x, \mathrm{"total"})$ | A Sharpe-ratio haircut (cuts the IR by exactly $\kappa$) |

Convexity: second-order cone; OSQP cannot solve it (use Clarabel, SCS or MOSEK).

### EPO and robust alpha compared

With `omega="diagonal"`, the robust minimiser $w^\star$ (if $w^\star \neq a$)
satisfies the KKT conditions of $\lambda w^\top\Sigma w - s^\top w + (\rho/2)\|\sqrt{V} \circ (w - a)\|_2^2$
with $\rho = \kappa/\|\sqrt{V} \circ (w^\star - a)\|$, and that objective is
`EpoTerm`$(\lambda, \theta^\star, a)$ divided by $1 - \theta^\star$ with
$\theta^\star = \rho/(\rho + 2\lambda)$. The two are the same family of portfolios
with different parameterisations. Differences: $\theta^\star$ is implicit (known
only after solving); the robust term has a **dead zone** (unconstrained,
$w^\star = a$ exactly when $\kappa \geq \|V^{-1/2}(s - 2\lambda\Sigma a)\|$),
whereas EPO reaches the anchor only at $\theta = 1$.

When to use which: EPO when one tuning parameter is wanted, the problem should
stay a QP (OSQP, speed) and the signal has no per-asset error estimates; robust
with `omega="signal"` when per-asset uncertainties exist and should down-weight
unreliable alphas individually; `omega="diagonal"` reproduces EPO's portfolios
with a confidence-radius parameter and a dead zone; `omega="risk"` is a
volatility penalty. Combining `EpoTerm` and `AlphaUncertaintyTerm` is allowed
but double-shrinks.

## Constraints

Every constraint is compiled to one row per element: equalities where both
bounds coincide, inequalities elsewhere, each emitted as a single vector
constraint. Rows are reported back with their value, bounds, slack and binding
flag.

### `Budget`

Fields: `total` (default 1.0).

$$
\mathbf{1}^{\top} w = T
$$

Convexity: affine equality, so the row is an LP constraint and any solver in
the settings accepts it.

It compiles to one scalar equality on the sum of the weights; `total=0` gives a
dollar-neutral problem.

### `AssetBounds`

Fields: `lower`, `upper`, `per_asset` (a map from asset id to `Bounds`),
`active`.

$$
l_i \le x_i \le u_i, \qquad x = w \ \text{or} \ x = w - b,
$$

with a `per_asset` entry replacing both default sides for that asset.

Convexity: affine, so an LP constraint. Each side is a separate inequality;
a missing default and no override leaves that asset out of the row, so only
bounded assets appear in the report.

It compiles to one vector row over the assets that have at least one finite
bound after the overrides, in universe order, labelled `name[asset]`.

### `TradeBounds`

Fields: `lower`, `upper`, `per_asset` (a map from asset id to `Bounds`).

$$
l_i \le w_i - w_{0,i} \le u_i,
$$

with a `per_asset` entry replacing both default sides for that asset.

Convexity: affine, so an LP constraint. Each side is a separate inequality;
a missing default and no override leaves that asset out of the row, so only
bounded assets appear in the report. The row compares the trade against the
initial holdings, so no benchmark is involved.

It compiles to one vector row over the assets that have at least one finite
bound after the overrides, in universe order, labelled `name[asset]`.

### `Turnover`

Fields: `limit` (at least 0).

$$
\lVert w - w_0 \rVert_1 \le \tau
$$

with $w_0$ the initial holdings (missing assets are 0) and $\tau$ the limit.
Turnover is **two-way**: one-way turnover is half of $\lVert w - w_0 \rVert_1$.

Convexity: convex, LP. An L1 norm is not affine, but its epigraph is
($t_i \ge \pm(w_i - w_{0,i})$, $\sum_i t_i \le \tau$), which the solver builds
from the row.

It compiles to one convex scalar row, `cp.norm1(w - w0)`, bounded above by
`limit`; the reported value is the two-way turnover actually taken.

### `GroupBounds`

Fields: `attribute`, `bounds` (a map from label to `Bounds`), `active`.

$$
l_g \le m_g^{\top} x \le u_g
$$

with $m_g$ the 0/1 mask of the assets carrying label $g$ of the attribute.

Convexity: affine, LP. The masks are data, so each element is a fixed linear
functional of the weights; nothing about the group is estimated.

It compiles to one affine vector row, the stacked group masks applied to the
weights or active weights, one element per label in `bounds` order, labelled
`name[label]`; an asset without the attribute belongs to no group and, in the
risk report, to `UNASSIGNED`.

### `GroupRiskCap`

Fields: `attribute`, `caps` (per label, strictly positive), `measure`,
`active`.

$$
\lVert \operatorname{parts}_t(m_g \circ x) \rVert_2 \le c_g
$$

Convexity: second-order cone, convex. It caps the **stand-alone** risk of the
group sub-portfolio: the group's own covariance, with every other asset
weighted zero. It ignores the group's covariance with the rest of the
portfolio, so it is not the group's contribution to the portfolio's total
risk.

It compiles to one convex vector row whose elements are
`cp.norm(risk_parts(mask * x, measure), 2)`, one per label in `caps` order and
labelled `name[label]`. A problem containing one is not a QP, so OSQP refuses
it.

### `RiskCap`

Fields: `measure`, `active`, `limit` (strictly positive), `factors`, `weights`.

$$
\sqrt{a \, \lVert L_S^{\top} B_S^{\top} x \rVert_2^2 + b \, \lVert \sqrt{d} \circ x \rVert_2^2} \le c,
$$

where $S$ is the factor selection, every factor when `factors` is not given,
and $a, b \ge 0$ are weights on variance:

| Fields | $S$ | $(a, b)$ |
|---|---|---|
| neither `factors` nor `weights` | every factor | $(1, 1)$ for `total`, $(1, 0)$ for `factor`, $(0, 1)$ for `specific` |
| `factors` and `measure="total"` | the selection | $(1, 1)$ |
| `factors` and no `measure` | the selection | $(1, 0)$, because `measure` defaults to `factor` |
| `weights` | every factor, or the selection when `factors` is also given | `weights["factor"]`, `weights["specific"]` |

`factors` lists group names or factor ids of the risk model, and no factor may
appear twice. The covariance of the selection is its principal sub-block
$F_{SS}$, so a sub-block cap counts the covariance between the selected
factors and does not count the covariance between them and the factors
outside the selection; it is not a slice of the total factor risk. `weights`
are on variance, the convention of `RiskTerm.aversion`, so
`{"factor": 1, "specific": 0.25}` counts the specific risk at half its
standard deviation, and a weighted cap uses `measure="total"`. With
`active=True` the cap is a tracking-error cap on $w - b$.

Convexity: second-order cone, convex, and an upper bound only. The left side is
the 2-norm of the stacked blocks $\sqrt{a} L_S^{\top} B_S^{\top} x$ and
$\sqrt{b} \sqrt{d} \circ x$, and $a, b \ge 0$ keep it a norm. A floor, or an
inequality (a tracking-error target), is reverse-convex and is not offered.

The equivalences follow: `weights={"factor": 1, "specific": 1}` is
`measure="total"`, `weights={"factor": 1, "specific": 0}` is
`measure="factor"`, and naming every factor in `factors` is `measure="factor"`.

It compiles to one convex scalar row, `cp.norm(risk_parts(x, measure), 2)`
without the new fields and otherwise
`cp.norm(cp.hstack([sqrt(a) * factor_parts(x, factors), sqrt(b) * sqrt(d) * x]), 2)`,
bounded above by `limit`; a problem containing one is not a QP, so OSQP refuses
it and `solve` raises `SolverCapabilityError`.

### `BetaBounds`

Fields: `lower`, `upper`.

$$
l \le \beta^{\top} w \le u,
\qquad
\beta = \frac{\Sigma b}{b^{\top} \Sigma b}
$$

Convexity: affine, LP. The predicted beta of each asset is data, computed once
from the benchmark, so the portfolio beta is a fixed linear functional of the
weights. It uses the absolute weights $w$, never the active weights.

It compiles to one affine scalar row; the problem validator requires a
benchmark with positive predicted variance, so the constraint always has its
$\beta$. Its value in the report is the portfolio beta.

### `FactorExposureBounds`

Fields: `bounds` (a map from factor id to `Bounds`), `active`.

$$
l_f \le (B^{\top} x)_f \le u_f
$$

Convexity: affine, LP. One column of the exposure matrix is fixed data, so each
element is a linear functional of the weights or active weights.

It compiles to one affine vector row over the requested factor columns of $B$,
in `bounds` order, labelled `name[factor]`; a factor id the risk model does
not have fails problem validation.

### `LinearBounds`

Fields: `coefficients` (a map from asset id to a coefficient), `lower`,
`upper`.

$$
l \le a^{\top} w \le u
$$

Convexity: affine, LP. It uses the absolute weights $w$; the coefficient vector
$a$ is data with 0 for every asset not named.

It compiles to one affine scalar row: the coefficients placed in universe
order and applied to the weights. It is the general form of a single
hand-made exposure, a funding split or a cap on one basket.

### `GroupRiskShareCap`

Fields: `attribute`, `caps` (per label, strictly positive), `active`.

$$
s_g(x) = \frac{x_g^{\top} \Sigma x}{x^{\top} \Sigma x} \le c_g,
\qquad x_g = m_g \circ x, \qquad x = w \text{ or } w - b
$$

Convexity: **non-convex**. With $P_g = \operatorname{diag}(m_g)$ the
constraint is $q_g(x) = x^{\top}\left(\tfrac{1}{2}(P_g\Sigma + \Sigma P_g) -
c_g\Sigma\right) x \le 0$, an indefinite quadratic form, so cvxpy rejects it
as not DCP and it goes through a sequential convex approximation instead.

The quantity $s_g$ is the group's Euler contribution of the risk decomposition
divided by the total risk, so over every label of the attribute (assets without
it under `UNASSIGNED`) the shares sum to 1 whenever $x^{\top}\Sigma x > 0$. A
share is not bounded to $[0, 1]$: offsetting positions can push one label above
1 and another below 0, which is why a cap only has to be positive. When the
portfolio has zero risk the share is undefined; it is reported as 0 and the
constraint counts as satisfied. Capping every label with caps that sum to less
than 1 can only be met at $x = 0$.

**The convex-concave step.** Write $\lVert u \rVert_\Sigma^2 = u^{\top}\Sigma u$
and $h = (I - P_g)x$. Polarisation gives

$$
x_g^{\top}\Sigma x = \tfrac{1}{4}\lVert (I + P_g)x \rVert_\Sigma^2 -
\tfrac{1}{4}\lVert h \rVert_\Sigma^2 ,
$$

so $q_g$ is a convex term minus a convex term:

$$
q_g(x) = \tfrac{1}{4}\lVert (I + P_g)x \rVert_\Sigma^2 -
\left[ \tfrac{1}{4}\lVert h \rVert_\Sigma^2 + c_g \lVert x \rVert_\Sigma^2 \right].
$$

Each $\lVert \cdot \rVert_\Sigma^2$ lies above its tangent at the previous
iterate $x_k$, so replacing the bracket by its tangent gives a convex
quadratic that dominates $q_g$, with equality at $x = x_k$:

$$
\tilde{q}_g(x; x_k) = \tfrac{1}{4}\lVert (I + P_g)x \rVert_\Sigma^2 +
\gamma_k + \nabla_k^{\top}(x - x_k),
\qquad \gamma_k = -\tfrac{1}{4} h_k^{\top}\Sigma h_k - c_g x_k^{\top}\Sigma x_k ,
$$

$$
\nabla_k = -\tfrac{1}{2}(I - P_g)\Sigma h_k - 2 c_g \Sigma x_k ,
\qquad h_k = (I - P_g)x_k .
$$

Three properties follow, and the tests pin all three: $\{\tilde{q}_g \le 0\}
\subset \{q_g \le 0\}$, an inner approximation, so every iterate satisfies
the true caps within solver tolerance (subproblems that return status
`optimal_inaccurate` are accepted, so a cap can be missed by an amount of the
order of the solver tolerance); from the second iteration on the previous
iterate is feasible for the new subproblem, so the objective does not increase
within solver tolerance; and, under a constraint qualification such as LICQ, a
fixed point is a KKT point of the non-convex problem (Lipp and Boyd 2016,
"Variations and extension of the convex-concave procedure", *Optimization and
Engineering* 17). The qualification is not automatic here: the gradient
$\nabla q_g = (P_g\Sigma + \Sigma P_g - 2 c_g \Sigma)x$ can vanish at a
nonzero portfolio, so the guarantee can fail exactly where a cap binds. The
result is then a local solution with a `converged` flag, not a certified
optimum, and the convergence test (largest weight change below `sca_tol`, an
absolute tolerance) is a stopping rule, not a proof of the KKT conditions. It
is a local method: the answer depends on the starting point and is not
guaranteed to be the global optimum.

It compiles to one convex vector row per cap set: the tangent above evaluated
at the previous iterate, bounded above by 0, labelled `name[label]`. The
compiler needs that linearisation point, so `compile_problem` takes
`w_ref` and a direct call without one fails; `solve` runs the iteration,
starting from the problem without the share caps, up to
`SolverSettings.sca_max_iterations` and stopping when no weight moves by more
than `sca_tol`. The first subproblem can report a non-optimal status even when
the non-convex problem is feasible, because the inner approximation at the
starting point can be too tight, so that status is not a proof of
infeasibility. The reported row value and `result.sca.shares` are the true
shares of the final weights, never the approximation. Every subproblem has a
convex quadratic constraint and is not a QP, so OSQP refuses the problem.

## Transaction costs

A trade is $t = w - w_0$, the change from the initial holdings. Costs are
fractions of NAV, one-off: a linear cost of 0.001 (10 bp) on a trade of 0.05
of NAV costs 0.00005 of NAV. Alpha and risk are per horizon; the cost is paid
once. `TransactionCostTerm.scale` amortises: for an annual alpha and an
expected holding period of $h$ horizons, $\mathrm{scale} = 1/h$ (Grinold &
Kahn 1999, ch. 14). Default 1.0 charges the full cost against one horizon.

The per-asset cost is

$$
\mathrm{cost}_i(t_i) = b_i\,t_i^+ + s_i\,t_i^- + k_i\,|t_i|^p + C_i(|t_i|)
$$

with $b_i$ the buy cost, $s_i$ the sell cost, $k_i$ the impact coefficient
and $p$ the impact power (1.5 or 2.0, dimensionless); $b_i$, $s_i$ and $k_i$
are fractions of NAV. $C_i(|t_i|)$ is the piecewise-linear curve cost
(see [Piecewise-linear cost curves](#piecewise-linear-cost-curves)). Typical values
for $b_i$ and $s_i$ are 0.0002-0.003 for liquid equities (half-spread +
commission + fees). The impact coefficient $k_i$ is typically 0.07 for
$\sigma = 2\%/\text{day}$, ADV \$50m, $\eta = 0.8$, NAV \$1bn (from
`square_root_impact`). The total cost is $\sum_i \mathrm{cost}_i(t_i)$.

With linear costs the KKT conditions of
$\min -\alpha^\top w + \lambda\,w^\top\Sigma\,w + \sum_i \mathrm{cost}_i(w_i - w_{0i})$
are $g_i = b_i$ if $t_i > 0$, $g_i = -s_i$ if $t_i < 0$, and
$-s_i \le g_i \le b_i$ if $t_i = 0$, where $g = \alpha - 2\lambda\Sigma w$
(Grinold & Kahn 1999, Eq. 14.8): an asset is traded only when its marginal
value of trading exceeds its cost. One asset, no constraints: buy to
$(\alpha - b)/(2\lambda\sigma^2)$ if $\alpha - 2\lambda\sigma^2 w_0 > b$, sell
to $(\alpha + s)/(2\lambda\sigma^2)$ if $< -s$, else hold $w_0$. The band
produces exact zeros, unlike any smooth penalty.

### Market impact

The square-root law (Grinold & Kahn 1999, Eq. 16.4) states that the dollar
cost of trading $Q$ currency units is $\eta\,\sigma\,\sqrt{Q/\mathit{ADV}}\,Q$,
so "the total cost grows as the 3/2 power of the trade". With $t = Q/V$ ($V$
the portfolio value) the NAV-fraction cost is $k\,|t|^{3/2}$, where
$k = \eta\,\sigma\,\sqrt{V/\mathit{ADV}}$ ($\sigma$ daily volatility as a
fraction, $\mathit{ADV}$ and $V$ in the same currency). `square_root_impact`
computes $k$ from $\sigma$, $\mathit{ADV}$, $V$ and $\eta$; $\eta \approx 1$
is Grinold & Kahn's rule of thumb "it costs roughly one day's volatility to
trade one day's volume".

With $p = 3/2$ the impact term $k\,|t|^{3/2}$ is a 3-D power cone
$(x, y, z): x^{2/3} y^{1/3} \ge |z|$ after cvxpy's canonicalisation
(`approx=False`), so the problem is a cone program; OSQP cannot solve it
(use Clarabel, SCS or MOSEK). With $p = 2$ the impact is quadratic, so the
term is a QP (OSQP accepts it) but a capped quadratic impact is a cone row
(OSQP refuses it).

### Piecewise-linear cost curves

A convex curve with breakpoints $0 = s_0 < s_1 < \ldots$ and non-decreasing
marginals $m_0 \le m_1 \le \ldots$ is

$$
C(u) = m_0\,u + \sum_{j\ge 1} (m_j - m_{j-1})\,(u - s_j)^+
$$

(hinge form, each coefficient $\ge 0$, so convex in $u$ and, composed with
$u = |t|$, convex in $t$). Grinold & Kahn (1999, ch. 16) suggests
approximating the square-root law by a piecewise-linear curve in the region
of expected trade sizes, which keeps the problem a QP.

A non-convex curve is accepted and replaced by its lower convex envelope
$\hat{C} = \sup\{\text{convex } g \le C \text{ on } [0, \infty)\}$ for the
solve. The envelope is again piecewise linear with vertices among the
breakpoints and final slope $m_{\text{last}}$. The model keeps the curve as
given so dumps round-trip; `CostReport.convexified` lists the assets whose
curve was replaced, and `envelope_gap` quantifies the distortion at the
reported trades ($\ge 0$, None when nothing was convexified).

### Choosing a cost model

- **Linear** (`buy`/`sell`): spread and commission. LP-compatible.
- **Curve** (`curve`): a fitted piecewise-linear cost curve. Keeps the
  problem a QP when convex. Use when you have a fitted curve or want to
  approximate a non-linear cost.
- **3/2 impact** (`impact` with `impact_power=1.5`): the square-root law.
  Cone program; use when the square-root law is the cost model.
- **Quadratic impact** (`impact` with `impact_power=2.0`): QP approximation
  of the square-root law. Use when you need a QP.

### `TransactionCostTerm`

Fields: `scale` (greater than 0, default 1.0).

$$
\mathrm{scale}\cdot\sum_i \big(b_i\,t_i^+ + s_i\,t_i^- + k_i\,|t_i|^p + C_i(|t_i|)\big)
$$

Convexity: convex piecewise linear (LP epigraph) for linear costs; with
a convex curve the term is LP/QP-compatible; with $p = 2$ the term is a QP
(OSQP accepts it) but a capped quadratic impact is a cone row (OSQP refuses
it); with $p = 3/2$ a cone term; OSQP cannot solve it (use Clarabel, SCS or
MOSEK).

### `TransactionCostCap`

Fields: `limit` (at least 0).

$$
\sum_i \mathrm{cost}_i(t_i) \le L
$$

Convexity: convex; an LP row for linear and curve costs, a cone row with
market impact.

The dual of a binding cap is the sensitivity of the objective to the limit
($\partial f^*/\partial L$, $\le 0$ when binding). With buy = sell = 1 the cap
is equivalent to a `Turnover` constraint with the same limit.

## Discrete constraints

A problem with a discrete constraint (`Cardinality`) is mixed-integer:
it needs binary or integer variables. Such a problem is solved by a
mixed-integer solver (SCIP, through the optional extra `opoise[mip]`),
then polished: the discrete choices the solver made are fixed and the
remaining convex problem is re-solved by the continuous solver, which
returns accurate weights and conditional duals.

The big-M that links the binary indicators to the weights comes from the
problem's own hard `AssetBounds` and `TradeBounds`; validation refuses a
discrete constraint without finite bounds on every asset it covers.

### `Cardinality`

$$ L \le \#\{ i \notin E : w_i \ne 0 \} \le U $$

Convexity: not convex; binary indicators with big-M rows from the weight
bounds; solved by a mixed-integer solver. A lower count $L > 0$ needs a
`MinHolding` constraint covering every counted asset: without a minimum,
a name at weight 0 could be counted as held.

### `MinHolding`

$$ w_i = 0 \text{ or } |w_i| \ge m_i $$

Semicontinuous weights: every covered weight is either zero or at least
$m_i$ in absolute value. Convexity: not convex; the feasible set is a
union of boxes; binary indicators with big-M rows from the weight bounds;
solved by a mixed-integer solver.

### `GroupCardinality`

$$ L_g \le \#\{ i \in G_g : w_i \ne 0 \} \le U_g \qquad \text{for each group } g $$

Count constraints per attribute group (e.g. "at most 3 names per sector").
Assets without the attribute are not counted. Convexity: not convex; binary
indicators with big-M rows; solved by a mixed-integer solver. A lower count
above 0 needs a `MinHolding` covering every counted asset.

### `MinTradeSize`

$$ t_i = 0 \text{ or } |t_i| \ge s_i \qquad \text{where } t = w - w_0 $$

Every covered trade is either zero or at least $s_i$ in absolute value.
Convexity: not convex; binary indicators on the trade with big-M rows
from the weight bounds; solved by a mixed-integer solver.

### `TradeCount`

$$ \#\{ i : w_i - w_{0,i} \ne 0 \} \le K $$

At most $K$ assets traded. Convexity: not convex; binary indicators on
the trade with big-M rows; solved by a mixed-integer solver.

### `RoundLots`

$$ t_i = \ell_i \, k_i, \quad k_i \in \mathbb{Z} \qquad \text{(held assets)} $$

Every lotted trade is a whole number of lots $\ell_i$ (lot = shares per lot
$\times$ price / NAV; `lot_size` converts adapter inputs). With
`allow_close=True` a position may also be closed in full whatever its size
(odd-lot liquidation): $t_i = \ell_i k_i + r_i$ with $|r_i| \le \ell_i(1 - h_i)$,
so the residual is free only when the asset is closed ($h_i = 0 \Rightarrow w_i = 0$).
The tight big-M $= \ell_i$ (not the bound width): when $h_i = 0$ the $k$
box contains a $k$ with $|t_i - \ell_i k| < \ell_i$; when $h_i = 1$ the
residual is forced to 0.
Convexity: not convex; integer variables with big-M rows from the weight
bounds; solved by a mixed-integer solver.

### Mixed-integer solves

The mixed-integer solver returns a pattern (which names are held, which
are traded); the continuous solver then re-solves the problem with that
pattern fixed, giving accurate weights and duals conditional on the
pattern. The reported gap is computed from the polished objective.

### Relax-and-fix heuristic

When SCIP is not available or the problem is very large, the heuristic
method (`MipSettings(method="heuristic")`) solves the problem without
the discrete constraints (the relaxation), then iteratively fixes assets
that violate the discrete rules and re-solves. Pass 0 solves the
relaxation; its optimum is a valid lower bound. Each pass derives fixes
from the current weights (per group first, then overall): a held weight
below its minimum is fixed at zero; beyond the $K$ largest counted held
names are fixed at zero; a trade below its minimum is fixed at $w_0$;
beyond the $K$ largest trades are fixed at $w_0$. Assets in
`Cardinality.exclude` are never fixed by a count rule. An asset already
fixed in a previous pass is never re-fixed (the first pin wins). The
fixes accumulate; the method stops when a pass adds no fix (`converged`)
or after `max_iter` fix passes (`max_iter`, status `optimal_inaccurate`).
If the fixed assets alone exceed a cap, or a pass derives no new fix
while a hard discrete row is still violated, the method ends with status
`error` and the message "relax-and-fix reached an infeasible pattern
after pass \<k\>; use method='exact'". For `MinTradeSize` alone this is
exactly the post-trade "resolve" filter. The heuristic never handles
lower name counts or round lots (a fix can only remove, not add, names;
lot rounding breaks budgets) and refuses them with `SolverCapabilityError`.
The heuristic always ends on a continuous solve with the pattern fixed,
so `polish` is ignored and `MipReport.polished` is True.

## Soft constraints and priorities

### Soft constraints

A constraint with a `soft` specification may be violated, at a price. Every
element $i$ of its row with a finite lower bound $l_i$ gets a slack
$s^{-}_i \ge 0$, and every element with a finite upper bound $u_i$ gets a slack
$s^{+}_i \ge 0$ (an element with both bounds, an equality included, gets both):

$$
e_i(w) \ge l_i - s^{-}_i, \qquad e_i(w) \le u_i + s^{+}_i .
$$

With $\rho$ the `penalty` and $\sigma$ the `scale` of the specification, the
slacks cost

$$
\text{L1: } P = \frac{\rho}{\sigma} \sum_i \left( s^{-}_i + s^{+}_i \right),
\qquad
\text{L2: } P = \frac{\rho}{\sigma^{2}} \sum_i \left( (s^{-}_i)^{2} + (s^{+}_i)^{2} \right),
$$

and the problem minimises the objective $f(w)$ plus the penalties of all soft
rows, subject to the hard rows. For $\rho > 0$ the optimal slack is the
violation of the element, $\max(0, l_i - e_i, e_i - u_i)$, so the penalty
reported for a row is the sum of its elements' penalties: $\rho\,v/\sigma$ for
L1 and $\rho\,(v/\sigma)^{2}$ for L2, with $v$ the violation. The penalty is
summed over every label of a vector row, so a soft per-asset bound pays once per
violated asset. `objective_value` is the value of this penalised problem: the
risk terms plus `diagnostics.penalty`.

`scale` is the violation that counts as one unit, in the unit of the quantity
the row bounds, so two soft constraints with the same `penalty` trade one unit of
their own violation at the same cost:

| Constraint | Violation unit |
|---|---|
| `Budget`, `AssetBounds`, `TradeBounds`, `GroupBounds` | weight, a fraction of NAV, per label |
| `LinearBounds` | units of $a^{\top} w$ |
| `Turnover` | two-way turnover, a fraction of NAV |
| `GroupRiskCap` | risk (standard deviation), not variance |
| `RiskCap` | risk (standard deviation) of the capped measure: the selected factors, or the weighted risk |
| `BetaBounds` | beta |
| `FactorExposureBounds` | factor exposure |
| a registered type | the unit of the row's expression |

The L1 penalty is exact: when the hard problem is feasible and $\rho/\sigma$ is
larger than the absolute dual of every label of the row in the hard solution, the
soft solution equals the hard one. Below that threshold the constraint relaxes
until the marginal objective gain equals $\rho/\sigma$, and the row's `dual` then
has the absolute value $\rho/\sigma$. The L2 penalty never reaches the hard
solution exactly: the violation is about $|\lambda|\,\sigma^{2}/(2\rho)$ for a
multiplier $\lambda$ and shrinks as the penalty grows. So the working rule is to
solve the problem hard, read the `dual` of the row, and set `penalty` above
$|\text{dual}| \cdot \sigma$ for a nearly hard row or below it to allow a partial
relaxation. A `penalty` of zero is allowed and means monitor only: the row is
not enforced, and it is reported with its value, violation and a `dual` of
`None`.

Convexity: same class as the hard row; L1 adds a linear term, L2 a convex
quadratic.

### Priority levels

A constraint with a `priority` (an integer of 1 or more, 1 the most important) is
hard while the problem can be solved as stated. If the problem is infeasible as
stated, the priority levels are relaxed one at a time by lexicographic goal
programming (Charnes and Cooper 1961; Ignizio 1976). Constraints that share a
priority value form one level, and the values need not be consecutive. A
constraint cannot have both a `priority` and a `soft` specification.

Let $P_1, \dots, P_L$ be the levels in ascending priority value. Every row of a
prioritised constraint gets slacks exactly as a soft row does, with no penalty,
and the soft rows keep their penalties. The total violation of level $k$ is the
plain sum of the slacks of its rows, in the units of those rows:

$$
V_k(s) = \sum_{r \in P_k} \sum_i \left( s^{-}_{r,i} + s^{+}_{r,i} \right).
$$

The solve then runs in $L + 2$ steps:

1. The problem as stated, with the prioritised rows hard. If it is not
   infeasible, its result is returned and nothing is relaxed.
2. For $k = 1, \dots, L$, minimise $V_k$ subject to the hard rows, the soft
   rows and the prioritised rows in their elastic form, and the caps of the
   earlier levels. The optimum is $S_k^{*}$, and the cap is
   $C_k = S_k^{*} + \tau \max(1, S_k^{*})$, where $\tau$ is
   `SolverSettings.hierarchy_tol` (default $10^{-6}$).
3. Minimise the problem's own objective, including the penalties of soft rows,
   subject to the same rows and $V_k \le C_k$ for every level.

$$
S_k^{*} = \min_{w, s} \; V_k(s)
\quad \text{s.t. hard rows, elastic rows, } V_j(s) \le C_j \;\; (j < k).
$$

The levels are preemptive: no amount of violation at a lower level buys back
any violation at a higher one, beyond the tolerance $\tau \max(1, S_k^{*})$. A
level whose minimum is zero holds its rows as if they were hard. Because the
violations of one level are summed as they are, the rows of a level should share
a unit; put rows with different units on different levels. The level problems
ignore the objective and the soft penalties; only the last solve uses them.

The result carries a `HierarchyReport`: `relaxed`, `solves`, `tol` and one
`LevelReport` per level with its `minimum` ($S_k^{*}$), its `cap` ($C_k$) and the
`violation` measured on the returned weights, which is within `cap`. When the
problem is feasible as stated, `relaxed` is false, `solves` is 1, and each
level's `minimum` and `cap` are `None`. Rows of prioritised constraints report
`mode` `"priority"` and their `priority`, and the violated ones are listed in
`diagnostics.relaxed`. The status is `optimal`, or `optimal_inaccurate` when a
level or the last solve reported reduced accuracy, with a message that names
each level's violation, because the relaxed problem was solved to optimality.
The duals come from the last solve, so the dual of a relaxed row is its
sensitivity under the level caps, not under the hard problem.

The outcomes of the steps are mapped as follows, the first matching row winning:

| Situation | Result |
|---|---|
| the problem as stated is optimal, `optimal_inaccurate`, unbounded or fails | returned unchanged, with a report that says nothing was relaxed |
| the first level is infeasible: the hard and soft rows alone cannot hold | status `infeasible`, with the conflict set over the hard rows only when `diagnose_infeasibility` is on; no prioritised row is part of that set |
| a level solve reports a solver error, or any status but `optimal`/`optimal_inaccurate` | status `error`, naming the level (a failure at a later level suggests a larger `hierarchy_tol`) |
| a level or the last solve reports reduced accuracy | status `optimal_inaccurate` |
| the last solve fails | status `error` |
| every step is optimal | status `optimal` |

`solve_seconds` is the sum of every solver call. A result without a portfolio
carries the levels reached so far and no `violation`.

Convexity: each level problem and the final problem are convex of the same class
as the hard problem plus linear caps.

## Minimum trade size

A minimum trade can be enforced in two ways. The post-trade filter
(`PostTrade(min_trade=...)`) is a heuristic that removes every trade
smaller than `min_trade` after the solve; it never changes the main
result's objective. The `MinTradeSize` constraint is exact: it enforces
the minimum in the mixed-integer solve itself, so every trade in the
reported weights is either zero or at least `size`. The constraint is
slower (a mixed-integer solve) but gives a better objective when small
trades are costly.

An optimal solve can leave trades too small to execute. The filter runs after
the solve: with optimal weights $w^*$, initial holdings $w_0$ and trades
$t^* = w^* - w_0$, and a threshold $m > 0$, the small trades are the fixed set

$$
F = \{\, i : |t^*_i| < m \,\},
$$

and every fixed asset is held at its initial holding, $w_i = w_{0,i}$. Let $C$
be the set of weights that satisfy every hard row and $C_P$ the same with the
prioritised rows, relaxed level by level when needed, and let
$f(w) = \sum_t a_t \| \text{parts}_t(x_t) \|^2 + \sum_{r \text{ soft}} P_r(w)$
be the objective with its soft penalties. A re-solve can leave another trade
below $m$; the fixed set then grows and the solve repeats, as the pass rule
below says.

### Drop

The small trades go to zero and every other weight stays at the optimum:

$$
w^d_i = \begin{cases} w_{0,i} & i \in F \\ w^*_i & i \notin F \end{cases}
$$

The budget gap is $g = \sum_i (w^d_i - w^*_i) = -\sum_{i \in F} t^*_i$, and
every row is measured at $w^d$: the breaches the removal causes are accepted
and reported, never repaired.

### Nearest

The portfolio closest to the optimum that satisfies the constraints with the
fixed trades at zero:

$$
w^n = \arg\min_w \; \| w - w^* \|_2^2
\quad \text{s.t.} \quad w \in C_P, \;\; w_i = w_{0,i} \;\; (i \in F).
$$

Soft rows are not enforced in this projection: their penalty is in objective
units and a weight distance has no exchange rate with it, so they are measured
at the result like every other row. The squared distance is strictly convex, so
the projection is unique and does not depend on the solver.

### Resolve

The original problem with the fixed trades at zero:

$$
w^r = \arg\min_w \; f(w)
\quad \text{s.t.} \quad w \in C_P, \;\; w_i = w_{0,i} \;\; (i \in F).
$$

### Passes

"Nearest" and "resolve" solve, then fix every remaining trade below the
threshold and solve again, until no free trade is small or the pass limit
runs out:

$$
F \leftarrow F \cup \{\, i \notin F : |w_i - w_{0,i}| < m \,\}.
$$

Convexity: the fixed trades are affine equalities; nearest minimises a convex
quadratic; resolve keeps the class of the problem. The filter is a heuristic
for a non-convex problem.

With the same fixed set on one pass, the resolve objective is no worse than the
nearest one, $f(w^r) \le f(w^n)$, and the nearest portfolio is no farther from
the optimum, $\| w^n - w^* \| \le \| w^r - w^* \|$. Without initial
holdings $w_0 = 0$, so $t = w$ and the filter is a minimum position size: the
small positions are closed (and, in `nearest` and `resolve`, the rest are
re-sized).

## Duals

Every row label of a solved problem, except a share-of-risk row, reports a
shadow price, `dual`: the rate of change of the optimal objective in the bound
that binds at that label,

$$
\operatorname{dual} = \frac{\partial f^{*}}{\partial b},
$$

where $f^{*}$ is the optimal objective and $b$ the bound of the label, moved up
by one unit (for an equality label both bounds move together). The sign follows
the kind of bound, with $\lambda$ the multiplier the solver returns for the
emitted constraint:

$$
\begin{array}{ll}
\text{equality } e = b & \operatorname{dual} = -\lambda \\
\text{lower bound } e \ge l & \operatorname{dual} = +\lambda \\
\text{upper bound } e \le u & \operatorname{dual} = -\lambda
\end{array}
$$

A binding lower bound therefore has `dual >= 0`, because raising it costs
objective; a binding upper bound has `dual <= 0`, because raising it saves
objective; an equality label takes either sign; and a label that is not binding
has a dual of about zero. The unit is objective units per unit of the row's
bound: with the default risk objective, variance per unit of weight for a weight
bound, and variance per unit of risk for a risk cap; a cap on a factor selection or
on a weighted risk keeps that unit for the capped risk itself, the sub-block or
weighted standard deviation.

The dual is a derivative only where the optimal value is differentiable in the
bound. At a degenerate point, such as a row binding with a zero multiplier or
two parallel rows binding together (an asset bound and a trade bound at the same
value, for instance), the solver returns one of many valid multipliers and only
their sum is meaningful.

Accuracy follows the solver: Clarabel at a $10^{-9}$ tolerance matches finite
differences to about $1.3 \times 10^{-6}$, SCS is a first-order method (expect
about $10^{-4}$), and a status of `optimal_inaccurate` means the duals are
inaccurate too.

Opoise emits only inequality and equality constraints on one-dimensional row
expressions; it never builds a semidefinite constraint, and a row is forced to
be one-dimensional, so no semidefinite row exists. A cone row (a risk cap, a
group risk cap or a turnover limit) is a scalar inequality on a norm, and the
solver returns its scalar multiplier, so its dual is a valid sensitivity of the
cap. A share-of-risk row reports `dual` as `None`: its subproblem multiplier
belongs to the tangent linearisation, not to the share cap. Duals are keyed by
row label, so every row label must be unique across the problem; the built-in
constraints guarantee this by prefixing each label with the constraint name
(`name` or `name[key]`), a user-registered constraint must follow the same
convention, and compiling a problem in which a label repeats raises an error that
names the constraints involved. The dual of a soft row is the sensitivity of the
penalised problem: for a partially relaxed L1 row its absolute value is
`penalty / scale`, and for an L2 row `2 * penalty * violation / scale**2`.

## Infeasibility diagnosis

When a solve returns `infeasible`, `solve` can explain why. With
`diagnose_infeasibility=True` (the default) it runs a deletion filter
(Chinneck and Dravnieks 1991) over the constraint names, in problem order. Each
test minimises zero subject to a subset of the constraints; a subset is
infeasible when the solver says so. Starting from every constraint, the filter
removes one constraint at a time and keeps it out when the rest are still
infeasible:

$$
K_0 = \{1, \dots, m\}, \qquad
K_{i} = \begin{cases} K_{i-1} \setminus \{i\} & \text{if } K_{i-1} \setminus \{i\} \text{ is infeasible} \\ K_{i-1} & \text{otherwise} \end{cases}
$$

The final `conflict_set` is the set that remains: every member is needed for
this conflict (removing any one of them makes the rest feasible), and the cost
is one feasibility solve per constraint plus one, reported as `solves`.

Limits worth knowing when reading the report:

- One conflict is reported. A problem can have several disjoint conflicts, and
  the filter finds the one its order runs into.
- Minimality holds only for conclusive subset solves. A subset that ends in a
  solver error or reduced accuracy is inconclusive; the constraint stays in
  the set and the message says the set may not be minimal.
- If the same constraints are jointly feasible with a zero objective (the
  reported infeasibility was numerical trouble in the full problem with its
  objective), the conflict set is empty and the message says so; try another
  solver or rescale.
