# 0007 — Separator inverse objective contract

- **Status:** Accepted
- **Date:** 2026-07-28
- **Related issue:** [#36 — Correct and freeze the separator inverse objective contract](https://github.com/DeloneCommons/pyvoro2/issues/36)
- **Related plan:** [v0.8 remediation execution plan](../plans/archive/v0.8-remediation.md)

## Context

The separator inverse implementation reached v0.8 with incompatible objective
conventions. Direct evaluation reported squared mismatch and L2 terms without
one-half factors, while the quadratic normal system already represented the
conventional half-factor objective. The Huber quadratic branch used the
half-factor convention, but the squared-loss ADMM proximal update did not.
Reciprocal values clipped at `epsilon` while their derivatives retained the
unclipped reciprocal formulas. Zero-strength penalties still changed solver
selection and graph coupling, hard-bound checks used one fixed absolute
tolerance, and non-finite objective values could be associated with successful
termination metadata.

These discrepancies affect scientific interpretation, backend equivalence,
reports, and downstream reproducibility. Issue #36 approves a single
prerelease correctness contract before the scalar proximal algorithm is
redesigned in the next remediation workstream.

## Decision

For row \(r\), define the residual in the unit of the term

\[
e_r(w)=\beta_r+\alpha_r(w_{i_r}-w_{j_r})-y_r^{\mathrm{obs}}.
\]

Row confidence \(c_r\) multiplies only the mismatch loss. It does not multiply
scalar penalties or hard restrictions.

For [#224](https://github.com/DeloneCommons/pyvoro2/issues/224), use the
canonical target \(y_r^{\mathrm{obs}}\) in the chosen loss unit for
the mismatch, quadratic operator, right-hand side and warm start. Raw
and algebraic diagnostics keep the source unit and source target. The
working slope and offset pair for fractions is
\((0.5/\mathrm{distance2},0.5)\), and for positions it is
\((0.5/\mathrm{distance},\mathrm{distance}/2)\).
Use the stored operands for each map independently.

The extended family has one squared-loss unit, at most one interval
or fixed value with one unit per hard row, and ordered penalties with
one unit per term. Bind row parameters to the ordered
observations before selection. Validate every entry, including disabled
ones. Zero confidence, false applicability and zero penalty strength
disable only their respective contributions before arithmetic. Hard
endpoints may coincide. Penalty widths must be positive. Huber mismatch
requires scalar source-space terms, full hard applicability and scalar
L2 strength. A site reference vector remains valid.

Under [#253](https://github.com/DeloneCommons/pyvoro2/issues/253), include
exponential and reciprocal penalties in the squared-loss family alongside
soft intervals. Mix and repeat terms in declaration order. Each endpoint
and strength independently takes a scalar or a vector in observation
order. A penalty inherits the source measurement unless given its own
`space`. Keep `margin`, `tau` and `epsilon` scalar. Use all supplied
parameters without rescaling. Evaluate the complete affine expression
in the penalty's unit directly from the stored map.

Under [#242](https://github.com/DeloneCommons/pyvoro2/issues/242), the
squared-loss family accepts a scalar or a vector of nonnegative L2 strengths.
`L2Regularization` keeps the supplied form and an optional reference. Check
real categories, masks, finiteness and conversion before treating any vector
as uniform. Reject nonzero vector entries rounded to either signed zero.
Keep every positive binary64 strength. Validate all references even at
disabled sites. Check shape `(n_points,)` at the first known site count.
Neither site vector requires explicit observation binding. Own both in
immutable point order and retain the complete axis on every row selection.

### Mismatch and L2 normalization

Squared mismatch is

\[
\ell_{\mathrm{sq}}(e)=\frac12e^2,
\qquad
\ell_{\mathrm{sq}}'(e)=e,
\qquad
\ell_{\mathrm{sq}}''(e)=1.
\]

Huber mismatch with threshold \(\delta>0\) is

\[
\ell_\delta(e)=
\begin{cases}
\frac12e^2, & |e|\le\delta,\\
\delta\left(|e|-\frac12\delta\right), & |e|>\delta.
\end{cases}
\]

Consequently, Huber loss is exactly the squared loss whenever all evaluated
residuals stay in its quadratic branch.

These formulas are evaluated in a scale-safe order. A zero-confidence row
returns exact zero value and derivatives before forming its residual. Positive
confidence is incorporated before a residual square or a potentially
overflowing subtraction is formed. The quadratic scale is assembled as
\(\sqrt{c_r}\sqrt{1/2}\), so applying the half factor cannot erase the minimum
positive binary64 confidence before its square root is taken. Huber branches
are evaluated explicitly so the inactive quadratic branch is not executed. A
mathematically non-representable binary64 result remains non-finite; finite
weighted results are not discarded because an unweighted intermediate exceeds
binary64 range. Objective mismatch values and residual reporting evaluate
\(\beta+\alpha w_i-\alpha w_j-y^{\mathrm{obs}}\) as one affine linear
combination rather than subtracting the target from an already rounded
prediction. The mismatch path applies its confidence and loss scaling to that
complete affine expression directly, so its finite value does not require the
unscaled residual itself to fit binary64. The stored public prediction or
residual may therefore be non-finite even when the directly evaluated mismatch
is finite. The Huber linear branch likewise evaluates its complete scaled
expression without subtracting separately overflowing terms. Ordinary affine
rows remain vectorized. For mixed-sign rows, a forward-error bound based on the
sum of absolute terms is compared with
\(64\epsilon_{64}\) times the result magnitude, matching the relative scale
resolved by the hard-row policy. Rows that cannot meet that relative-accuracy
target use vectorized error-free product/sum compensation for the complete
expression. Compensation is used only when the operands, products, correction
terms, and result have enough exponent margin for every raw Dekker product to
remain normal; otherwise the row uses the exact binary64-input fallback before
executing those products. The ordinary pass constructs each affine product and
forward-error bound once. For a representable compensated residual, squared
mismatch is formed as the scale-safe complete product
\(0.5c_re_r^2\) from that same working residual. Exact exceptional rows and
non-representable residuals instead form the weighted square from the exact
affine operands.

For a scalar strength expanded to all sites or site strengths
\(\lambda_i\ge0\), let \(\Lambda=\operatorname{diag}(\lambda_i)\).
The reference \(w^{\mathrm{ref}}\) is zero in the energy when omitted.
On the mathematical weights, before conversion to radii, add

\[
R(w)=\frac12\sum_{i:\lambda_i>0}\lambda_i(w_i-w_i^{\mathrm{ref}})^2.
\]

Count each site once, independently of confidence, periodic images,
selection and splitting coordinates. The gradient is
\(\Lambda(w-w^{\mathrm{ref}})\) and the Hessian contribution is
\(\Lambda\). For the quadratic normal system use

\[
\rho_r=c_r\alpha_r^2,
\qquad
q_r=c_r\alpha_r(y_r^{\mathrm{obs}}-\beta_r),
\]

\[
A=B\operatorname{diag}(\rho)B^\mathsf{T}+\Lambda,
\qquad
b=Bq+\Lambda w^{\mathrm{ref}}.
\]

Omit a zero-strength site before subtracting its reference or forming a
product. That reference can still help align a free component. Scale the
remaining differences before a stable sum-of-squares reduction. Include
the diagonal before rounding each explicit entry or complete matrix-free
coordinate. Retain the existing loss-space row and incidence rounding
before adding the site contribution to the right-hand side.

Count one null direction per positive-confidence data component without
an anchor, including isolated sites. Complete removal requires a nonzero
original nullity and zero remaining nullity. An exported matrix can have a
different rank if a small diagonal rounds away. Hard rows and enabled soft
penalties affect coupling, even at zero current cost. They do not add data
edges or imply unique relative offsets.

The public row values \(\rho_r\) and \(q_r\) are constructed directly with
scale-safe products for graph and operator diagnostics. Implementations must
not reconstruct \(q_r\) as \(\rho_r z_r^{\mathrm{obs}}\): the implied
difference \(z_r^{\mathrm{obs}}\) remains useful diagnostics but may be outside
binary64 range even when the normal system is finite. Solver internals do not
depend on the rounded public \(\rho_r\) and \(q_r\) as their only
representation. The scaled augmented least-squares problem is the canonical
numerical model:

\[
\min_w \frac12\left\|
\begin{bmatrix}
\operatorname{diag}(\sqrt{c})\,\operatorname{diag}(\alpha)B^\mathsf{T}\\
\sqrt{\Lambda}
\end{bmatrix}w-
\begin{bmatrix}
\operatorname{diag}(\sqrt{c})(y^{\mathrm{obs}}-\beta)\\
\sqrt{\Lambda}w^{\mathrm{ref}}
\end{bmatrix}
\right\|_2^2.
\]

The augmented formulation avoids explicitly squaring the condition number and
preserves minimum-positive confidence and L2 terms through their square roots.
Each connected component receives exact power-of-two variable and objective
scales before its design or right-hand side is assembled. The error-free high
and low parts of \(y^{\mathrm{obs}}-\beta\) are carried as separate
right-hand-side contributions, so target-offset cancellation is not lost
before the solve. Any mathematically nonzero scaled coefficient or
right-hand-side term that disappears from binary64 is treated as an unsupported
component rather than silently removed from the objective.

Without positive L2, the internal solve fixes the site with the largest scaled
weighted degree and solves the remaining site contrasts. This gauge choice
reduces avoidable forward error on multiscale graphs; one final uniform shift
restores the documented public component gauge.

For uniform positive L2 the design centers all site variables around the
reference mean and retains the \(\sqrt{\lambda}I\) rows. A weak regularizer
can leave a large common bias in the computed unknowns even when the
continuous objective gap satisfies C1. Translating one disconnected component
can move its boundaries with other components. Recover the minimizing
translation for the computed contrasts \(u\) in direct generation,
including an optional warm start, and in every ADMM weight step.
The common positive strength cancels exactly, giving

\[
w_i = u_i + \frac{\sum_j r_j - \sum_j u_j}{n}.
\]

Extract binary significands and include the power-of-two scale reversal
in the integer exponents. Accumulate both sums on a common dyadic grid and
round each final coordinate once, even if the shift alone would overflow.
No coordinate is singled out to force an exact floating-point sum.
Rounding can change contrasts, so certify the actual returned values in
all directions, including the mean. This corrects scalar ADMM under
[#242](https://github.com/DeloneCommons/pyvoro2/issues/242). Adding the
reference mean to a biased solution of the centered system could leave
an incorrect offset even after an accurate warm start. With unit-spaced
sites, targets \(0.5,0.75\) between the first two, confidences \(4,4\),
references \(1,3,2\) and strength \(2^{-1074}\), the rounded solution
is \(2.125,1.875,2\). The right boundary of the middle cell is at
\(1.4375\). A bias of \(b\) on the first two sites moves it by \(b/2\).
Checking a supplied candidate never silently recenters anchored weights.

The augmented design is the authoritative numerical representation. For an
ordinary component whose conservative design-condition bound is below one half
of the inverse square root of binary64 epsilon, the direct quadratic solver may
first form a guarded dense or sparse normal system as a performance candidate.
That candidate uses the same power-of-two scales and high/low right-hand-side
parts. Any lost curvature, factorization error or failed source-objective
certificate discards the candidate and
falls back to the unsquared augmented solve. This fast path is therefore not a
second objective contract and is never used to rescue an unsupported
multiscale system.

Outside that guarded ordinary path, dense components use QR with SVD
information and sparse components use a sparse KKT factorization of the same
unsquared augmented system. Candidate generation never crosses the selected
linear backend and has no site-count backend threshold. ADMM uses the selected
backend for both its optional direct warm start and every weight-system solve.
An explicitly requested ADMM solve of a purely squared-plus-L2 objective
actually executes ADMM; its final iterate must pass the same quadratic
certificate as a direct candidate. Supported numerical warm-start failure
remains nonfatal, while missing SciPy after explicit sparse selection is not
swallowed.

For fixed and selected active models in [#224](https://github.com/DeloneCommons/pyvoro2/issues/224),
the quadratic inputs are the canonical target in the chosen loss space,
its working slope and offset, and the original confidence. Source predictions
and residual diagnostics retain the observation unit. After selection, apply
the certificate separately to every squared-plus-L2 component without an
applicable hard row or a positive-strength penalty. A restriction on a
disjoint component leaves this obligation intact. Recovery can change only
the component being certified. A general ADMM stop carries no such gap bound.

Successful quadratic output is certified after scale reversal and public gauge
canonicalization under the universal rule below. Floating objective underflow
is not proof of zero. Exact-zero acceptance checks every positive-confidence
affine residual exactly and every positively weighted site against its
reference. Every other candidate must pass a conservative forward
objective-gap upper bound. Bounded exact-input helpers may improve a candidate
or establish a tighter gradient bound, but their absence never weakens the
success certificate. Unsupported output resolution therefore produces the
structured ``numerical_failure`` status rather than a false ``optimal`` result.

When the bounded exact helper is available, its rational objective-gap
calculation implements that same rule; it does not introduce a second
``best binary64`` optimization problem. Coordinatewise rounding of an exact
continuous optimum is only another candidate-generation step and is not a
proof of optimality on the coupled binary64 lattice. The exact helper therefore
accepts a nonzero candidate only when its exact continuous forward gap satisfies
the same relative bound against the returned candidate's source objective. In
particular, if the continuous optimum is exactly zero but no returned binary64
vector makes every source term exactly zero, the fit is a structured
``numerical_failure`` even when coordinatewise rounding is the nearest obvious
representation.

The active-set wrapper may preserve a previous iterate's offsets only across
true zero-L2 gauge components. Such a post-fit alignment is accepted only when
exact binary64-input arithmetic proves that every component weight difference
is unchanged. Positive L2 removes the component-constant gauge, so no
post-certification active-set alignment is applied in that case.

For Huber mismatch without enabled scalar penalties or hard bounds, ADMM
tracks the local Huber-plus-L2 objective from the warm start onward. See
[Huber candidate selection](#huber-candidate-selection) for the distinction
between a computed zero and a proof of zero.

Normal right-hand sides and operator products use vectorized incidence
accumulation at well-conditioned sites. Mixed-sign sites whose forward-error
bound reaches \(64\epsilon_{64}\) times the result magnitude, and sites with
range-risking partial sums, use an exactly rounded finite-input sum.
Squared-loss proximal weighted averages use the same \(64\epsilon_{64}\)
complete-expression criterion whenever either the
mathematical numerator or barycentric evaluation is ill-conditioned,
normalized weights would underflow, or positive weights are sufficiently
imbalanced to make their normalized arithmetic exceptional. Product range
checks account for all operand exponents and route potentially subnormal
products through exponent-scaled arithmetic. A sum of products also falls
back to its complete exact expression if finite nonzero factors produce a term
that rounds to zero before aggregation.
The Huber linear proximal shift evaluates \(c_r\delta/\rho\) as one stable
ratio-product rather than forming \(1/\rho\) first. Its proximal region is
selected from the unnormalized signs of
\(\rho(v-y^{\mathrm{obs}}+\delta)+c_r\delta\) and
\(\rho(v-y^{\mathrm{obs}}-\delta)-c_r\delta\), evaluated as complete
sum-of-products expressions rather than comparisons with rounded values of
\(y^{\mathrm{obs}}\mathbin{\pm}\delta\). When a nonzero exceptional test lies
below binary64 range, its exact binary64-input sign is retained instead of
converting its magnitude to zero. Direct Huber values and derivatives use the
same exact comparison of the complete residual with
\(\mathbin{\pm}\delta\), so rounding a residual onto a branch boundary cannot
change the selected derivative.

### Existing scalar-penalty strengths

On each row, let \(a,b\) denote the endpoints, \(m\) the margin and
\(s\) the strength of the term being evaluated. Both boundary penalties
require \(a<b\), \(2m\le b-a\) and \(s\ge0\). Check overlap on the exact
values of the binary64 inputs, including for disabled rows and for scalar
endpoints with an empty strength vector. The exponential requires
\(m\ge0\) and \(\tau>0\).

`SoftIntervalPenalty` retains the value

\[
s\left(\max(a-y,0)^2+\max(y-b,0)^2\right).
\]

`ExponentialBoundaryPenalty` retains the value

\[
s\left[
\exp\left(\frac{a+m-y}{\tau}\right)
+\exp\left(\frac{y-(b-m)}{\tau}\right)
\right].
\]

Their strengths are not rescaled to follow the mismatch and L2 half-factor
convention. Positive soft-interval values and first derivatives apply strength
while forming the active-boundary displacement, so a finite scaled quadratic
term is not lost to an overflowing unscaled difference. Stable
positive-strength exponential evaluation is defined by ADR 0009. Objective
breakdowns derive soft-interval displacements directly from
\(\beta+\alpha w_i-\alpha w_j\) and the active boundary, rather than from a
rounded stored prediction.

All binary64 inputs denote their exact real dyadic values. A compound source
expression is evaluated as that complete expression before a derived
intermediate is rounded. In particular, the exponential numerators are
\(a+m-y\) and \(y-(b-m)\); implementations must not first store rounded
binary64 values for \(a+m\) or \(b-m\). The same complete-expression rule
governs validation, branch predicates, breakpoints, scalar solving, direct and
affine objective evaluation, result breakdowns, reports, and JSON. A
mathematically finite source value is evaluated in a range-safe order. A value
outside the finite binary64 range is positive infinity, not a clipped finite
surrogate.

One compiled private term kernel owns scalar-penalty values, one-sided
derivative and curvature enclosures, structural branches and breakpoints, and
direct candidate differences. Vectorized ordinary adapters may batch those
shared primitives, but are not a second objective definition. ADR 0009 fixes
the numerical enclosure, certification, fallback, and performance contract for
that kernel.

For one inward boundary distance \(d\), reciprocal repulsion is

\[
q(d)=
\begin{cases}
0, & d\ge m,\\
s\left(\dfrac1d-\dfrac1m\right), & \epsilon<d<m,\\
s\left[
\left(\dfrac1\epsilon-\dfrac1m\right)
-\dfrac{d-\epsilon}{\epsilon^2}
\right], & d\le\epsilon.
\end{cases}
\]

The full interval penalty is \(q(y-a)+q(b-y)\). The last branch is the finite
convex tangent continuation of the reciprocal branch. At \(d=\epsilon\), the
linear branch applies; at \(d=m\), the inactive branch applies. Value and first
derivative are continuous at \(\epsilon\). Value is continuous at \(m\), but
the activation point has a derivative jump and no unique derivative.

The reciprocal parameters require \(b>a\), \(m>0\),
\(0<\epsilon<m\), \(2m\le b-a\), and \(s\ge0\).
Value, first derivative, and second derivative are evaluated separately while
sharing this branch classification. Reciprocal powers are implemented as
scale-safe quotient products rather than by first forming
\(\epsilon^2\), \(d^2\), or \(d^3\). Reciprocal differences and the complete
tangent continuation are evaluated as combined ratios, so individually
overflowing quotients are not subtracted as infinities. Objective breakdowns
likewise derive reciprocal inward distances directly from the complete affine
expression and each boundary. If a rounded scalar or complete-affine distance
is not safely separated from \(\epsilon\) or \(m\), the branch is selected
from the exact binary64 operands before its requested value or derivative is
evaluated.
Exact exceptional arithmetic uses distinct range conversions: approximate
hard-bound endpoints may saturate to finite binary64 endpoints, while a
genuinely non-representable objective value converts to infinity and is never
clipped to the largest finite float.

### Zero strength

A penalty with strength zero on a row is absent on that row. Its value and
derivatives are exactly zero without evaluating exponentials, reciprocals, or
other branch expressions. It does not force ADMM, hide the quadratic operator,
couple observation components, or change the fitted solution. Reports may
retain an exactly zero named component.

Conversely, an enabled penalty still couples its endpoints on a flat
zero-cost branch, even at zero confidence. For all three penalties,
a scalar strength on an empty observation axis expands to zero rows.
The [solver rules](0008-separator-solver-and-linear-backend.md) apply
to the actual observations.

### Hard-bound tolerance and reporting

Hard-bound classification uses one float64 absolute-plus-relative policy:

\[
\operatorname{tol}(v_1,\ldots,v_k)
=10^{-12}
+64\,\epsilon_{64}\max_j|v_j|,
\]

where \(\epsilon_{64}\) is NumPy's float64 machine epsilon. For lower bound
\(a_r\), prediction \(y_r\), and upper bound \(b_r\),

\[
v_r=\max(a_r-y_r,\ y_r-b_r,\ 0),
\qquad
t_r=\operatorname{tol}(a_r,y_r,b_r).
\]

The row is satisfied exactly when \(v_r\le t_r\). Non-finite lower,
prediction, or upper values never satisfy a row.

ADMM projects between finite endpoints accepted by this predicate.
The original user bounds still determine the raw violation
and tolerance. The relative product uses scale-safe multiplication even
when it rounds away next to the absolute term. For projection, a private
approximation to an expanded endpoint outside binary64 range can saturate
to a finite endpoint before tightening against the row predicate.

#### Bounded projection endpoints ([#211](https://github.com/DeloneCommons/pyvoro2/issues/211))

Assume binary64 round-to-nearest, ties-to-even, gradual underflow and the
operation order above. Write \(A=\operatorname{float}(10^{-12})\),
\(R=2^{-46}\), \(u=2^{-53}\) and \(B=\max(|l|,|h|)\). For the upper
endpoint use \(x=y,\ b=h\). For the lower use \(x=-y,\ b=-l\).
In both cases the outward gap is \(d=x-b\) for \(x\ge b\). Start at
the nearest finite float to the real boundary, \(b+A+RB\) if that is
at most \(B\), otherwise \(z=(b+A)/(1-R)\). From a passing estimate
seek the first outward failure. From a failing one seek the first inward
success. This preserves the adjacent pair chosen by the original walk,
including an infinite failing neighbor at a finite range limit.

On \([b,B]\) the tolerance is constant and rounding the gap preserves
order. A failed probe brackets the boundary with \(b\), which passes.
From a passing probe we can test \(B\) and either bracket the failure
or skip directly to \(B\) without crossing a failure. Bisection of a
pass/fail bracket takes at most 64 probes using numeric binary64 keys
with a single zero. This handles long runs of equal rounded gaps near
zero, even when the real estimate nearly cancels.

Beyond \(B\) the rounded tolerance can jump while the rounded gap stays
flat. Keep adjacent probes here. After the initial estimate, each further
outward probe in this region lies above \(z\), and each inward probe lies
below \(z\). This follows from nearest rounding, including saturation,
and from \(z\le B\) whenever the estimate came from the fixed scale.
If the probe still has the initial status, rounding must have reversed
or tied the real comparison with \(q=A+Rx\). This requires \(x\ge A/4\)
since \(d\le 2x\) and the tolerance is at least \(A\). Thus \(Rx\) is
exact, the tolerance sum rounds once and the gap rounds once (subnormal
differences are exact and an overflowing gap fails). Consequently

\[
(1-R)|x-z|=|d-q|\le u(d+q)\le \frac{2ud}{1-u}
\le \frac{4ux}{1-u},\qquad |x-z|<5ux.
\]

Such probes lie between \(z/(1+5u)\) and \(z/(1-5u)\), with \(z>0\).
The width is less than \(11uz\) and spacing is at least \(uz/(1+5u)\),
so there are at most 12 of them. The 16 adjacent probes allowed also
cover a fixed-scale neighbor and the final change of status. Including
the estimate, one possible test of \(B\) and bisection, each endpoint
needs at most 82 predicate calls. Only an adjacent pass/fail pair
establishes the endpoint. Final predictions still require the row test.

#### One-sided hard precheck ([#208](https://github.com/DeloneCommons/pyvoro2/issues/208))

A finite binary64 vector that passes every hard row must survive the
precheck. Include zero-confidence rows. For an exact system of real
difference inequalities, absence of negative cycles is equivalent to
feasibility. The graph here contains **necessary** inequalities for a
rounded predicate. A verified negative cycle proves a contradiction.
Otherwise `hard_feasible=True` means only that the check found no proof.
Keep the conflict empty, leave the conflict indices empty and continue
solving. Each final measurement still has to pass its own row check.

Keep `PowerFitBounds.measurement_*` at the original bounds. Its
`difference_*` arrays retain the nominal affine translation of the
accepted measurement endpoints. An external solver imposing these differences
exactly may exclude a valid vector. A common shift can change the rounded
prediction even when the exact difference is unchanged. The following
enclosure is private to the precheck and never enlarges the ADMM projection.

**Row enclosure.** Assume IEEE binary64 round-to-nearest ties-to-even,
gradual underflow, the indicated operation order without reassociation or
contraction, and exact binary scaling within range. Interpret finite inputs
as exact rationals. Let \(u=2^{-53}\), \(\eta=2^{-1074}\),
\(A=\operatorname{float}(10^{-12})\), \(R=64\epsilon_{64}=2^{-46}\)
and \(K=1+8u\). For original finite bounds \([l,h]\) define

\[
B=\max(|l|,|h|),\qquad D=\frac{K(A+RB)}{1-KR},\qquad
E=256u(B+D).
\]

For a passing prediction \(y\) put \(M=\max(B,|y|)\) and let \(d\) be
its exact distance to the interval. The unit-scale gap is one rounded
subtraction or its exact-input fallback. A positive overflowing gap cannot
pass. Subnormal differences of binary64 operands are exact. Thus the
computed violation is at least \((1-u)d\). Multiplication by \(R\)
is binary scaling, with at most \(\eta\) absolute error at underflow.
The positive tolerance sum is at most \((1+u)(A+RM+\eta)\).
Since \(\eta<uA\), passing implies \(d\le K(A+RM)\).
Use \(M\le B+d\) to obtain \(d\le D\).

**Affine enclosure.** For stored finite \(a=\alpha>0\), \(b=\beta\)
write \(z=b+a(w_i-w_j)\) in real arithmetic. The predictor uses
`_stable_affine_residual` with zero target. We need
\(|z-y|\le256u\max(A,|y|)\), independent of a common shift.

- Let \(p,q\) be the computed products for \(aw_i,-aw_j\),
  \(S=\max(|b|,|p|,|q|)\) and \(r\) the ordinary ordered sum.
  Each product has at most one nontrivial mantissa multiplication
  (sign changes are exact), then possibly subnormal scaling. Its error
  is at most \((uS+\eta)/(1-u)\). The two nontrivial additions have
  input sums of magnitude at most \(2S\) and \((3+2u)S\).
  Consequently \(|z-r|\le9uS+4\eta\) on the finite ordinary path.
  For one sign, \(|r|\ge S\). For \(S<A\) the absolute floor suffices.
- For mixed signs and \(S\ge A\), the normalized absolute sum includes
  \(S/S=1\). With seven operations the computed cancellation indicator
  is at least \(13uS\), allowing for rounding in the product with
  \(7\epsilon_{64}=14u\). The ordinary branch requires this indicator
  below the computed \(64\epsilon_{64}|r|=128u|r|\). Compensation
  requires it below \(\sqrt{\epsilon_{64}}|r|=2^{-26}|r|\).
  These scales are powers of two, with underflow error at most \(\eta\).
  Hence \(S\le16|r|\) on the ordinary branch and \(S\le2^{24}|r|\)
  on the compensated branch. The first bound proves the ordinary case.
- Compensation checks exponent margins on the inputs (lower margin
  32) and on the products, offset and ordinary result (lower 64,
  upper 4). Nonzero guarded products have `frexp` exponent at least
  \(-957\) and at most \(1019\). Dekker splitting uses normalized
  mantissas and splitter \(2^{27}+1\). The two 53-bit mantissas
  give an exact product on a grid no finer than \(2^{-106}\) before
  rescaling. Thus the product errors rescale exactly, even at the low
  end where their grid spacing is at least \(2^{-1064}\).
  The upper margin leaves room for TwoSum and its intermediate
  subtractions. The six terms (including zero target and two product
  corrections) have partial sums bounded by \(4S\). TwoSum recovers
  each rounding error exactly. Their absolute sum is at most \(24uS\).
  Accumulating them costs at most
  \(24uS\cdot6u/(1-6u)<200u^2S\). The last TwoSum and recombination
  round the corrected value once, so
  \(|z-y|\le200u^2S+2u|y|+\eta\).
  For \(S\ge A\), using the \(4S\) bound before that last rounding
  gives \(|y-r|\le16uS\), hence \(S\le2^{25}|y|\).
  Substitution proves the required bound. For \(S<A\) the same
  correction estimate suffices directly.
- Unsafe range, a vanished nonzero product, severe cancellation or
  inadequate compensation margins trigger the exact sum of products.
  A finite result has only the final rounding error. Non-finite
  predictions cannot pass.

It follows that \(|z-y|\le E\) because \(|y|\le B+D\) and \(D\ge A\).
With \(L=l-D-E\) and \(H=h+D+E\), insert the following directed costs
into one graph spanning all components.

| Direction | Cost rounded up from an exact quotient | Export for \(w_i-w_j\) |
| --- | --- | --- |
| \(j\to i\) | \(c=\operatorname{up}((H-b)/a)\) | \(\le c\) |
| \(i\to j\) | \(c=\operatorname{up}((b-L)/a)\) | \(\ge -c\) |

Verify each finite rounded cost against the exact quotient. Omit an
unsupported or out-of-range direction without saturation. Retain the
other directions and every original solve row. Use integer multiples
of \(2^{-1074}\) for all finite costs and path lengths. Bellman–Ford
starts with zero labels everywhere and relaxes strictly, with no second
tolerance. After an update on pass \(n\), check predecessors, using at
most \(n\) steps each to enter and close a cycle. Validate row incidence,
orientation, closure and agreement with the graph costs. Sum the signed
exported terms exactly. Only a nonempty cycle with negative sum permits
`hard_feasible=False` and early `infeasible_hard_constraints`.
The inequalities telescope to the impossible \(0\le\sum c<0\).

If an edge or recovery invariant was unsupported and no proof succeeded,
include one nonfatal warning in the fit. Ordinary ambiguity stays silent.
Keep the fit-local indices, units and original row IDs alongside the
compact applicable bounds. Include all selected applicable hard rows
in one graph across units. Conflict terms in v5 preserve local indices,
row IDs, units, site labels and conservative bounds.

Report the joint predicate and both raw maxima for each present unit.
The scalar `hard_max_violation` and `hard_max_tolerance` retain these
values for a single unit, are zero with no applicable rows, and are
absent across units. The worst applicable row maximizes \(v_r/t_r\)
with its own tolerance. Compare rounded finite diagnostics as exact
ratios. For overflowing gaps, use the underlying operands for ranking.
Retain the first applicable fit-local row on an exact tie, even for
zero violations throughout. There is no evaluated worst row without
weights or applicable conditions. Ranking never changes the predicate.
Solver convergence tolerances are separate.

### Finite results and warm starts

No solver-produced result may claim `status='optimal'` or
`converged=True` with a non-finite reported soft-objective component or total.
Solver paths convert such outcomes to the existing structured
`numerical_failure` result. The public result builder rejects requests to
package a falsely optimal or converged non-finite soft objective. Direct
objective evaluation may still return positive infinity for hard
infeasibility or a genuine extended-real objective.

ADMM convergence summaries retain their scale-safe reductions. Diagnostic
range decisions are separate from solver arithmetic.

#### Descriptive range ([#217](https://github.com/DeloneCommons/pyvoro2/issues/217))

Use the ordered source rows and the actual evaluated weights. Preserve
both stored geometric operands, `distance` and `distance2`. Round
`0.5 / distance2` (fraction) or `0.5 / distance` (position) once to
binary64. Use this slope with its corresponding offset in each complete
expression. Direct division is safe for quotients between \(2^{-1022}\)
and \(2^{1023}\). Outside that interval, form the exact quotient first.
In particular, rounding a mantissa before scaling can change a subnormal
slope by one unit and reverse the range decision for an implied difference.
The solver retains its scaled coefficients. Verify both working coefficients
against that operational definition before accepting an external result.
Only when the descriptive slope overflows may diagnostics use the exact
ratio \(1/(2d^2)\) or \(1/(2d)\) from the respective validated stored value.
Never pass this substitution or a range marker to working arithmetic,
hard-row tests, certification, or stopping rules.

Classify the full expression before final rounding. A row is available
through magnitude \(M\), the largest finite binary64 value. Reduce exact
measurement residuals \(e\) and algebraic errors
\(g=(y^{\rm obs}-\beta)/\alpha-w_i+w_j\) independently. Compare
\(\sum e^2\) and \(\sum g^2\) with \(nM^2\), \(\sum |g|\) with \(nM\),
and \(\sum c e^2\) with \(M^2\) for the weighted norm and \(nM^2\)
for its RMSE. The maximum uses the largest \(|e|\). Here \(n\) counts all
rows in the view. Zero confidence contributes exactly zero to weighted
sums. Empty fits with weights have zero summaries.

A sufficient vectorized bound admits zeros and nonzero operands of magnitude
\(2^{-100}\) through \(2^{100}\). They lie on a \(2^{-152}\) grid. Affine
products and sums lie on a \(2^{-304}\) grid, with magnitudes below
\(2^{202}\). A nonzero algebraic error has magnitude at least \(2^{-404}\).
The largest contribution is below \(2^{504}\), so even \(2^{63}\) rows
are safe. Even the smallest nonzero squared term divided by that count
is at least \(2^{-871}\). Sum the contiguous arrays of squares in a fixed
NumPy reduction order for the two descriptive RMS values. Changing BLAS
thread counts then preserves exact replay checks. Error-free products and
sums retain cancellation. For the other rows use exact input ratios. In a
mixed reduction the bounded rows can change classification only within
their total allowance. At equality a positive tail suffices. For a smaller
unresolved gap re-evaluate those rows exactly. Only the range decision is
exact in general.

Each masked infinity or unavailable scalar needs evidence for its own
expression, source, order and evaluated weights. Missing state has no such
reason. Availability alone never changes a solver result.

The direct ADMM warm start is optional acceleration. On a supported
linear-algebra failure, seed enabled sites at their references and the
others at zero. Missing requested SciPy and unrelated exceptions propagate.

### ADMM on a fixed selection ([#224](https://github.com/DeloneCommons/pyvoro2/issues/224))

After selection, each enabled pair of local observation and unit has one
coordinate. A row can therefore have zero, one or two coordinates. With
\(g=Gw+\beta\), the scaled dual \(u\) and the existing scalar \(\rho\), the
weight step solves

\[
(\rho G^\mathsf{T}G+\Lambda)w
=\rho G^\mathsf{T}(y-\beta-u)+\Lambda w_0 .
\]

For [#242](https://github.com/DeloneCommons/pyvoro2/issues/242) step 3A,
use \(\Lambda=\operatorname{diag}(\lambda_i)\) and reference \(w_0\)
in the site order of each full coupled component. A scalar expands
uniformly. The optional direct start sees only positive-confidence loss
rows and site L2. With any anchors, each data component, including every
isolate, needs an anchor for that solve. Without anchors a single gauge
requires connected data. Skip the optional solve when it would leave
additional free directions.

The required weight step includes every enabled coordinate, even for
a hard-only row or a flat penalty. Reuse one scaled augmented factor
for the changing split right-hand sides. Include each positive site
term once, with the sole-anchor elimination and offset recovery below.
Use the reconstructed weights for prediction, proximal input, residuals,
dual updates and stopping. A failed required step is a numerical failure.
At \(v=g+u\), combine the local
mismatch (zero weight when absent), all enabled same-unit penalties in
order and \(\rho(y-v)^2/2\). Project onto the accepted hard interval when
present, then update \(u\gets u+g-y\).

For each nonempty unit block \(S\), require

\[
\|g_S-y_S\|_2\le\sqrt{m_S}\,\mathrm{atol}
 +\mathrm{rtol}\max(\|g_S\|_2,\|y_S\|_2).
\]

Sum \(\rho G_S^\mathsf{T}(y_S-y_S^{\rm prev})\) across blocks in site
space before centering and taking the dual norm. Use the same reduction
of \(\rho G_S^\mathsf{T}u_S\) for the dual tolerance. Each hard predicate
remains independent. A general ADMM stop gives no quadratic gap guarantee.

For both scalar and mixed fits, compare the residual norm and both
tolerance terms at a common binary exponent. This also applies to the
primal check on the outgoing weights. Keep the complete affine residual.
Apply \(\rho\) to the scaled norms of the two incidence sums. An unsafe
difference, product or partial sum requires rebuilding the affected sites
from their incident slopes and the original \(y,y^{\rm prev}\) or \(u\).

Cancellation can hide the rounding errors of individual products. Bound
the norm error using the largest sum of absolute contributions at a site
times \(\sqrt{n}\) before cancellation. Centering cannot increase the
Euclidean error. If rounding could change a decision, compare the exact
binary64 inputs, including both signed sums for the dual test. With
squared residual norm \(X\) and squared absolute and relative terms
\(A,B\), accept exactly when \(X\le A+B\) or
\((X-A-B)^2\le4AB\). The error bound only selects the arithmetic.

### Final weight checks (development clarification for [#192](https://github.com/DeloneCommons/pyvoro2/issues/192))

ADMM requires both primal/dual convergence and the hard-row predicate on
the current iterate. Otherwise it continues within the same budget. Genuine
exhaustion with a usable iterate returns weighted `max_iter` with
`converged=False`.

Result construction checks the outgoing weights after the last gauge change.
For `optimal` or `converged=True`, every hard row must pass its own predicate
on the rounded working prediction, including rows with zero confidence. An inconclusive
precheck, preserved exact contrasts and the two reported maxima cannot
establish this. Even an exact common shift can change the last bit of the
evaluated prediction. The finite soft-objective requirement still applies.

If a required representation invalidates a completed solve and the policy
provides no valid representative, return `numerical_failure`. Keep the method,
backend, completed iteration count, warnings, source and precheck outcome.
Omit weights, radii, shift, fitted objective and dependent diagnostics.
Failure of one representative gives no evidence of a contradiction. The
external result builder rejects unsupported success claims with `ValueError`
under either gauge option. Explicit non-success candidates remain inspectable.

For an optional zero-L2 final active alignment, first require the exact
contrast check above. If the proposed copy would invalidate a successful
refit, warn and keep that same unaligned refit. Build all final layers from
the retained vector. A failed refit follows the unavailable-state policy in
[ADR 0015](0015-atomic-separator-active-state.md).

In the standalone fit a singleton of the model-coupling graph takes its
reference entry exactly, or zero when absent, including at zero L2 strength.
Hard rows and positive-strength penalties couple endpoints even at zero
confidence. This convention adds no term to the objective.

### Huber candidate selection

For [#215](https://github.com/DeloneCommons/pyvoro2/issues/215), keep the
ordinary result available while trying at most two other ways to apply a
required component offset. Adding the same number to each weight preserves
every difference in exact arithmetic. In binary64 the additions can round
differently, even collapsing two distinct weights to one. The component
mean uses the finite NumPy result and falls back to a safe reduction only
when that result is nonfinite. It can differ from the exact mean.

Use the existing materiality test on finite computed costs,

\[
B(x,y) \iff y-x > 64\epsilon_{64}\max(|x|,|y|),
\qquad \epsilon_{64}=2^{-52}.
\]

For Huber components without enabled scalar penalties or hard bounds,
store the warm start and update only for a strictly smaller cost.
Write \(s\) for this minimum and \(t\) for the last iterate's cost, both
before alignment. Retain the stored vector if \(s=0\) or \(B(s,t)\).
On a converged free component, its shifted cost must remain finite and
must not be materially worse. A selected zero must remain a computed zero.
A positive loss can round to zero, so this test alone cannot prove exact
optimality.

On a converged free ADMM component outside the pure squared family,
returning the terminal vector requires the outgoing primal and applicable
hard checks. Recompute the complete affine residual against the final auxiliary
values and use both norm scales in each unit. The dual test uses unchanged
state. A distinct retained vector has its own cost check and no connection
to that terminal auxiliary point. When retention selects the terminal
vector itself, both checks apply.

Consider a retry only for a converged free component with a required mean
when tracking is enabled, retention did not apply and the two finite
costs are **exactly equal** with \(s=t>0\). The vectors may differ.
If the ordinary aligned cost \(q_0\) is finite and \(B(s,q_0)\), try
subtracting the smallest stored weight, then separately the largest,
before applying the same mean shift. The relative weights are all
nonnegative in the first trial and nonpositive in the second. This
changes the rounding path without choosing a pivot by site number.
Require finite entries, the required computed mean and unchanged values
under repeated public alignment. Check exact differences to one fixed
site against the stored vector using binary64 inputs. This proves a
common translation.

Start with the ordinary proposal as winner. A replacement must pass the
terminal checks even if it came from an earlier iterate. Its finite full
affine cost \(q\) must satisfy \(\neg B(s,q)\) and \(B(q,q_{\rm winner})\).
Keep the first winner on ties. A replacement can rescue a failed ordinary
primal check. An unavailable probe leaves the ordinary decision intact.
Skip a trial on numerical failure. If the full result fails numerical
or radius checks, restore all ordinary blocks together and rebuild once,
only if their own checks passed. Otherwise preserve the failure. No retry
changes the iteration budget, tolerance, linear solve or optional active
alignment.

Rejecting every material increase would discard valid fits. On a
deliberately sensitive grid, that rule would have rejected 28 of 107
successes. In 26 of those 28 the full affine objective was already minimal
among weight pairs satisfying the computed mean. These counts describe
that experiment only. Use the comparison to seek improvement without
adding a refusal condition. The two trials can miss better placements or
leave order effects. They give no discrete minimum or Huber objective-gap
guarantee, even in the quadratic branch. The separate C1 bound below
applies only to eligible squared-loss components.

### Universal quadratic success certification

Candidate generation and success certification are separate responsibilities.
Dense and sparse normal-equation candidates, dense and sparse augmented
least-squares candidates, bounded exact helpers, and a final quadratic ADMM
iterate all represent the same authoritative source objective. One common
certifier decides whether the final public binary64 weight vector may be
reported as ``optimal``.

**Final-candidate clarification ([#208](https://github.com/DeloneCommons/pyvoro2/issues/208)).**
For squared loss with optional L2, certify every component without hard
bounds or active penalties after undoing scaling, restoring the gauge and
aligning means. Apply this rule beside a constrained component and after
a selection drops its last hard row or live penalty. A replacement must
pass on its own merits, including after any further alignment. An earlier
proof transfers to unchanged values.
Treat the accepted binary64 operands, including the stored affine
coefficients, as exact. For a component of \(n\) sites let \(p=n-1\)
if all strengths vanish and \(p=n\) otherwise. With
\(k=\max(1,p)2^{-43}\), the rule is

\[
F(w)=\tfrac12\left(\sum_{r:c_r>0} c_r e_r(w)^2+
  \sum_{i:\lambda_i>0}\lambda_i(w_i-w_i^{\rm ref})^2\right),\qquad
0\le F(w)-F^\star\le U\le kF(w),
\]

where \(F^\star\) is the real continuous minimum and equality is allowed.
At zero energy prove that every active residual and every positive-L2
displacement vanishes exactly. The reported objective must remain finite.
Its rounded value cannot establish the comparison, even if it is normal
or zero. If proof fails after recovery, return ``numerical_failure``,
``converged=False``, the method, backend and completed iteration count,
without weights or objective breakdown.

Condition estimates guide routing, refinement, and diagnostics. They do not
independently reject an exact-zero candidate or a candidate whose forward
objective-gap upper certificate passes. Bounded exact helpers may improve or
rescue a candidate, but their private size limits may affect only runtime and
recovery rate, never the meaning of ``optimal``. In particular, the absence of a
helper above a threshold must not weaken the universal certificate.

An exact helper may compute the continuous optimum and an exact rational gap
for a proposed binary64 vector. That exact gap is itself a stronger forward-gap
calculation, so a separate condition-number cutoff cannot veto it. Conversely,
the exact optimum's coordinatewise rounding does not establish discrete
binary64 optimality for a coupled quadratic Hessian and cannot replace the
continuous-objective certificate.

#### Direct solve with site strengths ([#242](https://github.com/DeloneCommons/pyvoro2/issues/242))

The full model determines coupling and purity. Within a pure block only
positive-confidence rows enter the data graph. Slice both site arrays by
site index and omit zero-strength terms before arithmetic. Constant vectors,
including locally uniform blocks, use the scalar route after validation.
External trials evaluate supplied candidates without proving the solver
gap bound. Preserve the input form in [v5 reports](0014-separator-observation-and-source-identity.md).

With no anchors, keep the connected site-zero gauge or, for a disconnected
problem, align each free block to its reference mean (zero by default). Isolates
keep their references. A sole anchor fixes only translation, so eliminate its
coordinate and solve for contrasts relative to it. For several anchors, stack
one row per enabled site with coefficient \(\sqrt{\lambda_i}\) in its own
column. Center using enabled references only. The scaled design and split
right-hand side generate candidates. A lost positive coefficient or nonzero
right-hand side invalidates that design. A failed guarded normal solve can
retry the augmented system on the same backend.

For any anchored block, recover the minimizing translation for the generated
contrasts \(u\) before certification. With \(S=\sum_{i:\lambda_i>0}\lambda_i\)
and \(N=\sum_{i:\lambda_i>0}\lambda_i(r_i-u_i)\), round each
\((S u_i+N)/S\) directly.
Integer arithmetic includes the power-of-two scale reversal so neither the
contrasts nor the shift need fit in binary64 separately. In particular a sole
anchor returns its exact reference, however small its strength. A small gap
alone would not guarantee this offset.

For the nonuniform certificate, use the original binary64 loss operands as
exact numbers. For row
\(e=b+a(w_i-w_j)-y\), accumulate \(ce^2\) in \(2F\), add \(cae\)
and \(-cae\) to the two gradient entries, and assign curvature \(ca^2\)
to its edge. Each enabled site contributes \(\lambda_i(w_i-r_i)^2\)
and \(\lambda_i(w_i-r_i)\) to energy and gradient respectively. Connect
it to a fixed ground vertex with curvature \(\lambda_i\). Parallel edges
can sum curvatures after accounting for every individual residual.

The smallest positive strength bounds curvature only if **every** site is
anchored. Instead take a maximum spanning tree rooted at ground. Dropping
other edges subtracts positive semidefinite terms from the source Hessian
\(H\). The grounded tree Hessian \(T\) is positive definite, hence
\(H^{-1}\preceq T^{-1}\). Summing gradients over each child subtree
\(C_e\) gives the unique flow across its parent edge by conservation.
With edge curvature \(h_e\) this gives

\[
2(F-F^\star)=g^\mathsf{T}H^{-1}g
\le g^\mathsf{T}T^{-1}g
=\sum_e\frac{(\sum_{i\in C_e}g_i)^2}{h_e}.
\]

When a sole anchor matches exactly, the total gradient crossing its ground
edge is zero. Rooting at that site omits a zero term. Keep \(p=n\) even
then. Only a genuinely free component uses \(p=n-1\).

Choose a power of two \(Q\) clearing the binary denominators. Accumulate
\(J=2FQ^5\), \(G=gQ^4\), and \(B_e=h_e Q^3\) as integers. Sum
\(V=\sum_e\lceil 2^{96}(\sum_{i\in C_e}G_i)^2/B_e\rceil\) in
postorder, rounding **up** at each division. The scale cancels in
\(2^{43}V\le p J 2^{96}\). Exact zero gradient suffices immediately.
At zero energy all enabled squares vanish exactly. Also require finite
reported values. A loose bound is inconclusive. The tiny rational solve
(at most 16 sites and 256 active rows) can prove the actual gap or propose
a rounded optimum, which must itself pass. Recheck any changed alignment
without another replacement. Refuse an unproved component independently
of every other component's cost.

The graph proof uses linear storage and a heap for tree selection. It has
no dense site matrix or scalar gradient work cutoff. The scalar proof below
remains in use for uniform strengths and free components.

**Attainable zeros.** When every site has positive strength, including
scalar positive L2, the reference is the only possible zero. Checking this
known vector is linear in the input size and needs no search or factorization.
An outward residual interval excluding zero can rule it out early. A nonzero
rounded residual alone cannot. For example, with exact binary64 operands
\(1/2+(0.1-1)/2=0.05\). Verify all active rows exactly before returning
a copy of the reference.

Searching for missing coordinates is limited to 256 sites and 4096 active
rows. A cheap floating trial can miss a zero. If ordinary direct generation
fails with partial anchors, seed every enabled site with its reference.
For each newly reached site compute the entire endpoint as a rational,
\(w_i=w_j+(y-\beta)/\alpha\) or the reverse. Only the endpoint must round
trip exactly through finite binary64. For example, \(1+(0.1-0.5)/0.5\)
is exactly binary64 \(0.2\) although the difference alone needs more
precision. Each new site requires at most one such calculation. Check the
final vector against every enabled anchor and every active row, including
parallel edges, cycles and links between seeded regions. If this proof
fails, retain the original numerical failure. The search limits affect
recovery only.

Step 3A also applies this zero test when final C1 cannot certify a valid
converged pure ADMM iterate and replacement is permitted. Use the original
loss rows and site terms. Prove the replacement and recheck any further
gauge change without another replacement. This does not rescue invalid
inputs, failure of a required ADMM step, exhaustion, or a component with
an applicable hard row or enabled penalty. Checking a supplied candidate
with recovery disabled leaves it unchanged.

#### Proof for the scaled quadratic

This estimate applies to a scalar strength, including a locally uniform
site vector. For a nonuniform block use the grounded tree proof above.
A lower bound based only on the smallest positive strength would miss
directions supported on unanchored sites.

Let \(D\) and \(v\) be the design and variable exponents. In scaled
coordinates the objective is \(2^{-2D}F\), each free weight varies by
\(2^v\) per unit coordinate, and the gradient is
\(g=2^{v-2D}\nabla F\) on the free sites. At zero L2 the anchor is fixed.
At positive L2 all sites are free. The scaled source Hessian \(H\) is the
Gram matrix of the scaled source design. For \(S^2\le\lambda_{\min}(H)\),
\(G\ge\lVert g\rVert_2\) and \(0<L\le F\), use

\[
2^{-2D}(F-F^\star)=\tfrac12g^\mathsf{T}H^{-1}g
\le \frac{G^2}{2S^2},\qquad
G^2\le 2S^2 k\,2^{-2D} L .
\]

The second inequality is the acceptance test. Compare the scalar products
as exact dyadics, without forming a floating quotient or rounding the
allowance. This bounds every direction, including the mean for weak L2.
Assume IEEE binary operations rounded to nearest, ties to even, gradual
underflow, correctly rounded square root, and the indicated operation
order. Use binary64 with unit roundoff \(u=2^{-53}\). For the optional
wider gradient pass require binary extended or binary128 arithmetic with
the corresponding unit roundoff. Skip unsupported estimates.

- **Curvature.** Positive L2 gives \(S^2=\lambda 2^{2(v-D)}\) exactly.
  Otherwise root a maximum-bottleneck tree of the stored scaled rows at
  the anchor. Its inverse reduced incidence has one reciprocal coefficient
  per edge on each root path, up to sign. Thus the reciprocal Frobenius
  norm of this inverse bounds the stored smallest singular value from
  below. Normalize by the bottleneck, round ratios, squares, subtree
  products, sum and square root up and the final division down to get
  \(s>0\). Each stored tree magnitude \(t\ge s\) comes from a normal
  square root of positive confidence and a normal mantissa product, each
  with relative error at most \(u\). Binary scaling is exact except for
  at most \(2^{-1075}\) absolute error at underflow. The source magnitude
  is therefore at least \((t-2^{-1075})/(1+u)^2\). Apply the common
  factor \((1-2^{-1075}/s)(1-2u)\) to all stored tree rows. Adding the
  remaining rows cannot decrease curvature, so
  \(S=(s-2^{-1075})(1-2^{-52})\) suffices.
- **Energy.** Enclose both ends of each subtraction in
  \((\beta-y^{\rm obs})+\alpha(w_i-w_j)\), the multiplication and the
  addition by stepping outward after each operation. Apply the same rule
  to L2 displacements. For interval \([l,h]\) use \(\max(0,l,-h)\)
  as a lower magnitude. Round the nonnegative mantissa products and
  alignment to a common block exponent down. A block of \(m\) terms
  needs at most \(m\) additions along any reduction path. Subnormal sums
  are exact on the binary grid. Multiplying the computed sum by
  \(1-mu\le(1+u)^{-m}\) gives a lower bound. For upper reductions
  divide by \(1-mu\le(1-u)^m\) and round up. Apply the energy exponent
  and half factor exactly, add disjoint block bounds exactly and stop
  once sufficient. Unsupported or unvisited terms contribute zero to
  the lower bound.
- **Gradient.** Multiply residual intervals outward by the source
  coefficients and confidences, reverse endpoints for negation and
  include the L2 gradient. For \(d\) additions at a site let \(M\)
  sum the largest endpoint magnitudes and \(\widehat M\) be its computed
  value. Each endpoint error and the error in \(\widehat M\) are at
  most \(\gamma_d M\), where \(\gamma_d=du/(1-du)\). Hence
  \(2du\,\widehat M\) covers either error for \(du\le1/4\). Round the
  allowance, coordinate bounds, binary scaling, conversion and normalized
  Euclidean norm outward. If necessary refine with wider arithmetic and
  then bounded exact dyadic accumulation. For the latter, an integer
  square root rounds the exact norm up in units of its binary64 spacing.
  Reuse the energy bounds across estimates. Only unresolved candidates
  within private work limits need an exact energy evaluation or the
  tiny continuous solve. Sparse certification needs no dense site matrix
  outside that bounded helper.

This completion amendment supersedes the earlier path-specific acceptance
wording in this ADR wherever that wording gave guarded normal candidates a
stronger forward certificate than augmented or sparse candidates, treated
numerical zero as a complete proof, or allowed private helper thresholds to
change success semantics. Solver and linear-backend selection are recorded
separately in ADR 0008.

### Compatibility

No legacy objective-scaling mode, compatibility flag, deprecated formula, or
alternate convention is provided. These corrections precede v0.8 release.
Ordinary direct dense and direct sparse squared-loss/L2 fitted weights remain
unchanged because their normal system already used
\(L_{\mathrm{obs}}+\lambda I\).
Reported mismatch and L2 values adopt the coherent half-factor convention.
ADMM solutions may change where the earlier relative scaling was inconsistent.

## Consequences

- Direct evaluation, result breakdowns, reports, scalar proximal derivatives,
  and all solver backends describe the same objective.
- Large-delta Huber and squared loss agree in their shared quadratic region.
- Reciprocal penalties are finite and convex below `epsilon`, with honest
  branch derivatives.
- Zero-strength penalties are safe no-ops across evaluation, graph structure,
  operator availability, and backend selection.
- Hard-bound status is scale-aware, and reports expose the tolerance used.
- A hard conflict certifies a contradiction for every weight vector that
  could pass the rounded measurement checks. An inconclusive precheck
  leaves feasibility undecided.
- Successful solver metadata implies a finite reported soft objective.

### Known implementation limitation at extreme separations

Take points `(0, 0)` and `(2.0**-530, 0)`, a fractional target of `0.5`,
unit confidence and squared loss. The stored squared distance is
\(2^{-1060}\). The working slope \(2^{1059}\) overflows binary64.
For equal finite weights the contrast is exactly zero. Evaluation, the
breakdown and trial result construction now preserve that zero before
any integer-ratio conversion of the slope
([#230](https://github.com/DeloneCommons/pyvoro2/issues/230)).
The objective is zero at the midpoint and `1/32` for a target of `0.25`.
A successful fit still requires finite slopes on positive-confidence
loss rows. A finite position loss uses the stored distance independently.

**Remaining limitation.** With the same midpoint data and unequal weights
`[2.0**-1060, 0.0]`, `problem.evaluate_objective(weights)` can still raise
`OverflowError` when the exact fallback encounters the infinite slope.
The same applies to the breakdown and trial result construction with
`canonicalize_gauge=False`. A disabled mismatch contributes zero.
Inverse observations retain their existing input policy. The working
map and the availability of descriptive diagnostics remain separate.

## Alternatives considered

### Preserve the old squared-loss and L2 report scaling

Rejected because it would keep Huber and squared loss relatively inconsistent
or require a second convention in ADMM and downstream reports.

### Add a legacy scaling switch

Rejected because v0.8 has not been released, the previous behavior was
internally contradictory, and a compatibility mode would make every future
objective consumer carry both formulas.

### Keep reciprocal clipping and set its derivatives to zero

Rejected because a flat plateau removes boundary repulsion exactly where it is
most needed. The tangent continuation is finite, convex, and preserves the
value and slope at `epsilon`.

### Expose a public hard-tolerance option

Rejected for this correction. One shared roundoff classification policy is
needed; configurable solver convergence tolerances already serve a different
purpose.
