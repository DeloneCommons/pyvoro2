# Inverse fitting from separator observations

Consider a power diagram with fixed sites and unknown weights. Suppose that the
available data do not describe complete cells. Instead, they specify where the
separator should lie for selected pairs of sites. The inverse problem is to find
one set of site weights that reconciles these local observations.

The central reduction is simple: the position of one pairwise separator
determines one difference of weights. A collection of observations therefore
becomes a graph of desired weight differences. Exact compatibility is a cycle
condition on that graph; noisy fitting leads to a gauge-aware graph-Laplacian
problem. Geometric realization remains a separate question because a third site
may block a pair even when its requested separator equation is fitted exactly.

The current Python API stores these data in `SeparatorObservations`. This page
uses the same term **separator observations** while stating the main
mathematical ideas independently of API details.

## Observation model for one pair

Fix site \(i\) and one selected image \(q_j\) of site \(j\). In a nonperiodic
domain, \(q_j=p_j\). Define

\[
\Delta_{ij}=q_j-p_i, \qquad d_{ij}=\lVert\Delta_{ij}\rVert>0,
\]

and parameterize the connector line by

\[
x(t)=p_i+t\Delta_{ij}.
\]

The pairwise separator meets this line where the two power distances agree.
Solving the resulting scalar equation gives the normalized connector coordinate

\[
t_{ij}=\frac12+\frac{w_i-w_j}{2d_{ij}^2}.
\]

The intersection always exists on the connector line, although it need not lie
between the two sites. If the observation is the signed distance from site
\(i\) along that line, write

\[
s_{ij}=d_{ij}t_{ij}
=\frac{d_{ij}}2+\frac{w_i-w_j}{2d_{ij}}.
\]

Both conventions, and any affine reparameterization of them, can be written as

\[
y_r=\beta_r+\alpha_r(w_{i_r}-w_{j_r}),
\qquad \alpha_r\ne 0.
\]

Thus observation \(r\) implies the desired weight difference

\[
z_r^{\mathrm{obs}}
=\frac{y_r^{\mathrm{obs}}-\beta_r}{\alpha_r}.
\]

The data are local, but the same site weight appears in every observation that
touches that site. Global consistency is therefore a graph problem.

## Compatibility on an observation graph

The simplest nontrivial example has three sites. If observations prescribe the
differences \(z_{12}\), \(z_{23}\), and \(z_{31}\), then any global weight vector
must satisfy

\[
z_{12}+z_{23}+z_{31}=0.
\]

A nonzero sum means that the three local requirements cannot all come from one
set of weights. The same principle holds on every cycle of a larger observation
graph.

Formally, create one graph vertex per site and one oriented edge per observation.
Parallel edges are retained, so repeated measurements and different periodic
images of the same site pair remain distinguishable. Let \(B\) be the
vertex-edge incidence matrix, with the column for observation \(r\) equal to
\(e_{i_r}-e_{j_r}\). Exact compatibility is the linear system

\[
z^{\mathrm{obs}}=B^\mathsf{T}w.
\]

The observations are compatible if and only if their signed sum vanishes around
every cycle of the observation multigraph. Equivalently,
\(z^{\mathrm{obs}}\) lies in the image of \(B^\mathsf{T}\), or is orthogonal to
the graph cycle space.

Keeping parallel edges is mathematically important. In a periodic problem, two
observations may refer to different images of the same site pair. They still
constrain the same weight difference, and together they form a two-edge cycle
whose consistency would be hidden by a simple unlabelled pair set.

## Identifiability, global gauge, and component offsets

Only observations with positive confidence contribute to the objective and
identify differences. These observations define the **effective observation
graph**.

A zero-confidence observation is still a distinct row of the resolved data and
a distinct column of the full incidence matrix. Its effective weight is zero,
however, so it contributes neither to the Laplacian nor to its right-hand side
and cannot connect effective components.

Within one connected effective component, all relative weights are determined
by exact compatible data. One additive constant per component remains
unobserved. When the effective graph is connected, that constant is exactly the
global additive gauge of the complete power diagram.

When the effective graph has several components, the interpretation is more
subtle. One common shift of all sites is still harmless geometric gauge, but the
additional relative offsets between components are not determined by the
separator data and may change the full tessellation. A solver may choose a
canonical centering or align components to a reference, but that choice is a
policy or prior, not information recovered from the disconnected observations.

## Noisy observations and the Laplacian estimator

Let \(c_r\ge 0\) be the confidence assigned to observation \(r\). The
quadratic estimator minimizes mismatch in one loss unit. In the following
system \(y_r^{\mathrm{obs}}\) is the target in that unit, with corresponding
slope and offset. The source measurement is the default. Changing the loss
unit keeps the original confidence and can change the optimum.

\[
\min_w \frac12\sum_r
c_r\left(y_r^{\mathrm{obs}}-
\beta_r-\alpha_r(w_{i_r}-w_{j_r})\right)^2.
\]

Define

\[
\rho_r=c_r\alpha_r^2,
\qquad
q_r=c_r\alpha_r(y_r^{\mathrm{obs}}-\beta_r),
\qquad R=\operatorname{diag}(\rho_r).
\]

After converting observations to implied differences, the same problem is

\[
\min_w \frac12\left\|R^{1/2}
(B^\mathsf{T}w-z^{\mathrm{obs}})\right\|_2^2.
\]

Its normal equations are

\[
Lw=Bq,
\qquad L=BRB^\mathsf{T}.
\]

The equality \(q=Rz^{\mathrm{obs}}\) is algebraically valid, but numerical
implementations construct \(q_r\) directly. An implied difference may overflow
even when \(c_r\alpha_r(y_r^{\mathrm{obs}}-\beta_r)\) is finite, so
`z_obs` is diagnostic data rather than a required normal-equation
intermediate.

The matrix \(L\) is the weighted graph Laplacian of the effective observation
graph. Its nullspace consists of vectors that are constant on each connected
component, so one explicit alignment condition is required per component.
After those conditions are chosen, the quadratic fit is unique.

The fitted edge differences are the weighted projection of the observed edge
data onto the space of compatible differences. This interpretation separates
two useful diagnostics:

- **measurement-space residuals**, expressed in the units of the observed
  separator positions;
- **difference-space residuals**, expressed as errors in the implied values of
  \(w_i-w_j\).

Write the measurement error as \(e_r=\beta_r+\alpha_r w_{i_r}-
\alpha_r w_{j_r}-y_r^{\mathrm{obs}}\). The algebraic diagnostic is
\(g_r=(y_r^{\mathrm{obs}}-\beta_r)/\alpha_r-w_{i_r}+w_{j_r}=-e_r/\alpha_r\).
Subtracting two displayed differences can erase \(g_r\). For example, with
unit separation, a fraction target of one and weights \(1,2^{-55}\), both
differences round to one while \(g_r=2^{-55}\).

The weighted sum \(\sum_rc_r e_r^2\) uses the original confidence.
Rounding \(\sqrt{c_r}\) first can change a range decision. For \(n\)
rows and largest finite binary64 value \(M\), the weighted norm is in range
through \(M^2\) for the sum, its RMSE through \(nM^2\). The same principle
applies to the unweighted RMS of each error and the mean of \(|g_r|\).
A row outside the range can still contribute to a finite mean. In particular
\(2M-1\) and zero have a mean absolute error of \(M-1/2\).

For reference power weights \(w^{\mathrm{ref}}\) and nonnegative site
strengths \(\lambda_i\), add the site energy

\[
\frac12\sum_{i:\lambda_i>0}\lambda_i(w_i-w_i^{\mathrm{ref}})^2.
\]

Each site contributes once, regardless of the number of incident
observations or periodic images. A scalar strength gives the same
coefficient to all sites. An omitted reference means zero in the energy.
With \(\Lambda=\operatorname{diag}(\lambda_i)\), the normal system becomes

\[
Aw=b,\qquad A=L+\Lambda,\qquad b=Bq+\Lambda w^{\mathrm{ref}}.
\]

For any vector \(x\), the quadratic form \(x^\mathsf{T}Ax\) is the
sum of the edge terms \(\rho_r(x_{i_r}-x_{j_r})^2\) and the site terms
\(\lambda_i x_i^2\). All are nonnegative. A null vector must therefore
be constant on each positive-confidence component and zero throughout
any component with a positive site strength. The nullity counts the
unanchored components, including isolated sites. This argument concerns
the mathematical matrix. A small diagonal contribution can disappear
on conversion to a rounded matrix.

Within a coupled block, fix the differences by writing \(w_i=u_i+t\).
When at least one strength is positive, minimizing over \(t\) gives

\[
t^\star=\frac{\sum_{i:\lambda_i>0}\lambda_i(w_i^{\mathrm{ref}}-u_i)}
                {\sum_{i:\lambda_i>0}\lambda_i}.
\]

A single anchor fixes only the common offset. Several anchors can change
the fitted differences. For example, two positive strengths and zero
references give a minimum cost of
\(\lambda_1\lambda_2(w_1-w_2)^2/[2(\lambda_1+\lambda_2)]\) at fixed
contrast. Prior information adds no observation edges. For disconnected
data, a positive strength in every informative component suffices to
determine all relative offsets in the quadratic objective.

## Robust losses and regularization

The graph structure does not depend on squared loss. Convex edge-separable
losses, such as the Huber loss, can reduce the influence of outlying separator
observations while retaining the same site-difference model.

Regularization may stabilize weakly informed problems or choose among
unidentified component alignments. It also adds information to the estimation
problem. A solution selected by a reference or penalty should therefore be
reported as such, rather than described as uniquely identified by the separator
observations alone.

For the residual in the loss unit

\[
e_r(w)=\beta_r+\alpha_r(w_{i_r}-w_{j_r})-y_r^{\mathrm{obs}},
\]

and confidence \(c_r\), the implemented mismatch contribution is
\(\sum_r c_r\ell(e_r)\). Confidence multiplies only this mismatch term. It
does not multiply scalar penalties or hard restrictions. The two mismatch
losses are

\[
\ell_{\mathrm{sq}}(e)=\frac12e^2
\]

and

\[
\ell_\delta(e)=
\begin{cases}
\frac12e^2, & |e|\le\delta,\\
\delta\left(|e|-\frac12\delta\right), & |e|>\delta.
\end{cases}
\]

Thus a Huber model with every residual in the quadratic branch is exactly the
squared-loss model. The site energy has gradient
\(\Lambda(w-w^{\mathrm{ref}})\) and Hessian contribution \(\Lambda\).
A zero-strength reference contributes nothing to the objective. It can
still help choose the representative of an unanchored block.

Evaluation preserves the same formulas at extreme binary64 scales. A
zero-confidence row returns exact zeros before its residual is formed.
Positive confidence is applied in a scale-safe order before squaring. In
particular, the quadratic scale uses
\(\sqrt{c_r}\sqrt{1/2}\), rather than first halving \(c_r\), so the minimum
positive binary64 confidence remains effective. Huber evaluates only the
active branch. Omit a disabled site before subtracting the reference.
Scale the remaining differences before a stable sum-of-squares reduction.
These rules preserve finite weighted values without clipping genuinely
non-representable results.

The residual is evaluated directly as the complete affine combination
\(\beta+\alpha w_i-\alpha w_j-y^{\mathrm{obs}}\). It is not reconstructed by
subtracting the target from a stored prediction. Consequently, a prediction
that lies outside binary64 range may be non-finite while a cancellation with
the target leaves a finite, reportable residual and mismatch value. Mismatch
evaluation also applies confidence and the loss scale directly to the complete
affine combination, so a finite weighted objective does not require the
unscaled residual itself to fit binary64. The Huber linear expression is
evaluated as one scaled combination rather than as the difference of two
potentially overflowing terms. Ordinary rows use vectorized arithmetic; rows
whose forward-error bound exceeds
\(64\epsilon_{64}\) times their result magnitude use vectorized error-free
product/sum compensation. Every raw compensated product must have normal-range
exponent margin; otherwise the row takes the exact binary64-input fallback
before that product is executed. The ordinary pass reuses its affine products
and one forward-error calculation. A representable compensated residual and
its squared mismatch share the same rounded residual, while exact exceptional
rows and non-representable residuals form the objective from the exact affine
operands. This conditioning criterion resolves the same relative scale as the
hard-row policy and preserves finite destructive cancellation before errors
become material to that policy.

The existing soft-interval strength \(s\) means

\[
s\left(\max(a-y,0)^2+\max(y-b,0)^2\right),
\]

and the existing exponential-boundary strength means

\[
s\left[
\exp\left(\frac{a+m-y}{\tau}\right)
+\exp\left(\frac{y-(b-m)}{\tau}\right)
\right].
\]

These terms do not acquire a one-half factor. For reciprocal repulsion, define
the contribution from one inward boundary distance \(d\) as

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

The full interval contribution is \(q(y-a)+q(b-y)\). The tangent continuation
is finite and convex below \(\epsilon\). Value and first derivative are
continuous at \(\epsilon\), where the linear branch applies. At \(m\), the
inactive branch applies: value is continuous, but the derivative jumps, so the
activation point has no unique derivative.

Value, first derivative, and second derivative share the same branch
classification but are evaluated separately. Scale-safe reciprocal products
avoid first forming \(d^2\), \(d^3\), or \(\epsilon^2\), including for valid
very small parameters.

For a positive soft-interval strength, the active-boundary displacement is
scaled before its square is formed, and its first derivative is evaluated as a
scaled difference. Reciprocal quotient differences and continuation terms are
likewise combined before binary64 range conversion. These evaluation choices
preserve the formulas above; they do not clip true extended-real results.
Objective evaluation derives soft and reciprocal boundary distances directly
from the complete affine prediction formula and the boundary. It therefore
does not require the separately stored public prediction to be representable.
When a rounded inward distance is not safely separated from \(\epsilon\) or
\(m\), reciprocal branch selection uses the exact binary64 operands for scalar
and complete-affine expressions. Thus rounding a distance onto a branch
boundary cannot silently deactivate a value or its derivatives.
The exact exceptional conversion for an objective returns infinity on genuine
range overflow. It is intentionally distinct from the finite saturation used
only to approximate tolerance-expanded hard-bound endpoints.

A zero-strength scalar penalty is absent. Its value and derivatives are
exactly zero without evaluating its exponential, reciprocal, or other branch
expressions; it does not affect graph coupling, backend selection, or the
quadratic operator.

A single fixed normal system represents squared mismatch in the loss unit plus
optional L2 regularization. Hard intervals and equalities restrict its feasible
set but do not change the quadratic objective matrix; their constrained optimum
need not satisfy the unconstrained normal equation. Huber mismatch and
additional scalar penalties are not, in general, represented by the same fixed
Laplacian system.

Numerically, the scaled weighted least-squares form is the canonical solver
model. For one component, its observation rows are

\[
\sqrt{c_r}\,\alpha_r(e_{i_r}-e_{j_r})^\mathsf{T}w
=\sqrt{c_r}(y_r^{\mathrm{obs}}-\beta_r),
\]

and each positive strength adds a row
\(\sqrt{\lambda_i}w_i=\sqrt{\lambda_i}w_i^{\mathrm{ref}}\).
The direct augmented solve avoids explicitly squaring its condition number.

The implementation applies exact power-of-two scales to the component variables
and objective rows before assembling the design. It also keeps the high and low
parts of each target offset \(y_r^{\mathrm{obs}}-\beta_r\) as separate
right-hand-side contributions. Consequently, a minimum-positive confidence or
L2 strength is not erased merely because another row is much larger. A
mathematically nonzero term that cannot be represented in the scaled binary64
system produces a structured numerical failure rather than a modified
objective.

For an unregularized component, the internal gauge fixes the site with the
largest scaled weighted degree and solves the remaining contrasts. The result is
then shifted uniformly to the documented public gauge. This preserves the
separator in exact arithmetic. Rounding the shifted weights or evaluating
their affine prediction can change the binary64 result.

With a single anchor, one can set that site's weight to its reference
and solve for the contrasts. With several anchors, center the variables
using the enabled references. Recover the minimizing translation for the
computed contrasts before testing the actual rounded values. A small
objective gap by itself can leave a large offset error for weak anchors.

The augmented design remains the authoritative representation. For ordinary
components with a conservative design-condition bound comfortably below the
binary64 normal-equation limit, the direct solver may try a guarded dense or
sparse normal-system candidate for performance. It uses the same component
scales and split right-hand side, and it is accepted only after the same
source-objective gap check. Assembly, solve, or certification
failure falls back to the unsquared augmented system.

Outside that guarded path, dense components use a QR solve with an SVD rank and
condition estimate. High-condition designs also compare iterative refinement
with a rank-revealing truncated candidate and retain truncation only when an
accurately evaluated augmented residual is smaller. Sparse components solve the
unsquared augmented problem through a sparse KKT factorization and retain the
incidence structure without a dense site matrix. Neither candidate path changes
linear backend at a site-count threshold. ADMM uses the selected dense or
sparse prepared weight system for every iteration. Explicit ADMM on squared
mismatch plus optional L2 still performs ADMM, and its final iterate must pass
the common quadratic certificate.

Consider an unconstrained squared-loss component with \(n\) sites and
optional L2 regularization. Let \(F(w)\) be its exact half-weighted sum
of squares, including L2, evaluated on the returned binary64 weights
and stored binary64 coefficients. Let \(F^\star\) denote the continuous
minimum. The dimension \(p\) modulo free offsets is \(n-1\) without
an anchor and \(n\) otherwise. After scale reversal, gauge restoration
and any replacement or alignment, success requires proof that

\[
0\le F(w)-F^\star\le U\le \max(1,p)\,2^{-43}F(w).
\]

Rounding individual contributions can inflate even a normal total.
Conversely, a positive energy can round to zero. At exact zero, every
positive-confidence affine residual must vanish and every site of positive
strength must equal its reference. For positive energy one can
bound the right side from below by enclosing each source residual,
taking the smallest magnitude in the enclosure and rounding each
nonnegative contribution and its reduction downward.

With nonuniform strengths, a lower bound based only on the smallest
positive strength can miss directions concentrated on unanchored sites.
For an anchored component with Hessian \(A\), connect each positive-strength
site to a fixed ground node with edge weight \(\lambda_i\). Retain a
spanning tree and let \(T\) be its grounded Laplacian. Dropping nonnegative
edge energies gives \(0\prec T\preceq A\). Thus for \(g=\nabla F(w)\),

\[
2(F-F^\star)=g^\mathsf{T}A^{-1}g\le g^\mathsf{T}T^{-1}g.
\]

The right side is a sum over tree edges. Each term is the square of the
gradient sum below that edge divided by its weight. This gives a bound
directly from source operands without forming a dense inverse.

For uniform positive strength \(\lambda\), the scaled
\(\sqrt{\lambda}I\) block gives a singular-value lower bound. Without L2,
root a maximum-bottleneck spanning tree at the gauge anchor. The path
structure of its inverse reduced incidence \(P^{-1}\) gives the bound
\(\sigma_{\min}\geq 1/\lVert P^{-1}\rVert_F\).
Write \(f(x)=2^{-2D}F(w)\) in the scaled coordinates \(x\),
where each residual row has been multiplied by \(2^{-D}\). Combining the
curvature bound with a bound on the scaled gradient gives
\[
f(x)-f(x^\star)\leq
\frac{\lVert\nabla f(x)\rVert_2^2}
     {2\sigma_{\min}^2}.
\]
Both the gradient and the singular value must refer to the same scaled
source problem. A uniform positive strength bounds the unscaled
curvature. Without L2, the tree bound must account for rounding the row
coefficients. The gradient upper bound starts with binary64 intervals,
can use supported wider arithmetic and may finally use a bounded exact
dyadic accumulation. The comparison uses exact scalar products, including
the power-of-two change of objective scale. The
[certification argument](../development/decisions/0007-separator-objective-contract.md#proof-for-the-scaled-quadratic)
gives the rounding assumptions.
Bounded exact binary64-input helpers may improve a candidate or tighten its
gradient bound, but are not an unbounded production matrix solver and do not
change the meaning of success above a helper threshold. If a material weak term
or the continuous optimum cannot be represented accurately by the public
binary64 weight vector, the solver returns ``numerical_failure`` instead of a
false ``optimal`` result.

For a bounded small component, exact rational arithmetic may compute both the
continuous optimum and the exact source-objective gap of a binary64 candidate.
This is a tighter implementation of the same continuous forward-gap
certificate, not a change of optimization domain. Rounding each coordinate of
the exact optimum independently does not in general minimize a coupled
quadratic over the binary64 lattice. Accordingly, an exactly zero continuous
optimum is successful only when the returned binary64 weights make every
source-objective term exactly zero; otherwise the representability limitation
is reported as ``numerical_failure``.

The optional direct warm start for a nonquadratic ADMM problem is only an
acceleration. Supported numerical failure falls back to the reference or zero
seed. The starting vector also participates in
[Huber candidate selection](#huber-loss-after-a-component-shift).

Well-conditioned normal right-hand sides, operator products, and
mismatch-only weighted averages use vectorized arithmetic under the same
\(64\epsilon_{64}\) relative forward-error target as complete affine
evaluation. Nearly balanced
opposite-sign averages, same-sign barycentric forms that lose a small weighted
contribution, sufficiently imbalanced positive weights, normalized weights that
would underflow, and mixed-sign incidence sums that fail the relative
forward-error criterion use exact finite-input exceptional fallbacks. Product
range checks use operand exponents to route potentially subnormal
multiplication through exponent-scaled arithmetic without globally suppressing
underflow. Complete sum-of-products evaluation also prevents a finite nonzero
term that rounds to zero in isolation from disappearing before aggregation.
The Huber linear proximal displacement similarly evaluates its confidence,
threshold, and ADMM denominator as one ratio-product rather than first forming
the reciprocal denominator. Huber proximal branch selection evaluates the
unnormalized lower and upper optimality tests as complete sum-of-products
expressions, avoiding comparisons with rounded
target-plus-or-minus-threshold values. Exceptional tests retain their exact
sign even when their nonzero magnitude lies below binary64 range. Direct Huber
values and derivatives classify the complete residual against both threshold
boundaries by the same exact-sign rule. Descriptive summaries use
[separate range comparisons](../development/decisions/0007-separator-objective-contract.md#descriptive-range-217)
before rounding.

### Huber loss after a component shift

Two fits can meet the same stopping tests yet report very different
positive losses. Consider two fractional observations \(m-h,m+h\) with
equal confidence \(c\). In the quadratic part of the Huber loss, a
boundary at fraction \(p\) has cost

\[
J(p)=c\big((p-m)^2+h^2\big).
\]

Take \(m=1/2+2^{-23}\), \(h=2^{-33}\) and site distance \(2^{-16}\).
The weights \(0,-2^{-54}\) give \(p=m\). Adding the same number to
both weights preserves the difference in exact arithmetic. Adding
\(-1/2\) in binary64 rounds both to \(-1/2\). The prediction moves by
only \(2^{-23}\), but that is \(1024h\), so the loss grows by a factor
of \(1\,048\,577\). Evaluate residuals and loss from the full affine
expression with the stored coefficients. Subtracting a target from a
rounded prediction can hide an error or reverse the ranking of two fits.

A disconnected component without an L2 anchor uses its reference mean
or zero. The convention keeps the NumPy mean when finite and uses a safe
fallback if the reduction overflows. For example, the alternative pair
\((-1/2+2^{-54},-1/2)\) has exact mean \(-1/2+2^{-55}\), yet its computed
mean is \(-1/2\). It preserves the fitted difference and repeating the
alignment leaves it unchanged.

Without active scalar penalties or hard bounds, the solver tracks the
lowest computed Huber-plus-L2 cost from the warm start onward. It keeps
the first vector at that cost. For finite costs, call \(x\) materially
better than \(y\) when

\[
y-x>64\epsilon_{64}\max(|x|,|y|),\qquad \epsilon_{64}=2^{-52}.
\]

On a converged free Huber component, three cases matter.

- **Last iterate.** Returning it requires a primal check after alignment.
  In each unit the test uses the complete affine residual against the final
  auxiliary values and the larger of the prediction and auxiliary norms.
  The dual test depends on unchanged auxiliary state.
- **Retention.** If the stored cost is zero or materially better than the
  last cost, the solver selects the stored vector. Its cost must stay
  finite without a material increase. A computed zero must stay zero,
  even if a positive loss rounded to zero. A distinct earlier vector is
  checked against its own cost alone because the final auxiliary values
  belong to another iterate. When retention selects the last vector
  itself, both protections apply.
- **Positive tie.** If tracking is enabled and retention did not apply,
  the last and lowest costs must be exactly equal, finite and positive
  before a required mean shift to allow a retry. The ordinary aligned
  cost must be finite and materially worse.

The retry first subtracts the smallest stored weight from every entry,
then tries the largest instead. Each trial applies the same mean shift.
One starts from nonnegative values, the other from nonpositive values.
This changes where rounding occurs without choosing a starting value by
site number. A proposal must be finite, have the prescribed computed mean
and survive repeated alignment unchanged. Every difference to one fixed
site must agree exactly with the corresponding difference of the stored
vector. This proves a common translation even when the last iterate
differs slightly from that vector. A proposal must pass the terminal
checks. Its finite cost must improve materially on the current winner
(initially the ordinary output) without a material increase over the
stored cost. Ties keep the first winner.

The retry can rescue a failed primal check. All applicable hard rows and
the assembled result must still pass their checks, including conversion
to radii. If the replacement fails there, the solver can rebuild the
ordinary fit only if all its components passed. Rejecting every material
increase would lose valid fits even when no allowed pair has a lower loss.
The two trials can miss better placements, and order effects can remain.
The comparison gives no Huber objective-gap certificate. The C1 bound
above applies only to eligible squared-loss components, even when a
Huber fit happens to stay in its quadratic branch.

### Certified scalar proximal coordinates

For a fixed ADMM measurement coordinate, the implemented scalar problem is

\[
\min_{a\le y\le b}
c\,\ell(y-y^{\mathrm{obs}})
+\sum_p p(y)+\frac{\rho}{2}(y-v)^2,
\qquad \rho>0.
\]

The positive quadratic makes this objective strongly convex and coercive, so
it has one continuous minimizer on bounded, equality, one-sided, and fully
unbounded domains. The scalar solver represents the one-sided derivative as
\([\hat g_-,\hat g_+]\). If \(S\) bounds the magnitude of its evaluated
contributions and \(E\) is their floating evaluation allowance, it widens the
interval to \(G_-=\hat g_--E\), \(G_+=\hat g_++E\) and uses

\[
\tau_{\mathrm{KKT}}
=8\operatorname{ulp}(0)+64\epsilon_{64}S.
\]

The interior residual is \(\max(G_-,-G_+,0)\). At a lower endpoint it is
\(\max(-G_+,0)\), and at an upper endpoint it is
\(\max(G_-,0)\). A successful point must put that residual within the
non-configurable tolerance. Reciprocal margin activations use their convex
subgradient intervals: \([-s/m^2,0]\) at the lower activation and
\([0,s/m^2]\) at the upper activation.

Exact rational breakpoint locations cover Huber thresholds, soft boundaries,
reciprocal epsilon and margin transitions, and finite hard bounds. If a real
breakpoint is not binary64, both neighboring floats are checked. The solver
first checks endpoints, the vectorized mismatch-only candidate, and those
breakpoint candidates. It then maintains a certified negative-left,
positive-right derivative bracket. Safeguarded Newton is confined to one
smooth piece; otherwise ordered-binary64 bisection guarantees a new float.
Exponential contributions use a common signed-log scale, so raw individual
overflow does not turn a meaningful derivative sign into `nan`.

Success requires an equality certificate, a point-KKT certificate, or
localization between adjacent feasible binary64 values with the required
opposite derivative signs. The selected point, its feasible `nextafter`
neighbors, finite bounds, and breakpoint candidates are compared through the
authoritative objective before return. Reaching an expansion or iteration
limit is never success. An uncertified coordinate becomes the existing
structured `numerical_failure`, including row and last-certificate evidence;
an attempted but failed proximal update is not counted as a completed ADMM
iteration.

## Hard interval and equality restrictions

In exact real arithmetic, an admissible interval in measurement space,

\[
a_r\le y_r\le b_r,
\]

can be converted, with the orientation of \(\alpha_r\) taken into account, into
a bound on one weight difference:

\[
\ell_r\le w_{i_r}-w_{j_r}\le u_r.
\]

Each upper or lower bound is a directed difference inequality. This exact
system has a real solution if and only if its directed graph contains no
negative cycle. A cycle's differences telescope to zero. A negative sum
of edge costs would require zero to be strictly negative. Conversely,
shortest paths from a virtual source supply real potentials when there
is no negative cycle.

Floating-point hard-bound classification uses a scale-aware roundoff policy,
separate from solver convergence tolerance. For lower bound \(a_r\), prediction
\(y_r\), upper bound \(b_r\), and binary64 machine epsilon
\(\epsilon_{64}\), define

\[
v_r=\max(a_r-y_r,\ y_r-b_r,\ 0),
\]

\[
t_r=10^{-12}
+64\epsilon_{64}\max(|a_r|,|y_r|,|b_r|).
\]

The row is satisfied exactly when \(v_r\le t_r\). A row containing a
non-finite bound or prediction is never satisfied.

ADMM projects onto the accepted interval of rounded measurements.
Original bounds determine raw violations and tolerances. The scale-safe
relative product can round away next to the absolute term for subnormal
inputs. The nominal public difference bounds translate the accepted
measurement endpoints through the affine law. Since rounding the two
products and their sum can depend on a common shift, imposing the
nominal bounds exactly may remove valid vectors.

The public precheck therefore uses **necessary outer bounds**. For
original bounds \([l,h]\), let \(B=\max(|l|,|h|)\), \(u=2^{-53}\),
\(K=1+8u\), \(A=\operatorname{float}(10^{-12})\) and \(R=2^{-46}\).
If a rounded prediction \(y\) passes, its distance to \([l,h]\) is
at most \(D=K(A+RB)/(1-KR)\). For the stored coefficients the real
affine value differs from \(y\) by at most \(256u\max(A,|y|)\).
With \(E=256u(B+D)\), every passing vector therefore satisfies

\[
l-D-E\le\beta_r+\alpha_r(w_{i_r}-w_{j_r})\le h+D+E.
\]

[ADR 0007](../development/decisions/0007-separator-objective-contract.md)
derives the bounds for ordinary, compensated and exact-input prediction.
For finite \(\alpha_r>0\), translate each side into an upper bound on
a directed difference using exact rational inputs. Round each cost up
and check it against that quotient. An unsupported direction contributes
no edge. All hard rows remain in the solve, even at zero confidence.

Bellman–Ford operates on this single graph with exact integer path
lengths in units of \(2^{-1074}\), without another tolerance. A checked
negative cycle proves infeasibility for the rounded predicate. Its terms
export the actual conservative bounds, possibly different from nominal
differences. For \(w_i-w_j\le c\) the cost from \(j\) to \(i\) is \(c\).
For \(w_i-w_j\ge c\) the cost from \(i\) to \(j\) is \(-c\).
If no contradiction is proved, `hard_feasible=True` leaves feasibility
undecided. A technical omission or failed recovery then adds one warning.
Ordinary uncertainty leaves the precheck silent.

Reports retain the maximum raw violation and separately expose the maximum
tolerance actually used. A hard-constrained solver requires primal/dual
convergence and checks each row again on the final weights after any gauge
change. The two maxima alone cannot certify all rows.

## Algebraic fitting and geometric realization

The affine observation law concerns the separator of two sites considered as a
pair. It does not guarantee that the same pair is a boundary in the complete
power diagram. A competitor can block the pair, one endpoint cell can be empty,
or a different periodic image can be realized.

The computational workflow therefore has four distinct layers:

1. **fixed-observation fit:** reconcile the requested weight differences;
2. **forward realization:** compute the power diagram from the fitted weights;
3. **boundary matching:** compare requested pairs and image shifts with the
   realized boundaries;
4. **optional outer refinement:** revise the active observation set and refit.

A fit may be algebraically excellent and geometrically unsupported. Conversely,
a realized pair may be absent from the observation set. Both outcomes are
scientifically meaningful and should remain visible in the result.

## Periodic image bookkeeping

A row-basis lattice \(A\) and original source sites define the connector
\(\delta^*=p_j-p_i+sA\), with integer row coefficient \(s\). Numerical
separator geometry uses its componentwise rounded view \(\delta\), then
\(d^2=\delta\cdot\delta\) and \(d=\sqrt{d^2}\). Exact image selection compares
\(\|\delta^*\|^2\); that exact key and the squared norm of the rounded view
can differ. Snapping source coordinates before choosing an image changes the
mathematical problem, including a unique minimizer near a half-period tie.

A periodic observation refers to one selected image of the second site. The
realization layer should therefore distinguish four outcomes:

- the requested image is realized;
- the same site pair is realized only through another image;
- the pair is not realized;
- one or both endpoint cells are empty.

Silently replacing the requested image by the nearest or currently realized
image changes the observation. Such a change may be offered as an explicit
repair strategy, but not as a hidden fallback.

Numerical preparation introduces another reference. Let \(v_i\) denote
submitted native coordinates, \(K_i\) preparation coefficients in source row
order, \(L\) the actual represented native lattice, and \(a_i\) stored native
anchors from the same operation. The effective family
\(E_i=v_i+K_iL\) need not equal source Cartesian geometry. When the relative
difference satisfies

\[
(v_j-v_i)-(a_j-a_i)=hL,\qquad h\in\mathbb Z^d,
\]

an observed anchor-relative label \(c\) corresponds to
\(s_{\mathrm{eff}}=c-K_j+K_i-h\), because
\(E_j-E_i+s_{\mathrm{eff}}L=a_j-a_i+cL\). For rectangular or lower triangular
\(L\), exact divisibility and reverse-axis substitution decide membership;
tolerance-based nearest-integer attribution is unnecessary. Missing evidence or
nonmembership prevents the comparison rather than proving another image.
Reversal negates every relative coefficient. This convention aligns the labels
of observed numerical contacts; it does not prove source-facet completeness,
exact weight equivalence, or the history of native insertion.

## Connector visibility and clearance

Full boundary realization is a global tessellation question. The manuscript
also studies a narrower local diagnostic: whether the connector line passes
through the relative interior of the pair face.

Let \(x_{ij}(w)\) be the connector-separator point. For each competitor
\(k\ne i,j\), define its slack at that point by

\[
g_{ijk}(w)=\pi_k\bigl(x_{ij}(w)\bigr)
            -\pi_i\bigl(x_{ij}(w)\bigr),
\]

and define the visibility score

\[
\sigma_{ij}(w)=\min_{k\ne i,j} g_{ijk}(w),
\]

with the value \(+\infty\) when no competitor exists. Each competitor slack is
affine in the fitted weights. Under the nondegeneracy
assumption that no competitor bisector coincides with the pair bisector,
\(\sigma_{ij}(w)>0\) exactly when the connector point lies in the relative
interior of the unblocked pair face. A zero score marks a higher-order tie, and
a negative score means that at least one competitor blocks the connector point.

For a connector-visible pair, **clearance** is the in-face distance from the
connector point to the nearest blocking competitor hyperplane. Domain clipping
can impose an additional limiting margin. Visibility is weaker than full face
realization, and clearance is a geometric ranking or stability diagnostic—not a
universal application-specific decision rule.

## Realization-aware active-set refinement

The implemented outer algorithm alternates between fitting and realization:

1. fit the currently active observations;
2. compute the resulting power diagram;
3. match requested boundaries and periodic images;
4. update the active set using hysteresis;
5. stop on self-consistency, a detected cycle, numerical failure, or an
   iteration limit.

The graph compatibility results and the convex fixed-observation estimator form
the exact inner theory. The hysteretic outer loop is a practical,
realization-aware algorithm with inspectable path diagnostics; it is not claimed
to be globally convergent for every candidate set.

On each selection, the coupling graph includes positive-confidence
observations, applicable hard rows and enabled soft penalties even at
zero cost. One positive site strength protects the entire coupled block
from optional alignment. A free block may follow a previous iterate only
if every weight difference survives the translation exactly. After the
final refit, require a finite soft objective and satisfaction of every
active hard condition on the rounded predictions for a successful fit.
If alignment would invalidate the refit, keep its unaligned weights.
Every purely quadratic component retains the gap requirement above,
including one that became pure after dropping a row. A general constrained
ADMM component has no such gap guarantee.

Let \(A\) be the final selected indices and \(C\) the full candidate set.
At the accepted refit weights \(w^*\), the inner measurement RMS uses
\(\sum_{r\in A} e_r(w^*)^2/|A|\) under the square root. The full RMS uses
\(C\) in both places. A history entry uses \(C\) and its own evaluated
\(w^{(k)}\), after alignment and relaxation. For example, an excluded
outlier can put the full maximum outside the finite range while the selected
maximum and both RMS values remain available. A failed refit leaves no
\(w^*\) for either final summary.

## Interpreting a result

A scientifically useful report should answer separate questions:

- Are the observations exactly or approximately compatible?
- Which relative weights are identified by the effective graph?
- Which component offsets were chosen by policy or prior information?
- Are hard restrictions feasible, and is there a contradiction witness if not?
- Which requested pairs and periodic images are realized?
- Are any endpoint cells empty?
- Did outer refinement converge, cycle, fail numerically, or reach a limit?

These questions should not be collapsed into one generic “fit succeeded” flag.
In particular, a solver cannot report an optimal or converged result when any
reported soft-objective component or total is non-finite. A failed optional
direct ADMM warm start falls back to the reference or zero initialization and
does not by itself constitute solver failure.

## Scope and further reading

The theory above assumes fixed sites and scalar power weights. It does not infer
site positions, guarantee global convergence of the active-set loop, or claim
that pairwise separator data reconstruct a complete application-specific
partition.

The current calls and result objects are documented in the
[inverse quickstart](../guide/inverse/index.md),
[separator-fitting guide](../guide/inverse/separator-fitting.md), and
[API reference](../reference/inverse/index.md).

**Powerfit research article — current author manuscript (submitted for peer review)**:
[current HTML](https://delonecommons.github.io/powerfit/article.html) and
[current PDF](https://delonecommons.github.io/powerfit/manuscript.pdf).
Full proofs, perturbation results and numerical experiments belong there; see
also the [reproducibility materials](https://github.com/DeloneCommons/powerfit/blob/main/docs/reproducibility.md)
and [version/citation guidance](https://github.com/DeloneCommons/powerfit/blob/main/docs/archives.md).
The current author manuscript is distinct from the frozen powerfit v2.0.0
archive and its reported pyvoro2 0.6.3 baseline; use the version guidance when
citing or reproducing those results.
