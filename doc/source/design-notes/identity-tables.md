# Identity-built near-field tables

A near-field table entry is the integral of one cardinal source mode against
the kernel over the source box, evaluated at one target point of one List 1
case. {mod}`volumential.tables.table` computes every stored entry by its own
Duffy quadrature. This page describes the second builder,
{mod}`volumential.tables.identity`. It builds the 3D and 2D Laplace tables
and biharmonic tables with their target-gradient tables, and the second
derivatives of the biharmonic, from
exact recurrences: a dimension-reducing identity turns the volume integrals into
face integrals, and those into edge integrals, which have a closed form.
Targets far from the box go to Gauss quadrature instead. Both builders fill
the same symmetry representatives in the same layout, so a table from either
one works anywhere a near-field table is used. The 3D method comes first
below; [the two-dimensional identity](#the-two-dimensional-identity),
[the 3D gradients](#target-gradients-in-three-dimensions) and
[the biharmonic tables](#polyharmonic-channels-the-biharmonic-tables) follow
it.

## The identity

Let the source box be the reference cube $B = [-1, 1]^3$ (the box $[0, b]^3$
in half-width units), $\xi$ a target, $G(r) = 1/(4\pi r)$ and

$$
J[p] = \int_B p(u)\, G(|u - \xi|)\, du .
$$

$G$ is homogeneous of degree $-1$, so the divergence theorem applied to
$(u - \xi)\, p(u)\, G(|u - \xi|)$ gives, for every polynomial $p$,

$$
J\bigl[2p + (u - \xi)\cdot\nabla p\bigr]
= \sum_{\text{faces } F} \int_F (u - \xi)\cdot n\; p\, G \, dS .
$$

The right side has only face integrals, weighted by the height of each face
above the target. In the tensor Legendre basis
$P_\alpha(u) = P_{\alpha_0}(u_0) P_{\alpha_1}(u_1) P_{\alpha_2}(u_2)$ the
left side is a recurrence over the total degree $|\alpha|$:

$$
(2 + |\alpha|)\, J_\alpha
= \mathrm{Bd}_\alpha - \sum_{k} \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),
$$

where $S^{(k)}_\alpha$ is the moment of $P'_{\alpha_k}$ in axis $k$. Since
$P'_{a+1} - P'_{a-1} = (2a + 1) P_a$, it is a running sum of lower moments,
one multiply-add each. The same identity inside a face, for $1/r$ and for
$r$, gives two coupled recurrences for the face moments. Their boundary terms
are integrals along the four edges of the face.

Along an edge, a segment $[-1, 1]$ with the target at axial coordinate
$\eta$ and distance $\delta$, the moments have a closed form. Integrating
Heine's expansion of $1/|x - y|$ in prolate spheroidal harmonics against
$P_b$ gives

$$
\int_{-1}^{1} \frac{P_b(w)\,dw}{\sqrt{\delta^2 + (w - \eta)^2}}
= 2\, P_b(\mu)\, Q_b(\lambda),
$$

where $\lambda = (r_+ + r_-)/2$ and $\mu = \eta/\lambda$ are the prolate
coordinates of the target (Hobson, *The Theory of Spherical and Ellipsoidal
Harmonics*, 1931; Morse and Feshbach, *Methods of Theoretical Physics*, 1953,
Ch. 10). On the axis beyond an end this is Neumann's integral $2 Q_b(\eta)$
([DLMF 14.12](https://dlmf.nist.gov/14.12)). $Q_b(\lambda)$ is the minimal
solution of the Legendre recurrence for $\lambda > 1$. It is computed
backward by Miller's algorithm and normalized by
$Q_0 = \tfrac12 \log(1 + 2/(\lambda - 1))$ (Gautschi, *SIAM Review* 9, 1967).
Close to the segment, where $\lambda \to 1$ and a backward start would have
to be deep, it is computed forward instead, because there the forward
recurrence barely grows. The moments of $r$ that the faces also need are a
banded combination of these.

A face whose plane contains the target contributes exactly zero, because its
weight is its height. At odd orders some targets of the coarser List 1 cases
lie in such a plane, and those faces are skipped.

## Stability, and when the identity is not used

The recurrences run forward in the degree. A rounding error made at low
degree is amplified by the homogeneous solution of the recurrence. For a
target outside the box in axis $k$, that solution grows like
$|P_{q-1}(\xi_k)|$. No choice of basis removes this growth: the inverse of
$p \mapsto 2p + (u - \xi)\cdot\nabla p$ evaluates $p$ along the segment from
$\xi$ into the box, where the cardinal functions are as large as the node
polynomial. In the Legendre basis the growth is exactly this floor, and the
final change of basis to the cardinal functions is cheap: for the
normalized Legendre coefficients it is an isometry in the Gauss-weighted
2-norm, and in the max norm it amplifies by
$\max_j \sum_k |c_{jk}|$ per axis ($14/9$ at $q = 3$; about 4 at $q = 16$).

The builder therefore computes each row (all $q^3$ modes at one target) by
one of three routes:

- **V, the identity**: edges, faces and volume as above, then the change of
  basis in all three axes. It is admissible when the growth indicator
  $g_V = \prod_k \max(1, |P_{q-1}(\xi_k)|)$ is at most a threshold $\tau$.
- **S, a slab**: Gauss-Legendre in one axis, with a face problem in the
  plane at each node and the change of basis in the other two axes. Each
  face problem is solved by the face recurrence or semi-analytically, with
  Gauss in one in-face axis and the edge closed form in the other.
- **T, tensor Gauss**: Gauss-Legendre in all three axes, with the cardinal
  functions evaluated directly.

A Gauss axis needs $m_k$ nodes. The count comes from the Bernstein ellipse
$\rho(z_k)$ through the integrand's nearest complex singularity
(Trefethen, *SIAM Review* 50, 2008), with
$z_k = |\xi_k| + i\, \mathrm{dist}((\xi_l, \xi_m), [-1, 1]^2)$. S is
admissible when its $m_k$ is at most the row node cap, and T when all three
are; a semi-analytic face may use at most the face node cap. Among the
admissible routes the builder takes the one with the least counted cost.

The caps are a budget, not a limit. Every row is first planned within
$8q + 32$ nodes per row axis and $32q$ per semi-analytic face. A row with
no admissible route within that budget is planned again with the caps
raised to `node_ceiling` (2,048 by default), and takes the cheapest route
admissible there. A row that has a route within the budget therefore takes
exactly the route, node counts and arithmetic it took when the budget was a
hard cap, and only the rows that need more nodes use more. The rows that
do are next to the box. The nearest targets of the finer 2:1 neighbours
across a corner lie about $1.35/q^2$ outside the corner in the reference
frame (0.0069 at order 14, 0.0053 at 16), and the Gauss count their slabs
need grows faster than the budget's $8q$: 152 nodes at order 14, 183 at 16
and 284 at 23 for a 3D gradient row. The budget stays the first choice so
that every row with a route within it keeps that route and its bits; the
ceiling only guards against a runaway count. A row
with no admissible route within the ceiling is refused with
{class}`~volumential.tables.identity.routes.IdentityRouteError`, which names
the target, its node counts and the faces its slabs would need. Caps set
explicitly in the configuration are hard limits with no second plan. The
builder has no fallback, and nothing is stored or registered after a
refusal.

Rows beyond the budget need Gauss rules with more nodes than NumPy's
`leggauss` serves accurately. Its nodes are within half a unit in the last
place at every count measured (8 to 8,192), but its weights lose relative
accuracy at the nodes next to the ends of the interval as the count grows:
$1.4\times10^{-11}$ at 128 nodes, $1.1\times10^{-10}$ at 512 and
$6\times10^{-8}$ at 2,048, against 40-digit rules. Up to 512 nodes, which
covers every count of every table supported up to order 16, the builder
keeps `leggauss` and its bits. Above 512 it computes the rule itself:
Tricomi's initial nodes, Newton's method on the three-term recurrence, the
last step and the weights $2/((1 - x^2) P_m'(x)^2)$ with the recurrence in
double-double arithmetic. Those rules are within half a unit in the last
place in the nodes and 3.1 in the weights at every count measured from 8 to
4,096, at a cost of $O(m^2)$ once per count (4.2 s at 4,096 nodes).

The threshold is set from an error target $\varepsilon$ (by default
$10^{-11}$ of the table scale):

$$
\tau = \min\Bigl(\tau_{\max},\; \max\Bigl(1, \frac{\varepsilon}{u A^3 \kappa}\Bigr)\Bigr),
$$

where $u$ is the unit roundoff, $A$ the per-axis amplification of the change
of basis, and $\kappa$ the ratio of the magnitude of the box's centre
potential to the table's scale. The scale is taken from the table itself: the largest entry of
the row at the node nearest the centre, computed with every face
semi-analytic. At small orders the uncapped value is large (4,820 at
$q = 3$), and admitting the identity that far costs digits on the coarser
cases. The cap $\tau_{\max} = 100$ (`route_threshold_cap`) keeps those rows
on the quadrature routes. It binds for $q \le 8$ and changes nothing at
$q \ge 12$, where the uncapped threshold is already lower.

## Rows, representatives and layout

The table stores one entry per orbit of the cube's symmetries acting on
(case, source mode, target point); see {doc}`orbit-canonicalization`. The
builder takes these representatives from the table object itself, groups them
by (case, target), and computes only those rows. It converts each row to the
cardinal basis in full, which is cheaper than converting modes one by one,
keeps the modes the representatives need, and stores them with
`set_reduced_table_data`. At $q = 16$ this is 40,960 rows instead of the
569,344 of all 139 cases. Target points, node order and mode order all come
from the table, so the identity table and a Duffy table hold the same
entries at the same ids.

## The two-dimensional identity

In 2D the source box is the reference square $B = [-1, 1]^2$ and the kernel
$G(r) = -\tfrac{1}{2\pi} \log r$, whose tables are `Laplace`, and its
derivatives in the target coordinates, `Laplace-Dx` and `Laplace-Dy`. The
logarithm is not homogeneous, but nearly: $\log(\lambda r) = \log r +
\log \lambda$. With
$L_\alpha = \int_B P_\alpha(u) \log|u - \xi|\, du$, the divergence
theorem applied to $(u - \xi)\, P_\alpha(u) \log|u - \xi|$ gives

$$
(2 + |\alpha|)\, L_\alpha
= \mathrm{Bd}_\alpha - 4\,\delta_{\alpha 0}
  - \sum_{k} \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),
$$

the 3D recurrence with $d + \deg G = 2$ and one extra term. The term
$4\,\delta_{\alpha 0}$ is $\int_B P_\alpha$, from
$(u - \xi)\cdot\nabla \log|u - \xi| = 1$: it is rank one, nonzero only
for the constant. It is the same rank-one structure as Volumential's 2D level
law ({mod}`volumential.kernels.symmetry`), under which the table of a box of
width $B$ is the table of width $b_0$ scaled by $s = (B/b_0)^2$, minus
$\tfrac{1}{2\pi} s \log(B/b_0)$ times the mode integrals. The builder makes
one table per requested level and does not change the law; the tests check
that tables at two levels obey it to rounding.

The boundary terms are integrals along the four edges. With $z = \eta +
i|h|$ for a target at axial coordinate $\eta$ and height $h$ from the edge's
line, Neumann's integral $\int_{-1}^{1} P_b(v)\, dv / (z - v) = 2 Q_b(z)$
([DLMF 14.12](https://dlmf.nist.gov/14.12)) integrates by parts to

$$
\int_{-1}^{1} P_b(v) \log|v - z|\, dv
= \frac{2}{2b + 1} \operatorname{Re}\bigl(Q_{b+1}(z) - Q_{b-1}(z)\bigr),
\qquad b \ge 1,
$$

and to $2 \operatorname{Re} Q_1(z) + \log|z + 1| + \log|z - 1|$ for
$b = 0$. $Q_b$ is computed as in 3D, now at complex $z$: backward by Miller's
algorithm where the recurrence grows, forward near the segment. Targets on
the edge's line are covered. Beyond the ends $z$ is real. On the segment the
real parts are the Ferrers functions of the second kind, which obey the same
recurrence, run forward. At an end the closed form diverges, but the moments
do not: $\int P_b(v) \log|v \mp 1|\, dv$ is $2 \log 2 - 2$ for $b = 0$ and
$-2/(b(b+1))$ for $b \ge 1$, with the sign $(-1)^b$ at the end $-1$. An edge
whose line holds the target has weight zero in the identity, as a face does
in 3D.

The gradient tables come from the same moments. Moving $\partial/\partial
\xi_k = -\partial/\partial u_k$ onto the polynomial is one integration by
parts:

$$
\frac{\partial L_\alpha}{\partial \xi_k}
= S^{(k)}_\alpha - g^{(k,+)}_{\alpha \setminus k}
  + (-1)^{\alpha_k}\, g^{(k,-)}_{\alpha \setminus k},
$$

where $g^{(k,\pm)}$ are the moments of the edges $u_k = \pm 1$ in the
other axis. These include the edges whose line holds the target, which is
why the closed form has to cover them. The edge moments themselves have
target derivatives in closed form, $2 \operatorname{Re} Q_b(z)$ along the
line and $2\, \mathrm{sign}(h) \operatorname{Im} Q_b(z)$ across it.

The routes are the 3D ones without faces: V as above; S0 and S1, Gauss in
one axis with the edge closed form along the other at each node; T, tensor
Gauss. There is no face problem, so there is no face cap and no route `S2`.
The threshold formula uses $A^2$ for the two axes. $\kappa$ is the potential
of the unit square at its centre over the largest entry of the central row,
both taken without the log term. The gradient vanishes at the centre, the
only node at order 1, so a gradient table's scale is the largest entry of
the rows at the box's nodes, corners and edge midpoints. A gradient table is
built with the potential's plan:

- V rows take the Legendre derivative above;
- strip rows take the closed-form derivatives of the edge moments;
- T rows take Gauss quadrature of the derivative kernel.

A first version differentiated strip rows in the cardinal basis instead:
the differentiation matrix of the cardinal functions, plus the two edges
normal to the derivative's axis. It lost up to $1.6\times10^{-12}$ of the
scale at order 16, about ten times the closed-form derivatives' loss, so it
was dropped. With the default cap the identity route admits rows of growth
at most 100 at every order up to 16, since the uncapped threshold stays
above 100 there (328 at $q = 16$). The measured accuracy is in
{doc}`../benchmarks/identity-laplace2d`.

## Target gradients in three dimensions

The 3D gradient tables `Laplace-Dx`, `Laplace-Dy` and `Laplace-Dz` hold the
derivatives of the potential rows in the target's coordinates. Since
$\partial_{\xi_k} G(|u - \xi|) = -\partial_{u_k} G(|u - \xi|)$, one
integration by parts in $u_k$ moves the derivative onto the polynomial, as
in 2D:

$$
\frac{\partial J_\alpha}{\partial \xi_k}
= S^{(k)}_\alpha - \Phi^{(k,+)}_{\alpha \setminus k}
  + (-1)^{\alpha_k}\, \Phi^{(k,-)}_{\alpha \setminus k},
$$

where $S^{(k)}_\alpha$, the moment of $P'_{\alpha_k}$, is the running sum
$S^{(k)}_\alpha = S^{(k)}_{\alpha - 2e_k} + (2\alpha_k - 1) J_{\alpha - e_k}$
that the volume recurrence already forms, and $\Phi^{(k,\pm)}$ are the
$1/r$ moments of the two faces $u_k = \pm 1$ in their own two axes. The
gradient needs no new closed form: it reuses the edge, face and volume
moments of the potential. The two faces normal to the derivative's axis
enter with weight one, where the potential weights every face by its
height. So they are computed also where their plane holds the target, a
case the potential skips; there the face recurrence has growth one when the
target lies in the closed face, and otherwise the face is semi-analytic.
Their edges may then hold the target, which is why the edge and face
moments have finite limits there.

Each route differentiates in its own basis. V rows take the Legendre
derivative above, then the change of basis. Slab rows take the potential's
slab row and differentiate it in the cardinal basis: $l_a'$ has degree
$q - 2$, so $l_a' = \sum_c l_a'(x_c)\, l_c$ exactly, and

$$
G_i = \sum_c l_{i_k}'(x_c)\, V_{i;\, i_k \to c}
  - l_{i_k}(1)\, \Phi^{+}_{i \setminus k} + l_{i_k}(-1)\, \Phi^{-}_{i \setminus k},
$$

with the differentiation matrix in barycentric form (Berrut and Trefethen,
*SIAM Review* 46, 2004) and the two end faces solved at the slab's nodes of
the other axes. T rows take Gauss quadrature of the derivative kernel
$(u_k - \xi_k)/r^3$. A gradient has degree $-2$, so a table of width $B$
is $B/b_0$ times the table of width $b_0$, Volumential's level law for
target derivatives ({mod}`volumential.kernels.symmetry`); the stored
representatives are those of the 16 symmetries of the cube that map the
derivative's axis to itself, with the sign the reflection of that axis
carries, as for Duffy-built gradient tables.

**The threshold.** A gradient row differentiates the rounding of the
recurrences that make it, and its two end faces carry their recurrence
rounding at weight one where the potential damps it by the face's height.
With the potential's threshold, the rows lost up to $1.5\times10^{-11}$ of
the table scale at orders 10 to 12 against the high-precision references:
on V rows near the threshold, next to the box, and on slab rows whose end
faces took the recurrence. A gradient therefore uses a quarter of its
potential's threshold, and at least one, for both the route and the end
faces (`GRADIENT_THRESHOLD_DIVISOR` in
{mod}`volumential.tables.identity.gradients`): 25 at orders up to 8, 12.5
at order 10 and 6.8 at order 12. Every row measured at orders 1 to 12 is
then within $2.8\times10^{-12}$ of the table scale ($2.7\times10^{-12}$ at
order 12, at 2:1 targets next to a corner of the box): the hardest rows of
each route, and the six targets nearest the box in every case
({doc}`../benchmarks/identity-laplace3d-gradient`). These are measurements
on selected rows, not a bound over whole tables. A build at order 8 took
5.6 s against 5.2 s with the potential's threshold (one first call each).
With a quarter every row of every case has a route within the node budget
up to order 13; from order 14 the rows next to the box's corners use more
nodes (8 rows of all cases at orders 14 and 15, 392 at 16, 14,408 at 24),
and every row has a route within the ceiling up to order 24. An eighth or a
sixteenth of the threshold, measured at orders 13 to 20, lowers the worst
row at orders 13 to 17 and 19 but raises it at orders 18 and 20, so the
quarter is kept at every order. The gradient vanishes at the centre, so a gradient
table's scale, which only the certificate records, is the largest entry of
its rows at the box's nodes and at the 26 points of $\{-1, 0, 1\}^3$ other
than the centre.

**The order limit.** The 3D gradient tables are built, measured and tested
at orders 1 to 14, and the builder refuses higher orders with
`NotImplementedError` before any work
({data}`~volumential.tables.identity.layout.IDENTITY_ORDER_LIMITS`). The
limit is the highest order up to which every order has a route for every
row and its hardest rows measured within $5\times10^{-12}$ of the table
scale: $3.2\times10^{-12}$ at order 13 and $2.7\times10^{-12}$ at 14,
against $5.5\times10^{-12}$ at 15 and $1.0\times10^{-11}$ at 16, on
identity rows near the threshold and on slab rows next to a corner
({doc}`../benchmarks/identity-attained-order`). Whole gradient tables are
built at every supported order: their stored representatives are listed in
closed form from the symmetry group
({doc}`orbit-canonicalization`), and a whole table at order 14 peaks at
1.5 GiB (see the memory section below). The table manager's automatic
builder takes these tables to the identity up to that order
({data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`)
and to Duffy quadrature above it. The measurements are in
{doc}`../benchmarks/identity-laplace3d-gradient`.

## Polyharmonic channels: the biharmonic tables

The biharmonic Green's functions are powers of the distance, up to a
logarithm. As Volumential's `Biharmonic` kernels
({class}`sumpy.kernel.BiharmonicKernel`) they are $-r/(8\pi)$ in 3D and
$r^2 \log r/(8\pi)$ in 2D. They are the first rung of the polyharmonic
ladder, $r^{2m-1}$ in 3D and $r^{2m} \log r$ in 2D, and each rung uses the
three steps of the identity above: edge, face (3D) and volume.

**3D, the channel $r$.** The kernel is homogeneous of degree 1, so the
volume recurrence is the one above with coefficient
$d + \deg G + |\alpha| = 4 + |\alpha|$. Its boundary terms are the face
moments $R_\beta = \int_F P_\beta\, r$, which the face step of the $1/r$
table already computes. They are the second of its two coupled in-face
recurrences,
$(3 + |\beta|) R_\beta = \mathrm{Bd}_\beta + h^2 F_\beta - \sum_k
(S^{(k)}_{\beta - e_k} - \eta_k S^{(k)}_\beta)$ with $F$ the $1/r$ face
moments, or are computed semi-analytically, Gauss in one in-face axis and the
closed-form edge moments of $r$ in the other. Those edge moments are the
banded combination of the $1/r$ edge moments that the faces use. The
growth indicator, the node counts and the caps are those of the $1/r$
table; only the threshold differs (below), which moves a few rows to the
identity at orders 10 and 12.

**2D, the channel $r^2 \log r$.** Along an edge, with $r^2 = h^2 + (v -
\eta)^2$, one integration by parts of $P_b = (P'_{b+1} - P'_{b-1})/(2b+1)$
turns the moments of $r^2 \log r$ into those of $\log r$, $g_b$, which have
the closed form above:

$$
\int_{-1}^{1} P_b\, r^2 \log r\, dv
= \frac{2 (N_{b-1} - N_{b+1}) + (p_{b-1} - p_{b+1})}{2b + 1},
\qquad b \ge 1,
$$

where $N_k = \int P_k\, (v - \eta) \log r$ is a banded combination of the
$g_b$, and $p_k = \int P_k\, (v - \eta)$ is nonzero only for $k \le 1$. For
$b = 0$ the same integration by parts against $v - \eta$ gives
$3 \int r^2 \log r = [(v - \eta)\, r^2 \log r]_{-1}^{1} + 2 h^2 g_0 -
\int (v - \eta)^2$. There is no recurrence in $b$, and the moments are
finite and continuous onto the edge's line and its ends, where those of
$\log r$ are. The divergence theorem applied to
$(u - \xi)\, P_\alpha(u)\, r^2 \log r$, with
$r\, \tfrac{d}{dr}(r^2 \log r) = 2 r^2 \log r + r^2$, gives

$$
(4 + |\alpha|)\, L_\alpha
= \mathrm{Bd}_\alpha - \mathcal{P}_\alpha
  - \sum_{k} \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr),
\qquad
\mathcal{P}_\alpha = \int_B P_\alpha(u)\, |u - \xi|^2\, du,
$$

the 2D identity with the coefficient $d + 2 + |\alpha|$ and, in place of
the rank-one term of $\log r$, the moments of the polynomial $|u - \xi|^2$,
nonzero only at total degree at most 2.

**Box size.** A table is built for one box width. In 3D the table of width
$B$ is $(B/b_0)^4$ times the table of width $b_0$. In 2D,
$(\lambda r)^2 \log(\lambda r) = \lambda^2 (r^2 \log r + \log\lambda\;
r^2)$, so with $s = B/b_0$ the table of width $B$ is
$s^4 \bigl[T + \tfrac{1}{8\pi} \log s \int l_i(y)\, |x - y|^2\, dy\bigr]$,
with $T$ the table of width $b_0$ and the integral over its box; the added
term depends on the target and is not of the rank-one form of the 2D
Laplace law. The builder uses these relations only to go from the reference
box to the requested width. Volumential infers no level law for
`BiharmonicKernel` ({mod}`volumential.kernels.symmetry`), so its List 1
evaluation takes one table per source box level, as it does for Duffy-built
biharmonic tables, and the builder makes one table per requested level
without changing that. The tests check both relations between tables of two
levels.

**The threshold.** Two things change for these kernels. The 3D
normalization is negative, and so is the centre potential; $\kappa$ takes
its magnitude. And $r$ grows with the distance, so the central row holds the
table's smallest entries rather than its largest. For a kernel of positive
degree the table scale is the largest entry of the rows at the centre and
at the far corner of a coarser neighbour across a corner of the box,
$(5, 5, 5)$ or $(5, 5)$ in the reference frame, where the table's largest
entries are. That row is taken by tensor Gauss quadrature, since the
identity's growth there is far beyond any threshold. With the central row
as the scale, $\tau_0$ fell to 2.4 at order 12 in 3D, and a row of a
coarser case next to a corner of the box, of growth 5.0, had no admissible
route. With the table's largest entry, $\tau_0$ for $r$ is 18,940 at
order 3, 174 at order 8, 30.4 at order 12 and 8.7 at order 16, close to the
$1/r$ table's 4,820, 105, 27.1 and 10.2, and no row is refused at any order
from 1 to 16. For $r^2 \log r$, $\tau_0$ stays above $7\times10^{4}$ up to
order 16, so the cap binds at every order, and the 2D routes are those of
the 2D Laplace table. The Laplace setups are unchanged, and the Laplace
tables are bitwise the same as before.

**The target gradients** are built from the same moments. In 3D,
$\partial_{\xi_k} r = -(u_k - \xi_k)/r$ is homogeneous of degree 0, and

- V rows take the integration by parts of
  [the Laplace gradients](#target-gradients-in-three-dimensions) with the
  face and volume moments of $r$ in place of those of $1/r$;
- slab rows multiply instead of differentiating. The derivative kernel is the
  $1/r$ kernel times the offset $-(u_k - \xi_k)$, and the $1/r$ face moments
  are what the slices of the Laplace table use. Where $k$ is the Gauss axis
  the offset is a number in each slice. Otherwise
  $u P_b = \bigl((b+1) P_{b+1} + b P_{b-1}\bigr)/(2b+1)$ gives the product's
  moments from the slice's, computed to one degree more. The end faces are not
  needed. The planner counts the extra degree
  (`RouteSetup.slab_order`);
- T rows take Gauss quadrature of the derivative kernel.

The slab rows were first differentiated as the Laplace gradient's are, and
lost up to $6.8\times10^{-12}$ of the table scale at order 13 and
$1.6\times10^{-11}$ at order 16. Multiplying, they are within
$1.1\times10^{-13}$ at every order to 16. The identity rows are now the least accurate,
$1.5\times10^{-12}$ at order 16, so these tables need no order limit below
the configuration's 16. They use the same quarter of the potential's
threshold as the Laplace gradients.

In 2D the volume moments follow by the same integration by parts, and the
edge moments have derivatives in closed form,

$$
\partial_\eta \int P_b\, r^2 \log r = -(2 N_b + p_b), \qquad
\partial_\xi \int P_b\, r^2 \log r = -2h\, (g_b + \delta_{b,0}),
$$

along the edge and across it. No edge moment is differentiated numerically,
and the rows keep the potential's accuracy
($2.6\times10^{-14}$ at order 16). The change of length adds the derivative of
the polynomial above:
$s^3 \bigl[T + \tfrac{1}{8\pi} \log s \int l_i(y)\, 2 (x - y)_k\,
dy\bigr]$. In 3D the factor is $s^3$ alone. Volumential still takes one table
per level for them.

(identity-tables-second-derivatives)=
**The second derivatives** `Biharmonic-Dxx`, `Biharmonic-Dxy` and so on are
bases for the tables of other kernels, such as the Stokeslet's, whose
components combine $\delta_{jk}/r$ and $d_j d_k/r^3$. With $d = u - \xi$,

$$
\partial_j \partial_k r = \frac{\delta_{jk}}{r} - \frac{d_j d_k}{r^3}
\;\text{ (3D)}, \qquad
\partial_j \partial_k (r^2 \log r)
= \delta_{jk} (2 \log r + 1) + \frac{2 d_j d_k}{r^2} \;\text{ (2D)}.
$$

Both are integrable, so the entries are ordinary integrals with no contact
term. They could be built by differentiating the rows above twice, or by
multiplying lower moments by offsets. Neither is needed. The divergence
theorem behind the identity asks only that the kernel be homogeneous, not that
it depend on $r$ alone, so it applies to $K_{jk} = \partial_j \partial_k r$
as it stands:

$$
(2 + |\alpha|)\, J_\alpha
= \mathrm{Bd}_\alpha
  - \sum_{i} \bigl(S^{(i)}_{\alpha - e_i} - \xi_i S^{(i)}_\alpha\bigr),
$$

the recurrence of the $1/r$ table with the face moments of $K_{jk}$ in
$\mathrm{Bd}_\alpha$. In 2D it is that of $\log r$, with
$8\,\delta_{jk}\,\delta_{\alpha 0}$ in place of
$4\,\delta_{\alpha 0}$. Nothing is differentiated in the volume, every face
is weighted by the target's distance from its plane, and the end faces that a
gradient needs at weight one do not appear. The kernel enters only through its
face or edge moments, which depend on the face's orientation:

- *Lines (3D).* On a line at distance $\delta$ from the target, with $d_l$ the
  offset along it, every component is a combination of the moments of $1/r$,
  $d_l/r^3$ and $\delta^2/r^3$ with coefficients of size at most one. The
  component along the line is $1/r - d_l^2/r^3 = \delta^2/r^3$, with no
  cancellation. All three have closed forms in the $P_b(\mu)$ and
  $Q_b(\lambda)$ of the $1/r$ moments
  ({mod}`volumential.tables.identity.second_derivatives` lists them).
- *Faces (3D)* are semi-analytic, Gauss in one in-face axis and those closed
  forms in the other, wherever that is within the face's budget of nodes. A
  face closer to the target takes the $1/r$ face recurrence, one degree
  higher, and one integration by parts in the face. That step does
  differentiate, but only on faces whose weight, their distance, is small.
- *Edges (2D).* With $z = \eta + i|h|$, the moments of $d_l/r^2$ and
  $h^2/r^2$ are $-2 \operatorname{Re} Q_b(z)$ and $-2|h|
  \operatorname{Im} Q_b(z)$, and those of $\log r$ are above.
- *Slab, strip and tensor rows* use the same line and face moments at each Gauss
  node, or Gauss quadrature of $K_{jk}$ itself.

The threshold is the full one of the potential whose recurrence they share,
$1/r$ or $\log r$, not a gradient's quarter. A change of length by $s$ gives
$s^2 T$ in 3D. In 2D the logarithm adds
$\tfrac{\delta_{jk}}{4\pi}\, s^2 \log s$ times the mode integrals. The hardest
rows measured at orders 1 to 16 are within $2.1\times10^{-13}$ of the table scale in 3D and
$3.9\times10^{-14}$ in 2D, so there is no order limit below the
configuration's 16 ({doc}`../benchmarks/identity-biharmonic`).

A name lists the axes in increasing order, since $\partial_j \partial_k$ and
$\partial_k \partial_j$ are one kernel. A mixed table changes sign
under a reflection of either of its two axes, and in 3D it stores about twice
the entries of a diagonal one. The names are internal
({data}`~volumential.tables.identity.layout.INTERNAL_IDENTITY_KERNELS`): the
builder and the table manager take them, and
{mod}`volumential.tables.recipes` assembles the Stokeslet and the Kelvin
displacement from them.

(identity-tables-third-derivatives)=
**The third derivatives** `Biharmonic-Dxxx`, `Biharmonic-Dxxy` and so on are the
bases for the stresses. With
$t_{ijk} = \delta_{ij} d_k + \delta_{ik} d_j + \delta_{jk} d_i$,

$$
\partial_i \partial_j \partial_k r
= \frac{t_{ijk}}{r^3} - \frac{3 d_i d_j d_k}{r^5} \;\text{ (3D)}, \qquad
\partial_i \partial_j \partial_k (r^2 \log r)
= -\frac{2 t_{ijk}}{r^2} + \frac{4 d_i d_j d_k}{r^4} \;\text{ (2D)}.
$$

They grow like $1/r^2$ in 3D and $1/r$ in 2D, and are still integrable. The table
of a derivative of $B$ is the derivative of $B$'s potential, and here that
derivative may be taken under the integral. The second derivatives grow like
$1/r$ and $\log r$, so their integral over a sphere of radius $\epsilon$ around
the target, which is what a contact term would come from, is of size $\epsilon$ in
3D and $\epsilon |\log \epsilon|$ in 2D and vanishes with $\epsilon$. The
entries are ordinary integrals for targets inside the source box too. A fourth
derivative would leave a contact term.

The construction is that of the second derivatives. The kernels are homogeneous,
of degree $-2$ and $-1$, and in 2D the log term is gone, so the volume recurrence
has the coefficient $1 + |\alpha|$ in both dimensions and no source term:

- *Lines (3D)* need the moments of $d_l/r^3$ and $\delta^2/r^3$, as before, and
  of $\delta^2 d_l/r^5$ and $\delta^4/r^5$, which follow by differentiating
  $\int P_b/r = 2 P_b(\mu) Q_b(\lambda)$ in the target's coordinates
  ({mod}`volumential.tables.identity.third_derivatives` lists them). All are of
  size one on the segment, whatever $\delta$.
- *Faces (3D)* too close to the target for the semi-analytic rule take an integration by
  parts of the second derivatives' face moments along an in-face axis. The purely
  normal component has none. It follows from the trace, $2h/r^3$, whose
  moments come from a three-term recurrence that starts at the solid angle of the
  face.
- *Edges (2D)* combine $Q_b(z)$ and $|h|\, Q_b'(z)$.

A change of length by $s$ gives $s\,T$ in both dimensions. The largest errors
found at orders 1 to 16 are 6.5e-13 of the table scale in 3D and
2.8e-14 in 2D, so these tables need no order limit
below the configuration's 16 ({doc}`../benchmarks/identity-biharmonic`). A
reflection of an axis changes the sign once for each time the axis occurs. The
component with three different axes also has the symmetry of exchanging them,
which the storage does not use; it would cut that table to about a sixth.

(identity-tables-stokeslet-kelvin)=
**The Stokeslet and the Kelvin displacement.** With $B$ the biharmonic kernel
($-r/(8\pi)$ or $r^2 \log r/(8\pi)$), $L$ the Laplace kernel and
$a = 1/(2(1 - \nu))$, solving the two formulas for the second derivatives of
$B$ for $d_i d_j / r^3$ or $d_i d_j / r^2$ and inserting the result in sumpy's kernels gives

$$
K_{ij} = -\frac{1}{\mu} \Bigl( \delta_{ij} L + a\, \partial_i \partial_j B
  - \frac{a\, \delta_{ij}}{8\pi}\,[\text{2D only}] \Bigr).
$$

The Stokeslet is $a = 1$. The constant comes from the $+1$ beside $2 \log r$,
and its table is the mode integrals. In 3D, and for the off-diagonal
components, the magnitudes of the terms add up to at most three times that of
$K_{ij}$ at every point, for $0 \le \nu \le 1/2$. Since the trace of
$\partial_i \partial_j B$ is $-L$, plus $1/(2\pi)$ in 2D, $L$ could also be
taken from the diagonal second derivatives. That would avoid the cancellation
in the diagonal of the 3D Stokeslet, but needs every diagonal table, where the
Laplace table is one, with the full symmetry of the cube and the smallest of all.

The combination is formed at the entries that the component's own table
stores. It has the symmetry of $\partial_i \partial_j B$, so those are the
entries of that base, and its storage is reused for the result. The bases are
taken one at a time. An off-diagonal component has one base and needs no more
memory than it; a diagonal one also holds the Laplace table
({ref}`identity-biharmonic-stokeslet-kelvin`). The exchange of the two axes maps an off-diagonal component to itself and is
not used by the storage, which would halve these tables.

(identity-tables-stresses)=
**The stresses and the first derivatives.** Differentiating the formula for
$K_{ij}$ removes the constant,

$$
\partial_k K_{ij}
= -\frac{1}{\mu} \bigl( \delta_{ij}\, \partial_k L
  + a\, \partial_i \partial_j \partial_k B \bigr),
$$

and the derivative in the source is minus that. Solving the formulas for the
third derivatives of $B$ for $d_i d_j d_k / r^{d+2}$, with
$\partial_k L = -d_k / (2(d-1)\pi r^d)$, gives the stresslet
$S_{ijk} = \dfrac{d}{2(d-1)\pi} \dfrac{d_i d_j d_k}{r^{d+2}}$ and the Kelvin
stress $\Sigma_{ijk}$ of the displacement for the force $k$, with the same coefficients in 2D
and 3D:

$$
S_{ijk} &= -2\, \partial_i \partial_j \partial_k B
  - \delta_{ij}\, \partial_k L - \delta_{ik}\, \partial_j L
  - \delta_{jk}\, \partial_i L, \\
\Sigma_{ijk} &= -2a\, \partial_i \partial_j \partial_k B
  - 2a\nu\, \delta_{ij}\, \partial_k L - \delta_{ik}\, \partial_j L
  - \delta_{jk}\, \partial_i L .
$$

At $\nu = 1/2$ they agree. Neither depends on $\mu$. The Laplace terms need its
first derivatives only: its second derivatives, which have a contact term, do not
appear. The equal indices of a component all leave the same axis over, so a
component has one Laplace gradient at most and two bases at most. The
trace gives $\partial_k L = -\sum_l \partial_l \partial_l \partial_k B$, which
would replace that table by $d$ third derivatives; the recipes do not use it.

These kernels vanish in some directions, and there the terms cancel completely,
so the cancellation is stated against the kernel's largest value at the same
distance. The terms' magnitudes add up to at most 3.1 times that in 2D and 1.8 times in 3D, for
the stresslet and for $-0.9 \le \nu < 1/2$ in the other two families.

In 3D the Laplace gradient tables stop at order 14, for accuracy
({doc}`../benchmarks/identity-laplace3d-gradient`), and the components that need
one stop with them. The others go to 16: those of the stresses with three different
axes and the derivatives of $K_{ij}$ with $i \ne j$.

## Higher powers of the distance

The next rungs, $r^s$ for odd $s \le 9$ in 3D and $r^{2m} \log r$ for $m \le 5$ in
2D, reuse these steps. They are the terms that are not smooth at the target in the
expansion of the Yukawa and Helmholtz kernels in powers of $r$, whose coefficients
hold all of the parameter.

In 3D the edge moments of $r^s$ follow from those of $r^{s-2}$ by one integration by
parts, with $w - \eta$ the offset along the edge, $\delta$ the target's distance from
its line and $N_k = \int P_k\, (w - \eta)\, r^{s-2}$:

$$
(2b + 1) \int P_b\, r^s = s\, (N_{b-1} - N_{b+1}), \quad b \ge 1, \qquad
(1 + s) \int r^s = \bigl[(w - \eta)\, r^s\bigr] + s\, \delta^2 \int r^{s-2}.
$$

The face identity gains a source from the power below, because the foot of the
target on the face, not the target, is the centre of its dilation, and the volume
identity is that of a homogeneous kernel:

$$
(2 + s + |\beta|)\, R^{(s)}_\beta &= \mathrm{Bd}_\beta + s\, h^2 R^{(s-2)}_\beta
  - \sum_k \bigl(S_{\beta - e_k} - \eta_k S_\beta\bigr), \\
(3 + s + |\alpha|)\, J_\alpha &= \mathrm{Bd}_\alpha
  - \sum_k \bigl(S^{(k)}_{\alpha - e_k} - \xi_k S^{(k)}_\alpha\bigr).
$$

In 2D the edge moments of $r^{2m} \log r$ follow from those of $r^{2m-2} \log r$ in the
same way, with the moments of $r^{2m}$ over $2m$ added, and the volume identity has the
coefficient $2 + 2m + |\alpha|$ and the moments of $|u - \xi|^{2m}$ as source, nonzero
up to total degree $2m$. No coefficient vanishes for a power above minus the
dimension.

Even powers without a logarithm are polynomials of the offset and need no
reduction: every row takes a tensor Gauss rule of $\lfloor (q + s)/2 \rfloor + 1$ nodes
per axis, which is exact.

A power grows away from the box, so its Gauss rows ask for a truncation error smaller
by a factor of 2 for each power above that of the biharmonic kernel. This is a
margin: at looser targets, from 1e-4 to 1e-12, rows of the powers up to 10 met them
without it too. Against entries
of 80-bit accuracy at orders 3, 4 and 8, about 120 to 140 per order at targets of
every neighbour class and on the boundary, the largest difference is 2.1e-14 of the
largest entry of the table, and 2.0e-13 of the largest entry of the target's own row.
These are figures of a sample. Over every entry of the 3D table of $1/r$ at order 4,
which is $4 \pi$ times the Laplace table, the largest difference is 1.0e-13, and 23 of
the 12936 entries differ by more than 2.05e-14.

## Memory, and where whole tables stop

The rows themselves need little memory: a row holds $q^3$ values and its
plan a few arrays of its Gauss nodes, a few hundred MiB for thousands of
rows at order 24. A whole table is bounded instead by the arrays over its
entries, and the build holds none over all $139 q^6$ of them. The stored
representatives come from the symmetry group in closed form, case by case
({func}`~volumential.tables.orbits.enumerate_orbit_representatives` for the
derivative tables, a vectorised per-case listing for the scalar ones), 8
bytes per stored entry; the build groups them by row with per-case
searches, keeping one 4-byte index per stored entry, and evaluates and
scatters the values one plan chunk at a time. At its peak a build holds
22 to 24 bytes per stored entry for the 3D gradients and about 30 for the 3D
potential, over the interpreter's own 0.2 GiB: 0.5 GiB for a whole
gradient table at order 11 (5.4 GiB before), 1.5 GiB at order 14 (order 12
passed 8 GiB before), and 2.2 GiB for the potential at order 17 (6.6 GiB
before). The enumeration is no longer most of a first call: 8.4 s of 65 s
for the potential at order 17 (331 of 399 s before). The measurements are
in {doc}`../benchmarks/identity-attained-order`.

What binds next is not the build. The full table, $139 q^6$ values, is 8.4
GB at order 14 in double precision, against 0.5 GB for the stored ones, so
anything that forms it (a call of
{meth}`~volumential.tables.table.NearFieldInteractionTable.reconstruct_full_table_from_symmetry`)
needs that much more. The List 1 evaluator does not: it reads the stored
values through the closed-form fold a window of rows at a time, and forms
only the dense blocks it multiplies by, one per canonical case and level
(0.96 GB per level for a gradient table at order 14, held on the host and on the
device; see {doc}`orbit-canonicalization`). The cache stores a payload
above 256 MiB in chunks, so a whole gradient table at order 14, whose
payload of 16 bytes per stored entry (1.05 GB) is above SQLite's default
limit of $10^9$ bytes on a value, registers and loads. End to end, register,
load and List 1 of a whole gradient table at order 14 each fit within 4.3 GiB;
what binds next there is the PDE-conforming leaf engine's parity check,
which refuses two of the three gradient tables at order 14, and the time
of the payload preparation (about 90 to 106 s at order 14 on a Haswell-class
host with 4 threads), which checks every entry of the table
({ref}`identity-attained-order-end-to-end`).

(identity-tables-family)=
## One description for a family of kernels

{mod}`volumential.tables.identity.family` builds every table on this page from
a description of the kernel instead of a class per kernel. No default uses it
yet; the reason is at the end of this section. A member is a combination of
terms $c\, d^\beta r^p (\log r)^m$ in the offset $d = u - \xi$, in 2D or 3D,
made by differentiation and sums:

```python
from volumential.kernels.free_space import stokes_velocity
from volumential.tables.identity.family import build_family_table, power

mu = 1.0
stokeslet_xy = power(1).diff(0).diff(1) / (8 * math.pi * mu)
table, _ = build_family_table(stokeslet_xy, stokes_velocity(3, 0, 1, mu=mu), 5)
```

The function {func}`~volumential.tables.identity.family_terms.family_member`
gives the description of each kernel the hand-written builder has, by its table
name. The rest follows from the terms:

- The Euler identity holds with the coefficient $\dim + \deg G + |\alpha|$. It
  is applied to the kernel itself, so every derivative uses one volume
  recurrence, with no integration by parts. A face whose plane holds the target
  has weight zero and is skipped.
- In 2D, $d \cdot \nabla G$ is $\deg G$ times $G$ plus the terms that multiply
  $\log r$. That second kernel is the source of the recurrence, and also what a
  change of length adds to the table.
- On a line along the axis $l$ at distance $\delta$ from the target,
  $d_l^2 = r^2 - \delta^2$ turns every term into one of a few functions of
  $d_l$, times cosines of the offsets across the line
  ({func}`~volumential.tables.identity.family_terms.line_combination`). A face
  by Gauss quadrature and closed forms is one of five Loopty kernels, chosen by
  the functions it needs, with the coefficients as an argument.
- On a face next to the target the moments of
  $d_0^i d_1^j h^k r^p$, with $h$ the height of the target above the face,
  follow from those of $1/r$ and $r$ by integration by parts in the face and by
  multiplication with an offset. The negative powers start from the solid angle
  of the face. One set of recurrences serves all derivatives.

A new member needs neither new numerical code nor a compilation. A term outside
the list in the module's documentation is refused. The function
{func}`~volumential.tables.identity.family_terms.combination` solves for the
coefficients of a kernel in a set of base kernels by matching terms, and finds
those of the {ref}`Stokeslet and Kelvin recipes <identity-tables-stokeslet-kelvin>`.

Routes, symmetry and layout are the builder's own. Three choices differ in the
numerics:

- The Gauss rules have weights accurate to rounding
  ({func}`~volumential.tables.identity.legendre.accurate_gauss_rule`). The
  weights of `leggauss` lose digits next to the ends of the interval, by
  $10^{-14}$ at 8 nodes and $1.4\times10^{-11}$ at 128. The third
  derivatives of $r$ and the gradients of $1/r$ are largest there, and those
  weights were the largest error of their tables. The hand-written builder
  keeps `leggauss`, and so its bits.
- The error target is $3\times10^{-12}$ and the cap $\tau_{\max}$ is 30
  ({data}`~volumential.tables.identity.family.FAMILY_CONFIG`), which moves rows
  that the identity amplifies to the quadrature routes.
- Every target of a line gets the forward and the backward recurrence for
  $Q_b(\lambda)$ and takes one of them, by the same limit on $\rho(\lambda)$ as
  before. That limit bounds $\rho$ from below where the backward one is used, so
  one depth, about $7 q$, serves every target.

Against the stored references, 182 pairs of a kernel and an order between 3 and
16, the derived rows are at least as close as the builder's in all but one. The
largest errors, relative to the table scale, are $5\times10^{-14}$ (3D
Laplace at order 16) for the derived tables and $1.5\times10^{-12}$ (`Laplace-Dx`) for the
builder's; most derived ones are near $10^{-15}$. The exception is the 2D
Laplace potential at order 8, $1.22\times10^{-15}$ against $1.21\times10^{-15}$.
Every entry of the whole tables compared agrees with the builder's to
$4\times10^{-12}$, which is the builder's error.

Whole tables in 3D, builder / derived, in seconds, with one thread on a 2013
Xeon and the kernels already loaded:

| Order | Laplace | Laplace-Dx | Biharmonic-Dx | Biharmonic-Dxy | Biharmonic-Dxyz |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.26 / 0.10 | 0.58 / 0.16 | 0.41 / 0.15 | 0.78 / 0.19 | 1.07 / 0.20 |
| 8 | 2.41 / 0.78 | 4.57 / 1.57 | 3.99 / 1.51 | 7.24 / 2.28 | 10.2 / 2.58 |
| 12 | 11.6 / 5.11 | 26.6 / 11.0 | 24.5 / 11.1 | 43.9 / 17.4 | 59.4 / 18.8 |
| 14 | 24.6 / 11.6 | 55.1 / 26.3 | 52.3 / 25.2 | 92.2 / 43.2 | 126 / 45.6 |
| 16 | 47.7 / 24.6 |  | 114 / 57.9 | 209 / 108 | 247 / 112 |

In 2D, where a table takes less than 0.6 seconds either way, the derived builder
is 1.1 to 2.5 times as fast from order 2 on. It is slower at order 1 for 13 of
the 37 kernels, and at order 2 for the 3D gradients of Laplace, by at most
12 milliseconds. Peak memory is at most 3 percent above the builder's, and lower
for most tables.

The first table in a process also pays for its kernels. A Loopty with
`Kernel.compile_c` keeps the checked and compiled kernels on disk. The first
process on a machine checks and compiles those its table needs, 6 to 7 seconds in
2D and 12 to 77 seconds in 3D (124 seconds for all seventeen), and
a later one loads them in 0.2 to 0.35 seconds. Counting that, a process that
builds one 3D table is served faster by the derived builder except at order 4
and below for the potentials; one small 2D table is not. A Loopty without `compile_c`
checks the kernels in every process.

No default uses the derived builder. In a process that finds no kept kernels it
would make the first table wait for the check and the compilation, and it needs a C
compiler. Loopty has no way yet to ask whether a kernel is kept without doing
that work ([loopty #737](https://github.com/xywei/loopty/issues/737)), so the
table manager cannot choose the present builder in just those processes.

## How the package is organised

The code separates the three things a table depends on:

- {mod}`volumential.tables.identity.region`: the geometry of the source
  region, through the {class}`~volumential.tables.identity.region.SourceRegion`
  protocol (its faces and the map to the reference frame).
  {class}`~volumential.tables.identity.region.AxisAlignedBox` is the one
  implementation.
- {mod}`volumential.tables.identity.channels`: the homogeneous kernel being
  integrated, through the
  {class}`~volumential.tables.identity.channels.HomogeneousChannel` protocol (its
  degree, its segment, face and volume moments).
  {class}`~volumential.tables.identity.channels.InverseDistanceChannel`, $1/r$ in 3D,
  is the one implementation, or with `target_derivative=0`, `1` or `2` its
  gradient. The coefficient $2 + |\alpha|$ above is
  $d + \deg G + |\alpha|$.
- {mod}`volumential.tables.identity.gradients`: the pieces only a 3D
  gradient needs (the cardinal differentiation, the end faces' rule, the
  offset multiplication of the biharmonic's slab rows, the derivative kernel,
  the threshold divisor).
- {mod}`volumential.tables.identity.log_channel`: the 2D kernel through the
  {class}`~volumential.tables.identity.log_channel.PlanarChannel` protocol
  (its edge moments and their derivatives, and its volume moments).
  {class}`~volumential.tables.identity.log_channel.LogDistanceChannel` is the
  potential, or with `target_derivative=0` or `1` its gradient.
- {mod}`volumential.tables.identity.polyharmonic`: the biharmonic channels,
  {class}`~volumential.tables.identity.polyharmonic.DistancePowerChannel`
  ($r$, a 3D channel) and
  {class}`~volumential.tables.identity.polyharmonic.DistancePowerLogChannel`
  ($r^2 \log r$, a 2D channel), each with `target_derivative` for its
  gradient, or with `power` a higher rung, and
  {class}`~volumential.tables.identity.polyharmonic.EvenPowerChannel` for the even
  powers. A 2D channel with a log term
  supplies what a change of length adds to its kernel
  ({meth}`~volumential.tables.identity.log_channel.PlanarChannel.log_term`):
  the mode integrals for $\log r$, the moments of $|u - \xi|^2$ for
  $r^2 \log r$.
- {mod}`volumential.tables.identity.second_derivatives`: the second
  derivatives of the two biharmonic kernels, which depend on the direction.
  Each channel supplies its face or edge moments per orientation.
- {mod}`volumential.tables.identity.third_derivatives`: their third
  derivatives, built on the second.
- {mod}`volumential.tables.identity.family`: the builder that derives a table
  from a description of the kernel, with
  {mod}`~volumential.tables.identity.family_terms` (the descriptions),
  {mod}`~volumential.tables.identity.family_spatial` and
  {mod}`~volumential.tables.identity.family_planar` (the 3D and 2D rows), and
  {mod}`~volumential.tables.identity.family_kernels` and
  {mod}`~volumential.tables.identity.family_compiled` (the Loopty kernels, their
  schedules and their compiled form).
- {mod}`volumential.tables.identity.layout`: the conversion to the table's
  layout and the public entry points.

{mod}`volumential.tables.identity.routes` plans and evaluates the routes
against the 3D protocols, and {mod}`volumential.tables.identity.planar_routes`
against the 2D ones. Both share the setup, plan, certificate and error types.
The region's `dim` selects the 2D or 3D path.

## Scope of this release

This release builds, on uncut boxes, the 3D Laplace potential table and
its target-gradient tables (`Laplace-Dx`, `Laplace-Dy`, `Laplace-Dz`, up to
order 14), the 2D Laplace potential and target-gradient tables (`Laplace`,
`Laplace-Dx`, `Laplace-Dy`), and the 3D and 2D biharmonic potential and
target-gradient tables (`Biharmonic`, `Biharmonic-Dx` and so on), with the
biharmonic's second and third derivatives as internal bases, and nothing
else. Recipes assemble other kernels' tables from these. The interface is shaped for these
extensions:

- the higher polyharmonic rungs, $r^{2m-1}$ in 3D and $r^{2m} \log r$ in 2D;
- other source regions: a box clipped by a plane, for cut cells.

None of them is implemented, and
{func}`~volumential.tables.identity.layout.build_identity_table` refuses every other
`(dim, kernel_type)`. Duffy quadrature remains the reference, and the table
manager's automatic builder for every other kernel, except those assembled
from these tables ({ref}`requests-auto-builds-by-recipe`), and for the orders
above a pair's limit.

## What is tested

`test/test_identity_tables.py` (3D) checks each piece against an independent
computation: the change of basis, the edge closed form against adaptive
quadrature, the two face methods and the three routes against each other,
and row sums against the closed-form potential of a homogeneous box. It
checks whole tables against Duffy-built tables at low order, and rows and
whole tables against stored high-precision reference entries at orders 3 to
16. Those references are computed in extended precision by methods that share
nothing with the identity; the generator is
`test/reference_data/generate_identity_laplace3d_references.py`. The tests
also read every entry back through the table's symmetry reconstruction,
check the level scaling, the cache round trip, the small-order cap, coverage
of every 2:1 orbit class, and the refusals. Measured accuracy and build times
are in {doc}`../benchmarks/identity-laplace3d`.

`test/test_identity_tables_2d.py` does the same for the 2D tables. It also
checks the edge closed form and its derivatives on the segment and at its
ends, gradients against finite differences, Dy as the axis swap of Dx, and
the 2D level law with its log term. Its references are generated by
`test/reference_data/generate_identity_laplace2d_references.py`, by a
triangle decomposition from the target with the $\log t$ part integrated
exactly, and by a quadtree for exterior targets. Its measurements are in
{doc}`../benchmarks/identity-laplace2d`.

`test/test_identity_tables_biharmonic.py` covers the biharmonic tables in
both dimensions. It checks the edge moments of $r$ and of $r^2 \log r$
against adaptive quadrature (the latter on the segment and at its ends), the
face methods and the routes against each other, the centre potentials, the
log term and the kernel convention against independent computations, and the
Laplacian of the rows against the Laplace rows. Whole tables are compared
with Duffy-built ones at low order, every entry is read back through the
table's symmetry reconstruction, and the tests check the level and extent
relations, the cache round trip at two levels, the threshold changes above,
every 2:1 orbit class, and the refusals. Rows and whole tables are compared
with stored references at orders 3 to 16, generated in extended precision by
`test/reference_data/generate_identity_biharmonic3d_references.py` and
`generate_identity_biharmonic2d_references.py`. Measurements are in
{doc}`../benchmarks/identity-biharmonic`.

`test/test_identity_tables_biharmonic_gradients.py` covers the biharmonic
gradients in both dimensions: the edge derivatives against adaptive
quadrature, the offset multiplication against Gauss quadrature, the routes
against each other, and the rows against stored references at orders 3 to 16
(`test/reference_data/generate_identity_biharmonic_gradient_references.py`).
A second check at orders up to 5 integrates by parts with face integrals of
its own. Whole tables are compared with Duffy-built ones at orders 1 and 2 and
read back entry by entry.

`test/test_identity_tables_biharmonic_second_derivatives.py` covers the
biharmonic's second derivatives: the line and edge moments against adaptive
quadrature, the two face methods and the routes against each other, and the
rows against stored references at orders 3 to 16
(`test/reference_data/generate_identity_biharmonic_second_derivative_references.py`).
At orders up to 5 the rows are also an integration by parts of the first
derivatives' rows, with the face integrals computed in the test, and at every
order tested their trace is the Laplace row: $\Delta r = 2/r$, and
$\Delta (r^2 \log r) = 4 \log r + 4$. Whole tables are compared with
Duffy-built ones at orders 1 and 2 and read back entry by entry with their
signs, and one test assembles the Laplace table from the diagonal ones.

`test/test_identity_tables_biharmonic_third_derivatives.py` does the same for the
third derivatives, against the integrals of $d_k/r^d$ and $d_i d_j d_k/r^{d+2}$
that `test/reference_data/generate_stress_references.py` computes. The
integration by parts splits off each of the three derivatives in turn, for targets
inside the box and outside, and the traces are the Laplace gradient's rows. Both
would show a missing contact term.
`test/test_stress_tables.py` covers the recipes: the formulas above
symbolically in $\mu$ and $\nu$ for every component, the cancellation, the tables
against the same references and against Duffy quadrature, the elastic stress against
the one formed from the displacement's derivative tables, the records, and solves
for a stress component with a known solution in 2D and 3D.

`test/test_identity_tables_gradient3d.py` covers the 3D gradient tables. It
checks the cardinal differentiation matrix, the three routes against each
other, rows against finite differences of the potential rows and their sums
against the closed-form gradient of a homogeneous cube, the axis and
reflection symmetries, and the absence of floating-point warnings at the
box's edges and corners. Whole tables are compared with Duffy-built ones at
orders 1 and 2, every entry is read back through the table's symmetry
reconstruction with its sign, and the tests check the level law, the cache
round trip, the threshold, a route for every row up to order 14, every 2:1
orbit class, the refusals above order 14, and that the table manager's
automatic builder builds these tables up to order 14 with the same bits (at
orders 1 to 3 by default, at every order in the full-accuracy tier). Rows are compared with stored references at
orders 3, 5, 8 and 12, and at orders 13 and 14 with the extended reference
file. At order 8 whole tables are built, and their values
at the 156 table entries the reference file lists, read back through the
symmetry reconstruction, are compared with the references; the other
entries are not compared. The references are generated in extended
precision by `test/reference_data/generate_identity_laplace3d_gradient_references.py`.

`test/test_identity_family.py` covers the derived builder: the terms and their
derivatives, the lines and faces of every member against quadrature, its rows
against those of the hand-written builder, whole tables, and the stored
references.

`test/test_identity_tables_node_budget.py` covers the node budget and the
ceiling. It checks the settings, that every row with a route within the
budget keeps its route, node counts and bits (on every row of every case at
order 3 in 3D and 5 in 2D by default; at every order up to 10 in 3D, 8 for
the gradients, and 16 in 2D in the full-accuracy tier), that rows next to a corner which need more nodes than
the budget are planned beyond it and meet the bars against the stored
references and the closed-form cube potential and gradient (at order 3 with
the threshold capped at 1, and the eight such rows of the 3D gradients at
order 14), that blocked tensor rows equal unblocked ones, the refusal above
the ceiling with the counts it needs, explicit caps as hard limits, and the
Gauss rules against 40-digit rules on both sides of the 512-node switch.
