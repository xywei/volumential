# Identity-built near-field tables

A near-field table entry is the integral of one cardinal source mode against
the kernel over the source box, evaluated at one target point of one List 1
case. {mod}`volumential.tables.table` computes every stored entry by its own
Duffy quadrature. This page describes the second builder,
{mod}`volumential.tables.identity`. It builds the 3D Laplace table from exact
recurrences: a dimension-reducing identity turns the volume integrals into
face integrals, and those into edge integrals, which have a closed form.
Targets far from the box go to Gauss quadrature instead. Both builders fill
the same symmetry representatives in the same layout, so a table from either
one works anywhere a near-field table is used.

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
admissible when its $m_k$ is at most the row node cap ($8q + 32$ by default),
and T when all three are. Among the admissible routes the builder takes the
one with the least counted cost. A row with no admissible route, or a
semi-analytic face that would need more nodes than the face cap ($32q$), is
refused with {class}`~volumential.tables.identity.routes.IdentityRouteError`. The
builder has no fallback, and nothing is stored or registered after a
refusal.

The threshold is set from an error target $\varepsilon$ (by default
$10^{-11}$ of the table scale):

$$
\tau = \min\Bigl(\tau_{\max},\; \max\Bigl(1, \frac{\varepsilon}{u A^3 \kappa}\Bigr)\Bigr),
$$

where $u$ is the unit roundoff, $A$ the per-axis amplification of the change
of basis, and $\kappa$ the ratio of the box's centre potential to the
table's scale. The scale is taken from the table itself: the largest entry of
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
  is the one implementation. The coefficient $2 + |\alpha|$ above is
  $d + \deg G + |\alpha|$.
- {mod}`volumential.tables.identity.layout`: the conversion to the table's
  layout and the public entry points.

{mod}`volumential.tables.identity.routes` plans and evaluates the routes
against these two protocols.

## Scope of this release

This release builds the 3D Laplace potential table on uncut boxes and
nothing else. The interface is shaped for these extensions:

- other homogeneous channels: $\log r$ in 2D, $r^{2m-1}$, and their target
  derivatives, from which other kernels' tables are assembled;
- other source regions: a box clipped by a plane, for cut cells.

None of them is implemented, and
{func}`~volumential.tables.identity.layout.build_identity_table` refuses every other
`(dim, kernel_type)`. Duffy quadrature remains the default builder and the
reference.

## What is tested

`test/test_identity_tables.py` checks each piece against an independent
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
