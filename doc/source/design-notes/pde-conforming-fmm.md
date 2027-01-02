# PDE-conforming boxcode and muted-mode compression

*Implemented in `volumential.fmm.pde_conforming`
({mod}`~volumential.fmm.pde_conforming.config`,
{mod}`~volumential.fmm.pde_conforming.basis`,
{mod}`~volumential.fmm.pde_conforming.kernels`, and
{mod}`~volumential.fmm.pde_conforming.engine`). Enabled by default
(`pde_conforming="auto"`) for `quad_order >= 3` in 2D and `quad_order >= 4`
in 3D on both
{class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler` and
{class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`; at
`quad_order = 3` in 3D the default runs the plain tables
(see {ref}`pde-conforming-accuracy`).*

## Why PDE-conforming compression works

Standard table-based List 1 evaluation maps $q^d$ nodal source values in each
source box to $q^d$ nodal target values in each target box, costing $O(q^{2d})$
operations per interacting box pair ($O(q^6)$ in 3D). For linear constant-coefficient
PDEs, almost all of those degrees of freedom are redundant for off-self and
far-field interactions.

### 1. Local particular solution + homogeneous conforming target space

On any leaf box $B$ of width $b$, Volumential expands the source density $f|_B$
into tensor-product Chebyshev modes $T_{\mathbf{m}}(2\hat{\mathbf{x}})$ via $d$
separable 1D contractions ($O(d\,q^{d+1})$) and computes an exact
$O_h$-symmetric local polynomial particular solution $u_p$ on $B$ solving
$\mathcal{L} u_p = f$:

- **Second-order scalar PDEs** (Laplace, Helmholtz, Yukawa):
  $(-\Delta_{\text{unit}} + \hat{\sigma}) \hat{u}_p = f$, solved via
  parity-blocked minimum-norm pseudoinverses $S_{\text{lap}}$ on homogeneous
  monomial layers (and convergent Neumann series
  $\sum_{j \ge 0} (-\hat{\sigma} S_{\text{lap}})^j S_{\text{lap}}$ when
  $\hat{\sigma} = b^2 \sigma \ne 0$, guarded by $|\sigma| b_{\max}^2 \le 25$).
- **Fourth-order and tensor PDEs**: Biharmonic ($\hat{u}_p = S_{\text{lap}}^2 f$),
  Stokeslet, Stresslet, Elasticity (Navier–Cauchy), and Brinkmanlet, built from
  exact axis-derivative combinations of $S_{\text{lap}}$, $S_{\text{lap}}^2$,
  and $S_{\text{neu}}(\hat{\sigma})$, plus analytical target/source axis
  derivatives.

Once $u_p$ is subtracted on the self-box, the remaining potential $u - u_p$ on
$B$ — combining the self-box harmonic residual, **all** off-self List 1
neighbors, and the far-field local expansion (L2P) — satisfies the homogeneous
PDE $\mathcal{L}(u - u_p) = 0$ on $B$. It therefore lies inside Sumpy's
`LinearPDEConformingVolumeTaylorLocalExpansion` target space $\mathcal{H}_p$ of
dimension $n_{\text{tgt}} = O(p^{d-1})$ rather than $q^d$ (for example,
$(p+1)^2$ harmonic modes in 3D instead of $q^3$ nodes).

The column-equilibrated weighted least-squares projector $P_{\mathcal{H}}$
(built once per unit box or active level in
{mod}`volumential.fmm.pde_conforming.basis`) compresses every active List 1
interaction case matrix onto $\mathcal{H}_p$. It is rank-revealing: where
some modes of $\mathcal{H}_p$ vanish at every Gauss–Legendre node (see
{ref}`pde-conforming-accuracy`), they are dropped, and $V_{\mathcal{H}}
P_{\mathcal{H}}$ is still the weighted orthogonal projection of nodal values
onto everything $\mathcal{H}_p$ can represent at the nodes.

$$
T^{\text{comp}}_{c} = P_{\mathcal{H}} \bigl(M_c V_{\text{src}} - \delta_{c,\text{self}}\, S_{\text{act}}\bigr),
$$

so both off-self and self-residual List 1 interactions accumulate directly into
a compact modal vector $u_{\mathcal{H}} \in \mathbb{K}^{n_{\text{tgt}}}$ per
target box.

(pde-conforming-muted-stripping)=
### 2. Muted bubble stripping ($O(q^6) \to O(q^4)$ in 3D)

On the source side, interior bubble functions vanishing to sufficient order on
$\partial B$ generate **identically zero** potential outside $B$. With the box
boundary factor $\Phi(\hat{\mathbf{x}}) = \prod_{a=1}^d (1 - 4\hat{x}_a^2)$:

- **Second-order PDEs** ($q \ge 5$, i.e. $\max_a m_a \ge 4$): source modes
  $f_{\text{mut}} = (-\Delta + \hat{\sigma})(\Phi^2 w)$ produce exterior
  potential $0$ outside $B$ and exact local potential $\Phi^2 w$ inside $B$.
- **Fourth-order PDEs** ($q \ge 9$, i.e. $\max_a m_a \ge 8$): source modes
  $f_{\text{mut}} = (-\Delta)(-\Delta + \hat{\sigma})(\Phi^4 w)$ vanish
  identically outside $B$.

`_strip_muted_bubbles_basis` in {mod}`volumential.fmm.pde_conforming.basis`
constructs a parity-preserving oblique active/muted decomposition

$$
R_{\text{act}} P_{\text{act}} + M_{\text{mut}} P_{\text{mut}} = I
$$

by selecting pivots independently within each of the $2^d$ parity sectors.
The pivots come from Gram–Schmidt with degree priority: at each step, among
the candidate modes whose deflated row keeps at least half of the largest
remaining norm, the highest-degree one is taken, and modes of total degree
below 4 (8 for fourth-order PDEs) are never muted. A purely greedy
highest-degree choice, used until 2026-12, made $\|P_{\text{act}}\|_\infty$
grow to $4 \times 10^4$ at $q = 8$, $10^8$ at $q = 10$ and $10^{16}$ at
$q = 14$ (Laplace), and to $10^{10}$ at $q = 8$ with $|\hat{\sigma}| = 6.25$;
the identity check failed at $q = 10$ and for Helmholtz and Yukawa at
$q = 8$. With degree priority $\|P_{\text{act}}\|_\infty$ is at most 2.4 at
$q = 8$ and 4.2 at $q = 10$ for $\hat{\sigma}$ from $-25$ to $25$, 6.9 at
$q = 12$ with $|\hat{\sigma}|$ up to 25, and 10 at $q = 14$ (Laplace), and the
identity residual stays below $10^{-12}$. The checks are absolute: the
identity must hold to $10^{-10}$ and $\|P_{\text{act}}\|_\infty$ must not
exceed $10^3$, so an ill-conditioned split is refused rather than used. All off-self List 1 interactions and far-field P2M operate solely on
the stripped active modes `src_act` $= P_{\text{act}}\,\text{src\_raw}$ of
dimension $n_{\text{src}} = q^d - (q - 4)^d = O(q^{d-1})$ (for second-order
PDEs at $q \ge 5$ with `source_truncation="max"`). Paired with the
$O(q^{d-1})$ target space $\mathcal{H}_p$, compressed 3D List 1 drops from
$O(q^6)$ to $O(q^4)$ work per pair.

Inside its own box a muted bubble does contribute, and $u_p$ is the particular
solution $S_{\text{up}}$ of the **whole** density. The stored self core covers
the active modes only. The muted modes' share of the projected self-residual is
known in closed form, because their exact self potential is
$U_{\text{mut}} = \Phi^2 w$ ($\Phi^4 w$ for fourth-order PDEs), so it is folded
into the operator that acts on the unstripped source modes `src_raw`:

$$
S_{\text{raw}} = S_{\text{up}} - Q_{\mathcal{H}} Q_{\mathcal{H}}^* W
\bigl(S_{\text{up}} - S_{\text{act}} P_{\text{act}} - U_{\text{mut}} P_{\text{mut}}\bigr),
$$

where $W$ holds the quadrature weights and $Q_{\mathcal{H}}$ is a
$W$-orthonormal basis of the range of $V_{\mathcal{H}}$ at the nodes. This has
the size and the cost of $S_{\text{up}}$ and gives the node values of an
unstripped run, up to rounding and SVD truncation.

- **Why not the active part alone.** The split form
  $S_{\text{act}} P_{\text{act}} + U_{\text{mut}} P_{\text{mut}}$, used until
  2026-12, takes the particular solution of the active part. That part has
  high-degree content even when the density has none. The bracket above is a
  homogeneous solution of degree up to $3q - 3$ for 3D Laplace, and a smaller
  $\mathcal{H}_p$ truncates it.
- **Why an orthonormal basis.** $V_{\mathcal{H}} P_{\mathcal{H}}$ is the same
  projection in exact arithmetic, but it amplifies rounding through the
  near-null directions of $V_{\mathcal{H}}$ (smallest kept singular value
  $2 \times 10^{-8}$ at $q = 10$). Applied to the bracket at $q = 10$ it breaks
  the reflection symmetry by $9.5 \times 10^{-11}$ and is off by
  $2 \times 10^{-8}$ against a 40-digit projection. The parity fold's tolerance
  of $10^{-11}$ catches this. Removing only the cross-parity part would pass the
  fold and leave an error of $7 \times 10^{-9}$. With the orthonormal basis the
  two numbers are $5 \times 10^{-16}$ and $1 \times 10^{-11}$, where the largest
  entry of the bracket is 320.
- **Where the split form stays.** Fourth-order PDEs in 3D. Their default degree
  does not follow a measured rule and is far below the remainder's. For the 3D
  biharmonic at $q = 9$ and 10 the whole-density form was up to 1.9 times less
  accurate against the plain tables inside the tree (and 2 to 12 times more
  accurate next to its boundary, on one density), so those kernels are
  unchanged.
- **What it costs.** A density made only of muted bubbles was exact in the split
  form and now carries the projection error of every other density. See
  {ref}`the measurements below <pde-conforming-whole-density>`.

*(For parameterized inhomogeneous PDEs with $\sigma \ne 0$, muted-bubble
stripping is enabled automatically on uniform single-level leaf distributions
and skipped on multi-level adaptive trees where $\hat{\sigma} = b_\ell^2 \sigma$
varies across levels.)*

### 3. $2^d$-way parity blocking and positive-octant butterfly

Every Chebyshev mode, monomial layer, and Cartesian Taylor mode in
$\mathcal{H}_p$ has a definite axis-reflection parity bitmask
$p \in \{0, \dots, 2^d - 1\}$. Evaluating nodal outputs only on the positive
octant ($n_{\text{oct}} = \lceil q/2 \rceil^d$ nodes) and separating columns by
parity turns dense $(q^d, n_{\text{in}})$ maps (P2M, $S_{\text{up}}$,
$V_{\mathcal{H}}$, and L2P tails) into structurally sparse CSR matrices with
$2^d$ disjoint blocks — $4\times$ fewer nonzeros in 2D and $8\times$ fewer in
3D. For FMMLib's complex spherical/cylindrical expansions, an exact $2^d$
Walsh–Hadamard reflection fold achieves the same octant factorization without
requiring Cartesian column parity.

Once the positive-octant parity values $y_{\text{oct}}[b, p, \text{oi}]$ are
computed, a single butterfly sum over the $2^d$ parities reconstructs all $q^d$
Gauss–Legendre nodal values and scatters them into global tree order.

(pde-conforming-list1-fold)=
### 4. Folding mirrored neighbours in List 1

The matrices of two source boxes at mirrored offsets differ only by signs. With
$k \in \{0,1\}^d$ the parity class of a mode and $D(e)$ the diagonal of the signs
$(-1)^{|e \wedge k|}$, the matrix at the offset mirrored in the axes $e$ is
$D(e)\, T\, D(e)$. The module {mod}`volumential.fmm.list1_fold` uses this in two
forms:

- **Gather**: add the sources of one target with signs first,
  $G_\delta = \sum_e (-1)^{|e \wedge \delta|} f_e$, then multiply once:
  $u|_k = \sum_s T[k, s]\, G_{k \oplus s}|_s$.
- **Scatter**: multiply one source once,
  $W_\delta|_k = T[k, k \oplus \delta]\, f|_{k \oplus \delta}$, then give each
  mirrored target $u_e|_k = \sum_\delta (-1)^{|e \wedge \delta|} W_\delta|_k$.

Up to eight neighbours share one product, so the 26 neighbours of a box in a
uniform 3D mesh need 7 products. A fine target on a 2:1 balanced tree never has
two mirrored coarse neighbours, but a coarse source has mirrored fine targets, so
that size relation uses the scatter form. The plan takes for each matrix the form
that needs fewer products. Both forms are exact for every matrix. Missing
neighbours are zero terms. Related symmetry and parity-exploitation techniques
for hierarchical and tensor-grid operators appear in
[Hackbusch (2008)](https://doi.org/10.1007/s00211-008-0171-9) and
[Kohnke et al. (2021)](https://doi.org/10.1177/1094342020964857).

The option is `list1_fold`, with the values `"auto"` (default), `True` and
`False`, validated strictly via
{func}`~volumential.fmm.list1_fold.validate_list1_fold` (any other value raises
`ValueError`). `True` raises
{class}`~volumential.fmm.list1_fold.List1FoldUnsupportedError`
where the fold is not available.

| Path | Fold | What `"auto"` does |
| --- | --- | --- |
| {class}`~volumential.fmm.pde_conforming.config.PDEConformingConfig` with `backend="loopty-c"` | uniform and adaptive trees, fp64, fp32 and complex, one or several right-hand sides | folds in 3D |
| same with `backend="opencl"` (CPU or GPU) | same, not timed on a GPU yet | not folded |
| both, `precision="fp16"` | refused | not folded |
| {meth}`List1FactoredTable.apply_grid <volumential.fmm.list1_factored_table.List1FactoredTable.apply_grid>` and {class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` | both factoring modes | folds from order 4, 8 boxes and 4096 nodes on |

One plan ({class}`~volumential.fmm.list1_fold.List1FoldPlan`) and one set of
Loopty kernels serve both backends. The kernels state three steps: add the
sources, multiply, add to the targets. Each has a schedule for compiled C and one
for OpenCL. Low-rank orbit tables are multiplied out before they are folded. The
folded engine always uses orbit-resident tables. For wavenumber or screening
sweeps on a fixed tree, callers can reuse the fold plan and update packed tables
in place without re-planning: transform dense `(q^3, q^3)` blocks into the
folded modal layout with
{meth}`~volumential.fmm.list1_factored_table.List1FactoredTable.dense_block_to_modal`
(factored tables) or `modal_fold_list1_blocks_3d` (graded dense folds in
{mod}`volumential.fmm.list1_fold`), and combine pre-packed term tables via
{meth}`~volumential.fmm.list1_fold.List1FoldPlan.combine_packed_tables` or
`GradedDenseFold.combine_packed_tables`.

**Measured times.** Near field of the Native-C engine with `list1_fold=False` and
`True`, encoding and decoding included, 3D Laplace on PDE-conforming projected
tables, fp64, medians of 11 runs in turn on a shared AVX-512 machine, 1 and 4
threads. The ratios below compare the folded path against Volumential's own
unfolded projected-table code (not against batched dense BLAS on plain tables).
The uniform mesh has 512 boxes, the graded trees have 1114 and 1772 boxes:

| Order | Uniform, 1 / 4 threads | Graded (1114), 1 / 4 threads | Graded (1772), 1 / 4 threads |
| --- | --- | --- | --- |
| 4 | 2.4 / 1.4 times faster | 12.5 / 19.6 | 8.8 / 13.6 |
| 6 | 4.2 / 3.0 | 5.1 / 8.4 | 3.8 / 5.8 |
| 8 | 5.4 / 4.7 | 4.3 / 5.6 | 3.5 / 3.4 |
| 10 | 4.4 / 3.9 | 3.1 / 3.8 | 2.7 / 3.1 |
| 12 | 3.5 / 3.1 | 2.7 / 3.1 | 2.8 / 2.3 |

On an AVX2 machine the gain was 1.8 to 23 times on the same uniform mesh and the
smaller graded tree for orders 4 to 8.

These gains have two causes: fewer products, and kernels that replace many small
compiled calls by a few large ones. The second matters most at low order. The
whole solve gains less, since the far field does not change: 1.3 times on the
smaller graded tree at orders 6 and 8 with 1 thread, 1.8 and 1.6 times with 4
threads.

Several right-hand sides at once use the same plan, one after the other. With 4
threads and 4 densities on the uniform mesh the near field took 13, 52 and 205 ms
at orders 4, 6 and 8, against 111, 1200 and 4940 ms unfolded. The unfolded batch
has no compiled-C form and runs on the OpenCL queue, which explains most of this
gap.

On the uniform mesh with 512 boxes and with 1 thread,
{class}`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` computes the near
field 2.1 to 3.2 times faster (`"pde_conforming"`) and 2.2 to 4.6 times faster
(`"exact_orbit"`) for orders 4 to 12, and the whole solve 1.1 to 2.8 times faster.
No 4-thread numbers are given here. In the unfolded path of this solver the
threads of OpenBLAS and of OpenMP compete for the same cores, which can slow it
down more than ten times, so a comparison would mostly show that. At order 2, and
at order 3 in `"exact_orbit"` mode, the fold can be up to 1.3 times slower, since
the compiled calls have a fixed cost.

**First call.** The kernels do not depend on the order or on the tree, only on
the number type and on how many boxes share a product. With an empty compile
cache the first folded apply took about 3 s, as long as the first unfolded one.
Later processes find the compiled kernels in the cache and need 0.1 to 0.3 s.

**Memory.** The fold stores each orbit matrix once per axis permutation in use. On
graded trees these copies take about 1.7 to 2 times the memory of the orbit
tables, next to those tables (order 8: 26 MB next to 15 MB). On uniform meshes they
are a little smaller than the orbit tables. For the factored tables they are about
the size of the tables, and up to twice that in `"exact_orbit"` mode at order 12.
Compiled C also keeps sorted copies of the modes and up to about 4 MB of row data
per thread. For the factored tables this can be more than the matrices: order 8
with 512 boxes and 1 thread keeps 26 MB next to 4 MB of tables. All of this has its
own entries, `list1_fold_bytes` of the engine and of the memory report of a
factored table; `table_bytes` does not contain it. Pass `list1_fold=False` if
memory matters more than time.

**Accuracy.** With the same tables, the folded and unfolded List 1 modes agree to
1e-15 in fp64 and 3e-7 in fp32, relative to the largest value. Decoding to nodal
values amplifies this to 1e-14 at order 8 and 4e-12 at order 12.

On uniform meshes the unfolded default does not use the same tables. It uses one
table per offset, cut to low rank with the tolerance of the solver, while the
folded path uses the orbit tables without such a cut. The two then differ by an
amount that follows `tol`. For a density of random noise at the nodes, relative to
the largest value of the near field:

| Order | `tol=1e-3` | `tol=1e-6` | `tol=1e-9` |
| --- | --- | --- | --- |
| 6 | | 4.3e-8 | |
| 8 | 2.5e-4 | 1.4e-7 | 7e-11 |

For a smooth density at order 8 and `tol=1e-6` the difference is 1.8e-9. The
folded path is the more accurate one: it differs from the plain tables by
1.6e-12 at `tol=1e-13`, where the cut plays no role.

(pde-conforming-accuracy)=
## Accuracy of the compressed near field

### Where the error comes from

On each target leaf $B$ the PDE-conforming path returns, at the $q^d$
Gauss–Legendre nodes of $B$,

$$
u_h = u_{\text{far}} + u_p + V_{\mathcal{H}} P_{\mathcal{H}}\, r,
\qquad
r = \sum_{c \in \text{List 1}(B)} M_c f_c - u_p ,
$$

where $u_{\text{far}}$ is the far field (the local expansion, decoded
exactly), $u_p$ the particular solution on $B$, $M_c$ the plain List 1 case
matrices and $f_c$ the source values of the neighbour (or self) box $c$. The
plain table path returns $u_{\text{far}} + \sum_c M_c f_c$, so

$$
u_h - u_{\text{plain}} = -\,(I - V_{\mathcal{H}} P_{\mathcal{H}})\, r
$$

at the nodes, and nothing else differs. Every $T^{\text{comp}}_c$ is linear
and the modal vectors are summed before the single decode, so projecting each
case and summing is the same as projecting the assembled remainder $r$; only
$r$ matters.

### The yardstick: assembled fields at the nodes

The field of a single source box is singular at that box's faces, because
its density jumps to zero there. The remainder of one List 1 pair is therefore
not smooth on $B$ when the source box is $B$ or touches it, and its projection
error near the faces is large. Even the plain tables, evaluated anywhere but at
the nodes, are inaccurate near faces and corners. Neither is the quantity a
user sees. For a smooth density the jumps of neighbouring boxes cancel in the
sum, up to the mismatch of neighbouring boxes' interpolants on their shared
faces, which is of the size of the discretisation error, and $r$ is a smooth
field that satisfies the homogeneous PDE on $B$ to that accuracy. The
accuracy that matters is that of the assembled potential of a smooth density
at the nodes, against the exact potential and against the same run on plain
tables. The measurements below use that yardstick.

### What $\mathcal{H}_p$ has to resolve

$r$ is not low-degree. The particular solution $u_p$ is a polynomial solution
for the full tensor Chebyshev interpolant of the density, of total degree up
to $3(q - 1) + 2$; any polynomial particular solution of that interpolant has
that degree, and the minimum-norm $u_p$ is not orthogonal to the homogeneous
solutions. So $r = u - u_p$ carries a homogeneous-solution component up to
about that degree, on top of the neighbours' smooth fields. A particular
solution orthogonal to the homogeneous polynomials lowers the needed degree
by only about two. A target space that stops
far below it truncates smooth content of $r$, and those errors do not cancel
when the boxes are put together; the fix is the degree, not cancellation.
With the 3D default $p = q + 1$ used until 2026-12, the node error exceeded the
plain tables' on every tree and density of the table below: by factors of 1.6
to 14 at $q = 4$, 25 to 230 at $q = 6$, and 83 to 6,300 at $q = 8$. At
$q = 6$ and 8 on 8 leaves it exceeded the solution itself, and $q = 10$ did
not run.

Two facts of the $q^d$ grid shape the rule. Some homogeneous solutions vanish
at every node — for Laplace in 3D, from degree $2q - 2$ for $q \le 6$ and from
higher degrees for larger $q$ — so $V_{\mathcal{H}}$ loses rank at the nodes
from there on. Such modes cannot change a node value, and the rank-revealing
$P_{\mathcal{H}}$ drops them; the projector used until 2026-12 refused any
rank-deficient basis, which ruled out every degree above about $2q - 3$. And
$\dim \mathcal{H}_p = (p + 1)^2$ in 3D must not exceed the $q^3$ nodes.

### The default rule

For second-order PDEs in 3D the default is

$$
p = 3q - 5 \quad (q \ge 3), \qquad (3q - 4)^2 \le q^3 ,
$$

(`_required_harm_deg` and `_default_harm_deg` in
{mod}`volumential.fmm.pde_conforming.basis`). For any nodal field the
projection obeys

$$
\|(I - V_{\mathcal{H}} P_{\mathcal{H}})\, r\|_\infty \le (1 + \Lambda)
\min_{h \in \mathcal{H}_p} \|r - h\|_\infty \quad \text{at the nodes},
\qquad \Lambda = \|V_{\mathcal{H}} P_{\mathcal{H}}\|_\infty ,
$$

so the degree controls the best-approximation error and the Lebesgue constant
$\Lambda$ its amplification. At the rule:

| $q$ | $p$ | modes | rank at the nodes | $\Lambda$ |
| --- | --- | --- | --- | --- |
| 4 | 7 | 64 | 55 | 2.9 |
| 6 | 13 | 196 | 182 | 4.8 |
| 8 | 19 | 400 | 393 | 8.8 |
| 10 | 25 | 676 | 674 | 12.7 |

Two degrees fewer is not enough: at $q = 10$ with 512 leaves, $p = 23$ left
the node error 12 times the plain tables' on the compactly supported density
below, and at $q = 8$, $p = 17$ left it 3.3 times on 64 leaves and 5.3 times
on 512, while $p = 3q - 5$ matches them in both cases. 2D defaults and the
fourth-order defaults are unchanged.

At $q = 3$ the rule gives $p = 4$, the largest degree the 27 nodes accept
($\mathcal{H}_5$ has 36 modes). It does not reach plain-table accuracy: for
3D Laplace on uniform trees of 64, 512 and 4,096 leaves and an adaptive tree, over five
densities, the node error was 1.0 to 1.9 times the plain tables' (the earlier
$p = 3$ gave 1.2 to 39). So the default `pde_conforming="auto"` runs the plain
tables at $q = 3$ in 3D and is never less accurate than they are there; the
compressed route, at that accuracy, runs only when requested with
`pde_conforming=True`, a
{class}`~volumential.fmm.pde_conforming.config.PDEConformingConfig` or a dict.
That ratio covers only the measured case, Laplace at the default degree;
fourth-order kernels (default degree 2 at $q = 3$) and explicit degrees were
not measured at this order. In 2D the default still compresses from $q = 3$.

### Measured accuracy and cost

Laplace. Node error over $\max |u|$: the plain tables' ("plain error"), and
the PDE-conforming default's over the plain tables', minimum to maximum over
five densities, before (degree $q + 1$) and after (degree
$3q - 5$); near-field and whole-pass times over the plain path's, warm, from
the same runs as the "after" column.

| $q$ | tree (leaves) | plain error | before | after | near field | whole pass |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | uniform, 64 | 1.8e-2 to 3.7e-1 | 1.6 to 7.8 | 0.95 to 1.35 | 0.63 | 0.95 |
| 4 | uniform, 512 | 2.6e-3 to 6.6e-2 | 2.1 to 10 | 0.98 to 1.15 | 0.12 | 0.79 |
| 4 | uniform, 4,096 | 6.5e-5 to 2.6e-3 | 2.6 to 14 | 0.99 to 1.02 | 0.036 | 0.59 |
| 4 | adaptive, 694 | 6.5e-5 to 3.1e-3 | 2.7 to 14 | 1.00 to 1.02 | 0.12 | 0.77 |
| 6 | uniform, 8 | 5.1e-2 to 5.4e-1 | 25 to 130 | 0.87 to 1.14 | 0.76 | 0.78 |
| 6 | uniform, 64 | 4.2e-3 to 1.4e-1 | 59 to 230 | 0.97 to 1.05 | 0.11 | 0.52 |
| 6 | uniform, 512 | 4.8e-5 to 5.7e-3 | 47 to 150 | 1.00 to 1.03 | 0.027 | 0.21 |
| 6 | adaptive, 694 | 2.7e-7 to 1.3e-3 | 39 to 140 | 0.99 to 1.01 | 0.030 | 0.28 |
| 8 | uniform, 8 | 1.2e-2 to 2.2e-1 | 1,200 to 6,300 | 1.00 to 1.19 | 0.19 | 0.22 |
| 8 | uniform, 64 | 2.5e-4 to 2.3e-2 | 1,700 to 4,600 | 0.99 to 1.05 | 0.042 | 0.16 |
| 8 | uniform, 512 | 9.4e-7 to 4.7e-4 | 83 to 2,700 | 0.99 to 1.03 | 0.032 | 0.071 |
| 10 | uniform, 8 | 3.2e-3 to 8.4e-2 | refused | 1.00 to 1.26 | 0.092 | 0.10 |
| 10 | uniform, 64 | 2.2e-5 to 5.0e-3 | refused | 0.99 to 1.01 | 0.057 | 0.091 |
| 10 | uniform, 512 | 1.5e-6 to 2.8e-4 | refused | 0.99 to 1.01 | 0.039 | 0.050 |

Helmholtz ($k = 10$) and Yukawa ($\lambda = 10$), four densities, same
columns. Muted stripping is on for the uniform trees and off on the adaptive
ones, where $\hat{\sigma}$ varies by level:

| kernel | $q$ | tree (leaves) | plain error | before | after | near field | whole pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Helmholtz | 6 | uniform, 8 | 8.2e-3 to 5.5e-1 | 31 to 510 | 0.98 to 1.09 | 0.68 | 0.74 |
| Helmholtz | 6 | uniform, 64 | 3.3e-5 to 7.1e-2 | 370 to 2,700 | 0.99 to 1.05 | 0.10 | 0.38 |
| Helmholtz | 6 | adaptive, 694 | 2.7e-7 to 2.3e-5 | 42 to 140 | 1.00 to 1.00 | 0.068 | 0.31 |
| Helmholtz | 8 | uniform, 64 | 1.4e-6 to 8.9e-3 | refused | 1.00 to 1.04 | 0.084 | 0.17 |
| Yukawa | 6 | uniform, 8 | 4.5e-3 to 3.4e-1 | 110 to 1,500 | 0.93 to 1.20 | 0.70 | 0.74 |
| Yukawa | 6 | uniform, 64 | 3.9e-5 to 6.1e-2 | 430 to 4,200 | 0.99 to 1.20 | 0.11 | 0.42 |
| Yukawa | 6 | adaptive, 694 | 2.8e-7 to 1.2e-5 | 44 to 140 | 1.00 to 1.00 | 0.075 | 0.23 |
| Yukawa | 8 | uniform, 64 | 1.2e-6 to 8.4e-3 | refused | 1.00 to 1.05 | 0.11 | 0.19 |

The near field at the rule costs more than at $q + 1$ — the compressed tables
grow with $(p + 1)^2$: for a real kernel on a uniform tree, with muted
stripping, they take 39 MB at $q = 8$ and 114 MB at $q = 10$; complex kernels
take twice that, and an adaptive tree needs one compressed matrix per
interaction case and level pair (198 MB for Helmholtz at $q = 6$ on the
adaptive tree above) — but it stays a small fraction of the plain path's from
512 leaves on. The warm set-up (compression of the dense case matrices) took 0.9
to 6.3 s. At 64 leaves and fewer the whole pass is dominated by fixed costs
and the ratios there carry little.

### Automatic checks and fall-back

- **Unstable node projection.** If $\Lambda$ exceeds 100
  (`_MAX_NODE_LEBESGUE` in {mod}`volumential.fmm.pde_conforming.engine`), the
  engine's set-up stops, `fallback_reason` records why, a `WARNING` is
  logged, and the wrangler evaluates the near field with the plain tables.
  Accuracy is then the plain tables'; only the speed-up is lost. This guards
  against an unstable projection only. No shipped default comes near it (up
  to $q = 16$ the largest $\Lambda$ is 25 for the 3D rule, 57 for the 3D
  fourth-order default and 8 for the 2D defaults), and it does not detect a
  degree too low for the remainder (the earlier $q + 1$ had $\Lambda$ of 5 to
  19 and lost up to a factor of 6,300) nor density content discarded by a
  truncated source space (below). The degree rule is what protects accuracy.
- **Explicit low degree.** A `harm_deg` below the 3D rule is honoured, with a
  `UserWarning` attributed to the caller, saying that the node error can
  exceed the plain tables' by orders of magnitude.
- **Muted stripping.** Degree-priority pivots, an absolute identity check and
  a bound on $\|P_{\text{act}}\|_\infty$ (see
  {ref}`muted stripping <pde-conforming-muted-stripping>`). The split was
  measured well conditioned up to $q = 14$ for Laplace and up to $q = 12$ with
  $|\hat{\sigma}|$ up to 25.
- **Parity of the rank-deficient projection.** At the rule's degrees
  $V_{\mathcal{H}}$ has near-null directions on the grid (smallest kept
  singular value, relative to the largest: $1 \times 10^{-4}$ at $q = 6$,
  $4 \times 10^{-8}$ at $q = 8$, $7 \times 10^{-9}$ at $q = 10$). A single
  truncated SVD mixes the $2^d$ parity sectors through them, so
  $V_{\mathcal{H}} P_{\mathcal{H}}$ broke the reflection symmetry of the grid
  by about machine epsilon over that value, and on multi-level trees the
  local expansion's remainder outside $\mathcal{H}_p$ failed its $2^d$ parity
  fold (Helmholtz and Yukawa at $q = 8$). $P_{\mathcal{H}}$ is therefore built
  per parity sector, with one rank cut, and each row is restricted exactly to
  its sector; the local-to-target map $P_{\mathcal{H}} V_{\text{loc}}$ keeps
  only its same-parity blocks. The fold check keeps its default tolerance.
- **Rounding floor.** $P_{\mathcal{H}}$ is applied in the coefficients of
  $\mathcal{H}_p$, where the near-null directions make its entries large, so
  rounding in those coefficients reaches the nodes at about machine epsilon
  over the smallest kept singular value: about $10^{-12}$ of the data at
  $q = 6$, $4 \times 10^{-9}$ at $q = 8$ and $2 \times 10^{-8}$ at $q = 10$,
  measured on random and smooth nodal data against an orthonormal-basis
  projection (the per-sector construction leaves it unchanged). This is far
  below the plain tables' node error at those orders on the trees above.
- **Parameterised PDEs.** The guard $|\sigma| b_{\max}^2 \le 25$ is unchanged.

(pde-conforming-whole-density)=
### Particular solution of the whole density

Difference from the plain tables, 3D Laplace potential at the default degree,
with the particular solution of the active part alone ("before") and of the
whole density ("after"). It is the maximum over the nodes of the leaves that do
not touch the root box's boundary, relative to the potential's maximum, for the
List 1 part. "Wave" is $\cos(16\, d \cdot x + 0.3)$ with $d$ along
$(0.48, 0.6, 0.64)$. "Polynomial" is one random polynomial of degree $q - 1$ in each
variable on the root box.

| $q$ | tree (leaves) | wave | $e^{-30 \lvert\rho\rvert^2}$ | polynomial |
| --- | --- | --- | --- | --- |
| 6 | uniform, 64 | 1.8e-6 → 4.3e-9 | 9.4e-8 → 6.4e-10 | 3.0e-8 → 2.9e-10 |
| 6 | adaptive, 92 | 1.4e-6 → 4.9e-8 | 9.5e-8 → 1.1e-8 | 3.2e-8 → 4.5e-9 |
| 8 | uniform, 64 | 4.7e-8 → 5.5e-10 | 2.4e-9 → 1.5e-10 | 1.6e-8 → 1.5e-10 |
| 8 | adaptive, 92 | 3.6e-8 → 5.0e-10 | 2.5e-9 → 1.1e-10 | 1.5e-8 → 6.7e-11 |
| 10 | uniform, 64 | 5.5e-9 → 3.5e-9 | 1.5e-9 → 1.5e-9 | 1.8e-8 → 2.0e-9 |
| 10 | adaptive, 92 | 4.1e-9 → 8.3e-12 | 3.3e-10 → 1.7e-12 | 1.8e-8 → 1.6e-12 |
| 12 | uniform, 64 | 2.0e-7 → 2.5e-8 | 2.2e-8 → 1.6e-8 | 1.2e-6 → 1.4e-8 |
| 12 | adaptive, 92 | 1.5e-7 → 3.1e-12 | 5.5e-9 → 6.9e-13 | 1.3e-6 → 9.2e-13 |

From $q = 10$ on the uniform tree stops at the rounding floor of
$P_{\mathcal{H}}$ described above. The adaptive tree uses orbit-resident tables,
whose target basis is orthonormal, and does not. With
`orbit_resident_tables=True` the three densities agree with the plain tables to
2e-13 at $q = 8$ and to 3e-14 at $q = 10$ and 12 on the uniform tree as well.
`strip_muted=False` gives the "after" values to rounding. The response to nodal noise is unchanged within 2
percent. Helmholtz and Yukawa on uniform trees gain as Laplace does. On adaptive
trees they do not strip and do not change. In 2D the second-order kernels were
already near rounding. The 2D biharmonic and Stokeslet gain from $q = 9$ on, for
densities with high-degree content.

The price is paid by a density made only of muted bubbles. With random
coefficients in every box its error is now 1e-4 to 1e-3 of its own potential for
$q = 5$ to 11, and 8e-2 at $q = 12$, where the default degree is capped. Measured
against the potential of a random full-degree density of the same size (random
coefficients in every box) that is 5e-5 to 4e-4 and 2e-2, at least 100 times
below the error that such a density already had (3e-2 to 8e-2, and 4 to 6 at
$q = 12$). It is not small against the error on a density that is smooth across
the boxes, which is what the table above shows and what the change improves.

### The other knobs at the new degree

On 64 uniform leaves (Laplace, five densities, node error over the plain
tables'):

| setting | $q = 6$ | $q = 8$ |
| --- | --- | --- |
| default | 0.97 to 1.05 | 0.99 to 1.05 |
| `strip_muted=False` | 0.97 to 1.05 | 1.00 to 1.05 |
| `truncate_l2p=True` | 0.97 to 1.05 | 0.99 to 1.05 |
| `source_truncation="euclidean"` | 1.3 to 9.2 | 0.88 to 16 |
| `source_truncation="total"` | 1.2 to 20 | 1.1 to 89 |

Muted stripping is neutral, and so is `truncate_l2p` whenever the FMM order is
at most $p$, as it is here. The truncated source spaces discard density
content that the tables then never see, which no target degree recovers; they
stay opt-in.

### Scope

Measured end to end: 3D Laplace for $q = 3$ to 10, Helmholtz at $q = 6$, 7,
8 and 10 and Yukawa at $q = 6$, 8 and 9 ($k$ and $\lambda$ from 5 to 15),
uniform trees of 8 to 4,096 leaves and adaptive trees. Not measured end to end: $q \ge 11$, where
the rounding floor keeps growing with $q$ and no computed check sees it, and
the 3D fourth-order kernels, whose default degree is unchanged and which are
probably affected by the same mechanism.

One measured limit: Helmholtz at $q = 10$ on 8 leaves with $k = 10$, where
$|\hat{\sigma}| = k^2 b^2 = 25$ sits at the guard, left the node error 3.8
times the plain tables' on the compactly supported density of the tests
($2.0 \times 10^{-5}$ against $7.5 \times 10^{-5}$; 1.03 on the Gaussian),
with or without muted stripping and before the per-parity projector as well;
$p = 27$ is refused there by the projector's range check. At
$|\hat{\sigma}| = 6.25$ ($k = 5$ on 8 leaves, or $k = 10$ on 64 leaves) the
same case gives 1.00 to 1.22, and Helmholtz at $q = 8$ with
$|\hat{\sigma}| = 25$ gives 1.00. Parameterised PDEs near the guard at the
highest orders may need a tighter guard; that is not changed here.

### Provenance

The tables above were measured with the code of commit `5979b9f`, which
introduces the rule, with the repository's locked environment
(`uv sync --frozen --extra test`, Python 3.12, `pyfmmlib` at the `fmmlib`
extra's pinned commit), on the PoCL 7.0 CPU device (LLVM 19.1.7; device type `CPU`) of an AMD
EPYC Zen 5 server CPU with hardware FMA, `POCL_MAX_PTHREAD_COUNT=4` and
`OMP_NUM_THREADS=4`, on a shared host. `pyvkfft` was not installed, so sumpy
used its loopy FFT. Tables: default `DuffyBuildConfig` (tanh-sinh-fast,
regular order 20, radial order 61), root box $[-1/2, 1/2]^3$, built once per
kernel and order and loaded warm. FMM order $\min(16, \max(10, 2q + 4))$.
Uniform trees from `VolumePotentialSource.from_box` with `nlevels` 2 to 5; the
adaptive tree starts at 64 leaves and refines the quarter of leaves closest to
the density centre twice. Densities, with $\rho = x - x_0$,
$x_0 = (0.03, -0.02, 0.01)$ and $f = (-\Delta + \sigma) u$ from the exact $u$:
$u = e^{-150 |\rho|^2}$, $u = e^{-600 |\rho|^2}$,
$u = e^{-150 |\rho|^2} \cos(k \cdot \rho + 0.3)$ with $k = (30, -20, 12)$,
$u = (1 - |\rho|^2 / 0.35^2)_+^3$, and $u = e^{-\rho^T A \rho}$ with $A$ a
rotation of $\operatorname{diag}(300, 100, 40)$; for Helmholtz and Yukawa the
fourth is $(1 - |\rho|^2 / 0.45^2)_+^8$ instead of the second. Error: maximum
over all nodes of $|u_h - u|$ over $\max |u|$. Times: median of five warm
passes after a first pass that generated the code, stage times summed over
`form_multipoles`, `eval_direct` and `eval_locals` for the near field, and
`drive_volume_fmm` for the whole pass; plain and default timed one after the
other in one process. The "before" column is the same measurement on `main`
at 82b7c3f, from an earlier session on the same host class. The $q = 3$ figures,
and the odd orders and extra kernels listed under the scope, were measured the
same way with the same code on further densities: at $q = 3$, FMM order 10, on
uniform trees of 64, 512 and 4,096 leaves and an adaptive tree refined twice
towards $(-0.2, 0.15, 0.1)$ (fraction 0.3), with $u$ equal to
$e^{-200 |x - (0.125, 0.0625, -0.125)|^2}$ (centred on leaf edges),
$e^{-150 |x - a|^2} - 0.7\, e^{-350 |x - b|^2}$ with
$a = (-0.06, 0.05, 0.02)$ and $b = (0.09, -0.04, -0.07)$,
$(25 \rho_1^2 - 40 \rho_2 \rho_3 + 0.1)\, e^{-120 |\rho|^2}$ with
$\rho = x - (-0.04, 0.06, 0.03)$,
$e^{-130 |x - c|^2} \sin(25 (x_1 - 0.02) - 10 (x_2 - 0.03) + 15 (x_3 + 0.05) + 0.4)$
with $c = (0.02, 0.03, -0.05)$, and
$(1 - |x - (-0.1, 0.07, 0.05)|^2 / 0.4^2)_+^5$. The per-parity projector
and the absolute stripping checks came after (commit `6d93294`); they change
node values only at the rounding level, which was re-checked against the plain
tables on 8 leaves with the two densities of
`test/test_pde_conforming_3d_accuracy.py` (Laplace at $q = 6$, 8 and 10 and
Helmholtz with $k = 10$ at $q = 8$: 0.95 to 1.21; Helmholtz with $k = 10$ at
$q = 10$: see the scope) and by the `full_accuracy` tests. The rank,
Lebesgue-constant, singular-value, rounding-floor and pivot figures are
computed by the functions named above and reproduce without tables. `test/test_pde_conforming_3d_accuracy.py`
checks the same claims at smaller sizes (default suite) and at $q = 8$ and 10
(`full_accuracy`).

## Executable Loopty kernels

All leaf-stage kernels live in {mod}`volumential.fmm.pde_conforming.kernels`
and discharge cleanly on both Native-C (`StageBundle`) and CPU/GPU OpenCL
schedules. Four core kernels carry the bulk of the work:

### Parity-blocked CSR matvec (`pde_parity_matvec`)

Applies a $2^d$-way parity-blocked operator ($P_{\text{act}}$, P2M,
$S_{\text{up}}$, $V_{\mathcal{H}}$, or an L2P tail) across indexed boxes using
count-free `Ragged["nnz"]` CSR rows and `Distinct[Fin[n_out_boxes]]` race-free
writes (variants `pde_parity_matvec_box_scale` and `pde_parity_matvec_out_scale`
fuse per-box or per-output-row scaling):

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels/_ops.py
:language: python
:pyobject: pde_parity_matvec
:caption: volumential/fmm/pde_conforming/kernels/_ops.py — pde_parity_matvec
```

### Positive-octant butterfly scatter (`pde_octant_butterfly_scatter`)

Reconstructs every Gauss–Legendre node $t \in \{0, \dots, q^d-1\}$ from its
mirrored positive-octant index `node_oct_idx[t]` and parity sign table
`node_par_signs[t, p]`, scattering directly into tree-order `pot` without
atomics:

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels/_ops.py
:language: python
:pyobject: pde_octant_butterfly_scatter
:caption: volumential/fmm/pde_conforming/kernels/_ops.py — pde_octant_butterfly_scatter
```

### Compressed List 1 CSR and fused L2P (`pde_compressed_list1_csr`, `pde_direct_add_l2p`)

`pde_compressed_list1_csr` accumulates every compressed List 1 source pair
directly into the conforming modal accumulator `u_H` (with
`pde_box_disp_mass` + `pde_compressed_list1_add_disp` adding the rank-1
2D Laplace $\ln(h)$ displacement into the constant mode `u_H[:, 0]` when
present):

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels/_ops.py
:language: python
:pyobject: pde_compressed_list1_csr
:caption: volumential/fmm/pde_conforming/kernels/_ops.py — pde_compressed_list1_csr
```

For undifferentiated Sumpy targets, the far-field local expansion shares the
same `LinearPDEConformingVolumeTaylor` basis as $\mathcal{H}_p$. Instead of
running a separate L2P evaluation at all $q^d$ nodes, `pde_direct_add_l2p`
adds the `rscale`-scaled prefix of `local_exps` straight into `u_H` using
zero-copy strided views, so a single octant-folded decode + butterfly scatter
evaluates both List 1 and L2P together:

```{literalinclude} ../../../volumential/fmm/pde_conforming/kernels/_ops.py
:language: python
:pyobject: pde_direct_add_l2p
:caption: volumential/fmm/pde_conforming/kernels/_ops.py — pde_direct_add_l2p
```

When `truncate_l2p=False` (the default) and the FMM expansion order exceeds
`harm_deg`, `pde_gather_scale_slice` gathers the remaining local-expansion
coefficients and accumulates them into the same positive-octant buffer via
`pde_parity_matvec(..., accumulate=True)` before the butterfly scatter,
preserving machine-exact L2P parity.

## Configuration and opt-in knobs

Both {class}`~volumential.source.VolumePotentialSource` (whose default
`pde_conforming=None` resolves to `"auto"`) and the low-level wranglers
({class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`,
{class}`~volumential.fmm.fmmlib.FPNDFMMLibExpansionWrangler`) accept
`pde_conforming="auto" | True | False | PDEConformingConfig | dict`.
`"auto"` enables the default configuration when `list1_backend` is `"auto"`
and `quad_order >= 3` in 2D or `quad_order >= 4` in 3D, and runs the plain
tables otherwise; `True`, a config or a dict request it at any order, subject
to the fall-backs listed below.

| {class}`~volumential.fmm.pde_conforming.config.PDEConformingConfig` field | Default | Effect |
| --- | --- | --- |
| `enabled` | `True` | Master toggle when constructing a config object. |
| `source_truncation` | `"max"` | Chebyshev source modal set inside $q^d$: `"max"` (full tensor product, source-exact), `"euclidean"` ($\ell_2$-ball, opt-in for extra List 1 speedup and smaller tables on smooth isotropic fields), or `"total"`. |
| `strip_muted` | `True` | Eliminate interior double-vanishing (2nd-order) or quadruple-vanishing (4th-order) muted bubbles via parity-preserving oblique pivots. |
| `harm_deg` | `None` | Degree $p$ of $\mathcal{H}_p$. For 2nd-order PDEs the default is `3*q - 5` (`q >= 3`) in 3D (see {ref}`pde-conforming-accuracy`; a smaller explicit value is honoured with a `UserWarning`; at `q = 3` it applies only to an explicit request, since `"auto"` runs the plain tables there), and `2*q - 1` (`q >= 6`), `2*q - 3` (`q in (4, 5)`) or `3` (`q == 3`) in 2D; `1` for `q == 2`. For 4th-order PDEs: `2*q - 5` in 2D and `min(2*q - 5, q + 2)` in 3D for `q >= 5`, `max(q - 1, 1)` otherwise. |
| `truncate_l2p` | `False` | `False` evaluates local-expansion modes above $\mathcal{H}_p$ via octant-folded parity matvec for machine-exact L2P; `True` fuses only the $\mathcal{H}_p$ prefix. |
| `reuse_encoded_src` | `True` | Reuses Chebyshev modes computed during `form_multipoles` in `eval_direct` within a single FMM pass. |
| `backend` | `"opencl"` | `"loopty-c"` runs the kernels as compiled C on the CPU ({doc}`/getting-started/device-selection`). |
| `list1_fold` | `"auto"` | Let mirrored neighbours share one matrix product in List 1: `"auto"` (3D with `backend="loopty-c"`), `True` (either backend) or `False` ({ref}`pde-conforming-list1-fold`). |
| `allow_fallback` | `True` | Use the plain tables where the compressed near field does not support the problem. `False` raises an error instead ({doc}`/user-guide/near-field-selection`). `list1_fold=True` raises with either value. |
| `transform` | `"auto"` | Loopty OpenCL schedule target: `"auto"`, `"cpu"`, or `"gpu"`. |

```python
import volumential
from volumential.fmm.pde_conforming.config import PDEConformingConfig

# Default ("auto"): enabled automatically on supported PDEs for quad_order >= 3
# in 2D and quad_order >= 4 in 3D (plain tables at quad_order 3 in 3D)
vol_src = volumential.VolumePotentialSource.from_box(
    actx, q_order=6, nlevels=4, bbox=((-0.5, 0.5), (-0.5, 0.5))
)

# Opt-in l2-ball modal truncation on smooth isotropic densities
vol_src_l2 = vol_src.copy(
    pde_conforming=PDEConformingConfig(
        source_truncation="euclidean",
        strip_muted=True,
        truncate_l2p=False,
    )
)

# Disable PDE-conforming acceleration explicitly
vol_src_plain = vol_src.copy(pde_conforming=False)
```

The compressed near field does not take some kernels (such as
`DirectionalSourceDerivative` or non-PDE kernels),
partially populated boxes, coarse high-frequency boxes exceeding
$|\sigma| b_{\max}^2 > 25$, or a nodal projection onto $\mathcal{H}_p$
whose Lebesgue constant exceeds 100 ({ref}`pde-conforming-accuracy`).
By default the near field then falls back to the plain List 1
tables ({doc}`orbit-canonicalization`). With `allow_fallback=False` or
`list1_fold=True` it raises an error instead.
