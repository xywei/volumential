# The volume-FMM workflow

A volume potential

$$
u(\boldsymbol{x}) = \int_{\Omega} G(\boldsymbol{x}, \boldsymbol{y})\,
f(\boldsymbol{y})\,\mathrm{d}\boldsymbol{y}
$$

is not a particle sum. Where the target lies **inside** the source box the
integrand is genuinely singular and the tensor-product point quadrature used
for the far field does not resolve it; in the **neighbouring** boxes it is
finite but near-singular, and that quadrature converges too slowly to be useful
at the orders the method runs at.
Volumential's answer to both is the same: split the domain by *distance in the
tree* rather than by quadrature rule.

- **Far field** — boxes well separated from the target — is an ordinary
  particle FMM over the volume quadrature nodes, weighted by the quadrature
  weights. Nothing about it is volume-specific.
- **Near field** — the target's own box and its List 1 neighbours — is read
  from a table of precomputed integrals, one entry per (source mode, target
  node, interaction case): singular ones for the self box, near-singular ones
  for the neighbours, all built once by desingularizing quadrature.

The code calls this `fpnd`: **f**ar field by **p**article approximation,
**n**ear field **d**irect. Every wrangler in
{mod}`volumential.wranglers` implements it; the two backends differ only in who
produces the far field.

```{figure} ../gallery/volume-fmm-workflow.svg
:alt: Schematic flow chart. The source density at the box quadrature nodes goes into a tree with its traversal, then splits into a near-field path, a precomputed table lookup, and a far-field path, ordinary FMM expansions; the two paths add up to the potential.
:width: 100%

Schematic, not computed output: the whole computation in one picture. The
stages below name the objects and modules behind each box.
```

## Stages

### 1. A box mesh and its quadrature nodes

{mod}`volumential.meshgen` builds a box-shaped mesh over a cube and places
tensor-product Gauss-Legendre nodes of order `q_order` in each leaf.
`MeshGen1D/2D/3D` expose the nodes (`get_q_points`, shape `(nnodes, dim)`) and
weights (`get_q_weights`) on host or device.

Adaptive refinement and coarsening of the underlying tree of boxes, including
the 2:1 level restriction that keeps List 1 bounded, live in
{mod}`volumential.tree_interactive_build`. What that restriction allows in
List 4, and how the far field integrates those sources, is in
{ref}`graded-tree-list4`.
Refinement is driven by a
user-supplied per-leaf criterion, so a source that is tight in one corner of
the domain does not force a uniform tree everywhere.
`examples/laplace2d_adaptive.py` refines by a resolution criterion on the
source and compares the result with a uniform tree with at least as many
leaves ({ref}`laplace2d-adaptive-example`).

{mod}`volumential.geometry` assembles the objects the wranglers actually
consume: `BoundingBoxFactory` for the root box,
`BoxFMMGeometryFactory` for the repeated build, and the resulting
`BoxFMMGeometryData` (nodes, weights, tree, traversal).

### 2. A tree and a traversal

The nodes are handed to `boxtree`'s `TreeBuilder`, normally with
`kind="adaptive-level-restricted"` and `max_particles_in_box` set from
`q_order**dim`, so that one leaf holds one element's worth of nodes.
`FMMTraversalBuilder` then produces the interaction lists.

Two details bite:

- Pass `targets=None` when the targets *are* the source nodes. Building a
  traversal from separate-but-identical arrays gives a different, subtly wrong
  self-interaction structure; `VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE=1` turns
  that into an immediate failure (see {doc}`../getting-started/device-selection`).
- The `boxtree` version matters. A stale
  `refine_and_coarsen_tree_of_boxes` corrupts List 1 on reordered adaptive
  trees without any error; the check in
  {doc}`../getting-started/installation` is what catches it.

### 3. A near-field interaction table

{class}`volumential.table_manager.NearFieldInteractionTableManager` is the
entry point. `get_table(dim, kernel_type, q_order, ...)` returns a table,
building it on a cache miss and loading it from SQLite otherwise.

The table holds, for each List 1 *interaction case* (the relative position of
the source box to the target box, as a case vector) and each pair of source
mode and target node, the integral of the kernel against that source basis
function. Those integrals are singular on the self box and near-singular on
the neighbours, and
{mod}`volumential.nearfield_potential_table` evaluates them with Duffy-type
radial desingularization quadrature in 2D and 3D;
{mod}`volumential.singular_integral_2d` carries an older 2D-only Duffy
implementation specialized to `1/r`-type kernels.

A table is keyed by the kernel, the dimension, `q_order` and the
`source_box_level` — that is what `TableRequest` carries — plus the build
configuration, which the cache fingerprint hashes. It does not depend on the
source density, on the tree's topology, or on the target points.

The `root_extent` is *not* part of that key. It is a property of the cache file
as a whole: the manager stores it in the database on first write and raises if
a later manager opens the same file with a different value. That is the right
behaviour, because the integral values — and the Helmholtz/Yukawa parameter
scaling on top of them — are tied to the box extent. The practical consequence
is that a second root extent needs a **separate cache file**, not a second key
in the same one.

Building the table is by far the largest one-time cost, which is why the cache
file is worth keeping. How a build is routed, and how to tell after
the fact which path produced a cached table, is
{doc}`table-build-routing`.

The table is stored symmetry-reduced. {mod}`volumential.list1_symmetry`
discovers the symmetry operations the kernel and dimension admit,
{mod}`volumential.orbit_arithmetic` canonicalizes entries under them, and only
canonical entries are stored;
{mod}`volumential.list1_gallery` enumerates the cases. See
{doc}`nearfield_symmetry` for the storage format and the runtime
reconstruction, and {doc}`../design-notes/orbit-canonicalization` for why the
arithmetic variant exists.

Fixed-parameter Helmholtz and Yukawa tables can also be *assembled* from a
parameter-independent channel family instead of being built by quadrature per
parameter; that is {mod}`volumential.rke_table_assembly` and
{doc}`../design-notes/windowed-channels`.

### 4. A wrangler

{mod}`volumential.expansion_wrangler_interface` states the interface the driver
calls. {mod}`volumential.wranglers` implements it twice:

- `FPNDExpansionWrangler` / `FPNDSumpyExpansionWrangler` — expansions
  generated by {mod}`sumpy`. Works for every kernel sumpy can differentiate,
  and carries the near-field Helmholtz split.
- `FPNDFMMLibExpansionWrangler` — expansions from {mod}`pyfmmlib` through
  `boxtree.pyfmmlib_integration`. Restricted to 2D/3D Laplace and Helmholtz,
  to a tree whose sources and targets coincide, and considerably faster given
  the environment of {doc}`../getting-started/installation`. Two *separate*
  properties of that build matter, and confusing them misdiagnoses a slow
  run: without OpenMP the rotation M2L runs on one thread, and — for **charge
  sources** — without the batched `{l,h}{2,3}dformmp_imany` wrappers
  `form_multipoles` silently drops to a serial per-box P2M. (A
  `DirectionalSourceDerivative` configuration sets `use_dipoles`, which
  bypasses that lookup entirely and takes boxtree's inherited dipole path, so
  those four symbols say nothing about it.) Neither announces itself.

Which one to prefer is not obvious and depends on the device as much as on the
kernel — on a CPU OpenCL device a 3D Helmholtz solve at high order is 99 %
sumpy's FFT-based M2L, and FMMLib with an OpenMP `pyfmmlib` is about 9x faster
on the same hardware, while a current GPU runs the sumpy path in seconds.
{doc}`choosing-a-wrangler` has the measurements and the caveats.

Both share the near-field machinery: table marshalling
(`volumential.wranglers.table_data`), orbit reconstruction
(`volumential.wranglers.arithmetic_orbits`,
`volumential.wranglers.orbit_generated`), one List 1 dispatch
(`volumential.wranglers.list1_dispatch`), and the on-device List 1 evaluators
in {mod}`volumential.list1` (`NearFieldFromCSR` reads table data through the
CSR interaction lists the traversal produced).

`volumential.expansion_wrangler_fpnd` is a compatibility shim: every name that
*was* importable from it before the split is re-exported and refers to the same
object, so the historical import path keeps working. It is not a mirror of the
current package — names added since, the mixins
`FMMLibBatchedStagesMixin`, `HelmholtzSplitCorrectionMixin` and
`NearFieldPayloadCacheMixin` among them, exist only in
{mod}`volumential.wranglers`. New code should import from there.

### 5. Drive it

{func}`volumential.volume_fmm.drive_volume_fmm` runs the two FMM passes and
adds the near-field stage:

```python
(pot,) = drive_volume_fmm(trav, wrangler, src_weights, src_func)
```

`src_weights` is the source density *times* the quadrature weights (what the
far field integrates); `src_func` is the bare density (what the near-field
table contracts against). Passing the same array for both is a common and
quiet error.

`direct_evaluation=True` replaces the whole evaluation with a global
point-to-point sum over the quadrature nodes (`sumpy`'s `P2P`), and returns
before the List 1 stage runs — it does **not** use the near-field tables. Use the Sumpy backend for this reference. On a shared source/target
tree, `exclude_self=True` omits the particle itself. Separately supplied
target populations include every source unless `self_extra_kwargs` supplies
`target_to_source`. Each entry identifies the source excluded for that
target, with `-1` retaining every source. Pass a NumPy integer vector in
user order, or a device integer vector in tree order. This also supports
permuted and partially overlapping populations with different counts.
The direct sum uses the supplied target positions without interpolation.
On a graded tree in 2-D the far field forms the
List 4 locals from upsampled sources by default
({ref}`graded-tree-list4`), so there it matches this point sum to the FMM's
accuracy only with `list4_upsampling=1` on the wrangler. It is
a diagnostic for the far-field path, not an accuracy oracle for the near field:
point quadrature does not resolve the singular near-field integrand, so a
disagreement with it says nothing on its own. The reference the near-field
accuracy checks actually use is a *table* comparison — direct per-level tables
against a rescaled canonical level-0 table, and both against a manufactured
solution.

`timing_data={}` collects the per-stage times `drive_volume_fmm` records
through its `TimingRecorder`, including when `list1_only=True`. With the Sumpy
wrangler, build it on an OpenCL command queue with
`cl.command_queue_properties.PROFILING_ENABLE` to get the times in seconds.
The table-based List 1 stage (`eval_direct`) reports the sum of its device
kernel durations; concurrent commands contribute their individual durations.
Each far-field stage (`form_multipoles`, `coarsen_multipoles`,
`multipole_to_local`, `eval_multipoles`, `form_locals`, `refine_locals`,
`eval_locals`, and the `close_p2p_*` stages of an extent-aware traversal)
reports the span between two OpenCL markers that the wrangler enqueues on its
queue before and after the stage. That span also holds the time the device
waits on the host inside the stage, such as code generation on the first call
in a process, so a stage's time from a cold process is not its kernel time.
A floating-point NaN marks unavailable timing: a queue with profiling
disabled, or a stage that records neither events nor markers. The FMMLib
wrangler records no far-field stage times. The per-phase *shares* are a
separate API: build a
{class}`volumential.phase_profile.PhaseProfile`, activate it around the solve
with {func}`volumential.phase_profile.profiling`, and call its `shares()`
method. That path synchronizes the OpenCL queue at phase boundaries, so its
numbers have different semantics from the `timing_data` stage times and the two
are not interchangeable.

### 6. Get the values where you want them

What `drive_volume_fmm` returns depends on the tree it was given. With a
coincident source/target tree — the usual case, and the one the example builds
with `targets=None` — it returns the potential at the box-mesh nodes. When the traversal carries distinct target arrays **and the wrangler is a
sumpy one**, the default `auto_interpolate_targets=True` does the second step
for you: it solves on the source modes, interpolates to `tree.targets`, and
returns values in the requested target layout. Interpolating that result again
is a shape error waiting to happen. The branch is guarded by
`isinstance(expansion_wrangler, FPNDSumpyExpansionWrangler)`, so an FMMLib
wrangler does not take it — and does not reach an output layout either: it
continues through the traversal as given and `_compute_box_local_ids` raises
`ValueError` in the List 1 stage, because table-based near-field evaluation
requires `tree.sources_are_targets`. The *automatic* path is therefore
sumpy-only; FMMLib reaches distinct targets only through the manual route of
{doc}`choosing-a-wrangler` — a source-only coincident solve followed by
{func}`volumential.volume_fmm.interpolate_volume_potential`.

- {func}`volumential.volume_fmm.interpolate_volume_potential` evaluates a
  box-mesh potential at an arbitrary set of target points — the explicit form
  of what the automatic path does.
- {mod}`volumential.interpolation` transfers between the box mesh and a
  {mod}`meshmode` discretization in both directions, which is how Volumential
  couples to a `pytential` boundary-integral solve (see
  `examples/poisson3d.py`).

The interpolation is $O(N \log N)$, but in practice indistinguishable from
$O(N)$: the geometry lookup is a very small fraction of the runtime.

## Sources

The density does not have to arrive as an array.

- {mod}`volumential.symbolic` and
  `volumential.tools.ScalarFieldExpressionEvaluation` evaluate a
  {mod}`pymbolic` expression at the quadrature nodes on device. This is what
  the examples use.
- {mod}`volumential.gaussian` supplies Gaussian fixtures with closed-form
  potentials, which is what most accuracy checks measure against.
- {mod}`volumential.function_extension` continues a density given on a *curved*
  domain to the surrounding box using layer potentials, so that the extended
  values can be evaluated directly at volume quadrature targets. That is the
  route from a Poisson problem on a non-box domain to a volume potential on a
  box.

## Kernels

Laplace, Helmholtz and Yukawa are supported in 2D and 3D for potential and
target gradient; see {doc}`m1_kernels` for the matrix and
{doc}`derivative_support` for the derivative wrappers and their sign
bookkeeping.

Helmholtz and Yukawa additionally support the *near-field split*, which
subtracts the smooth part of the kernel so that one Laplace-like table family
serves a whole range of parameters instead of one table per wave number. That
is {doc}`helmholtz_split`.

## Where the time goes

Roughly, in a first run: table build, then sumpy code generation for the first
solve, then the FMM itself. In a warm run the table is a millisecond-scale load
and the code-generation cache is hit, so the FMM dominates. Any timing claim
therefore has to separate first-call from warm seconds and say which device
class it ran on — {doc}`../benchmarks/index` is the rest of what it has to
record.

For repeated solves, keep the wrangler. It holds its List 1 evaluators, and
with them the generated kernel and the compiled program, so a second
`drive_volume_fmm` call on the same wrangler generates and compiles nothing for
List 1; a new wrangler starts over. The box-to-point interpolation kernel of
`interpolate_volume_potential` is shared by every call in the process, and a
table build compiles its Duffy program once per node count, whatever the
number of entries it evaluates.

### Extent-aware close interactions

With a boxtree traversal built using finite target radii,
pass `extent_aware=True` to `drive_volume_fmm` to evaluate separated close
interactions in lists 3 and 4 using direct, quadrature-weighted particle sums.
Choose radii when constructing the tree, in the same units as the coordinates.
Increasing the radius can move interactions from expansions to direct summation,
increasing direct work. Compare against an independent reference as the mesh,
expansion order and radius vary.

The target boxes still need a table-compatible layout for list 1. On a split
Sumpy tree, source-only rebuilding discards the supplied extents, so explicitly
set `auto_interpolate_targets=False` when using its close lists.
Singular self and adjacent-box regularization belong to the list 1 table.

For a Volumential box mesh, set `target_extent_factor` when calling
`meshgen.build_geometry_info`. Each quadrature target receives a radius equal
to the factor times its own leaf width. The tree retains its source/target
ordering and the builder combines the true target bounds bottom-up. Pass
the returned traversal to `drive_volume_fmm(..., extent_aware=True)`.
The default factor is zero.

### Fractional Laplacian with one cell-center value per leaf

`volumential.fractional.fractional_cell_constant_table(dim, s, width)`
constructs the complete piecewise-constant table for the integral fractional
Laplacian with zero exterior data, for 0 < s < 1. At a leaf center, the
difference in density vanishes throughout its own cell. For every other
source cell the table integrates the negative kernel by tensor Gauss
quadrature. The positive diagonal coefficient is the integral of the
normalized kernel outside the *target leaf*. This gives a finite collocation
rule even at a discontinuity between neighboring constant cells.

Supply one table per active level, `quad_order=1`, `potential_kind=2`,
and uncompressed Sumpy volume-Taylor expansions for the table's
`integral_knl`. The working example in
`scripts/fractional_extent_refinement.py` builds the graded mesh, sets the
target radius, and evaluates the same density with and without close-list
corrections. It reports two errors across all leaf centers, including targets with nonzero
density. Both references include the analytic positive diagonal. Summing
point strengths outside List 1 and integrating neighbor squares exactly
isolates the FMM expansion error. Integrating every source square by an
independent face formula measures the total error against the exact
cell-constant operator. A smaller expansion error
can leave midpoint quadrature as the dominant error.

An initial separated-probe comparison held the density to zero near every
selected target. At the sole qualifying probe on the 16-cell mesh, the
relative point-sum error changed from 8.50e-4 to 1.97e-16. At the three
qualifying probes on the 49-cell mesh, both traversals gave 5.58e-3.
The exact cell-reference errors were 1.87e-2 and 1.79e-2 on the coarse mesh
and 3.54e-3 for both traversals on the finer mesh. Close lists can be
nonempty while making no numerical difference at a particular probe.

#### Varying the fractional close-cell quadrature

The same script accepts `--close-orders 1 2 4 8`. For each graded mesh, it
performs one FMM solve at radius 0.6 leaf widths and expansion order 2.
It replaces only the contributions of the actual close List 3/4 pairs by
tensor Gauss integration of their constant source density. This experiment
holds the multipoles, traversal, density and target points fixed. The
direct reference uses the same close-cell rule; the physical reference
integrates every square analytically. Errors below cover all target nodes.

| Cells | Radius | Close order per axis | Relative L2 against matching direct rule | Relative L2 against exact cells |
|---:|---:|---:|---:|---:|
| 16 | 0 | 1 | 0.001036 | 0.003507 |
| 16 | 0.6 | 1 | 0.00001774 | 0.004114 |
| 16 | 0.6 | 2 | 0.00001775 | 0.003352 |
| 16 | 0.6 | 4 | 0.00001775 | 0.00327402 |
| 16 | 0.6 | 8 | 0.00001775 | 0.00327384 |
| 49 | 0 | 1 | 0.005245 | 0.017378 |
| 49 | 0.6 | 1 | 0.0004945 | 0.020155 |
| 49 | 0.6 | 2 | 0.0004955 | 0.017278 |
| 49 | 0.6 | 4 | 0.0004956 | 0.0170342 |
| 49 | 0.6 | 8 | 0.0004956 | 0.0170334 |
| 181 | 0 | 1 | 0.011029 | 0.049555 |
| 181 | 0.6 | 1 | 0.003005 | 0.055427 |
| 181 | 0.6 | 2 | 0.003016 | 0.049430 |
| 181 | 0.6 | 4 | 0.003017 | 0.0490255 |
| 181 | 0.6 | 8 | 0.003017 | 0.0490244 |

The three meshes have respectively 21/28, 50/60 and 114/114 close entries in
Lists 3/4 with extents enabled. Refining only the close rule gives a small
physical improvement over the radius-zero baseline on every mesh. The total
error still grows across this refinement series. The report separately records
the norms of the FMM expansion error, the close-cell quadrature error, and
the remaining far-cell midpoint error, all normalized by the same exact-cell
field norm. These are norms of signed vector contributions and need not add.
