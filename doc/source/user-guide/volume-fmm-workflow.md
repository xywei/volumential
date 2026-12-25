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
{mod}`volumential.fmm` implements it; the two backends differ only in who
produces the far field.

```{figure} ../gallery/volume-fmm-workflow.svg
:alt: Schematic flow chart. The source density at the box quadrature nodes goes into a tree with its traversal, then splits into a near-field path, a precomputed table lookup, and a far-field path, ordinary FMM expansions; the two paths add up to the potential.
:width: 100%

Schematic, not computed output: the whole computation in one picture. The
stages below name the objects and modules behind each box.
```

## Stages

### 1. A box mesh and its quadrature nodes

{mod}`volumential.mesh.meshgen` builds a box-shaped mesh over a cube and places
tensor-product Gauss-Legendre nodes of order `q_order` in each leaf.
`MeshGen1D/2D/3D` expose the nodes (`get_q_points`, shape `(nnodes, dim)`) and
weights (`get_q_weights`) on host or device.

Adaptive refinement and coarsening of the underlying
{class}`~volumential.mesh.tree.BoxTree`, including the 2:1 level restriction that
keeps List 1 bounded, live in {mod}`volumential.mesh.tree`. What that
restriction allows in List 4, and how the far field integrates those sources,
is in {ref}`graded-tree-list4`. Inspect leaf geometry via the public
`BoxTree.leaf_boxes`, `BoxTree.leaf_levels`, `BoxTree.leaf_centers`, and
`BoxTree.leaf_extents` properties, clone a tree with
{meth}`~volumential.mesh.tree.BoxTree.copy`, refine marked leaves via
{meth}`~volumential.mesh.tree.BoxTree.refine_leaves`, or run a multi-pass
adaptive loop directly with {func}`~volumential.mesh.tree.adapt_boxtree`:

```python
from volumential.mesh.tree import adapt_boxtree

adapted_tree, n_passes = adapt_boxtree(
    boxtree, marker_fn, max_leaves=256, max_level=7
)
```

`examples/laplace2d_adaptive.py` refines by a Legendre resolution criterion on
the source using `adapt_boxtree` and compares the result with uniform trees
({ref}`laplace2d-adaptive-example`).

{func}`volumential.mesh.meshgen.build_geometry_info` assembles the objects the
wranglers actually consume from a box mesh: quadrature nodes, quadrature
weights, particle tree, and FMM traversal.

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

{class}`volumential.tables.cache.NearFieldInteractionTableManager` is the
entry point. `get_table(dim, kernel_type, q_order, ...)` returns a table,
building it on a cache miss and loading it from SQLite otherwise.

The table holds, for each List 1 *interaction case* (the relative position of
the source box to the target box, as a case vector) and each pair of source
mode and target node, the integral of the kernel against that source basis
function. Those integrals are singular on the self box and near-singular on
the neighbours, and
{mod}`volumential.tables.table` evaluates them with Duffy-type
radial desingularization quadrature in 2D and 3D;
{mod}`volumential.tables.duffy` carries an older 2D-only Duffy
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

The table is stored symmetry-reduced. {mod}`volumential.tables.orbits`
enumerates the List 1 interaction cases, discovers the symmetry operations the
kernel and dimension admit, and canonicalizes entries under them so that only
canonical representatives are stored. See {doc}`nearfield_symmetry` for the
storage format and runtime reconstruction, and
{doc}`../design-notes/orbit-canonicalization` for why the arithmetic variant
exists.

Helmholtz and Yukawa potential tables are *assembled* from a
parameter-independent channel family instead of being built by quadrature per
parameter, up to order 8 and while the parameter times the box width is at
most 16; that is {mod}`volumential.tables.windowed_rke` and
{doc}`../design-notes/windowed-channels`.

### 4. A wrangler

{mod}`volumential.fmm.driver` states the interface the driver calls and
provides the convenience factory
{func}`~volumential.fmm.driver.make_volume_fmm_wrangler` so low-level callers
do not need to assemble `DefaultExpansionFactory`,
`FPNDTreeIndependentDataForWrangler`, and self-exclusion maps by hand:

```python
from sumpy.kernel import LaplaceKernel
from volumential.fmm.driver import make_volume_fmm_wrangler

wrangler = make_volume_fmm_wrangler(
    queue, trav, LaplaceKernel(2), nftable, quad_order=q_order,
    fmm_order=m_order, backend="sumpy",  # or backend="fmmlib"
)
```

For high-level symbolic workflows,
{class}`~volumential.source.VolumePotentialSource` wraps tree construction,
table management, and wrangler creation automatically
({doc}`pytential-interop`). Under the hood, {mod}`volumential.fmm` implements
the wrangler contract twice:

- `FPNDExpansionWrangler` / `FPNDSumpyExpansionWrangler` — expansions
  generated by {mod}`sumpy`. Works for every kernel sumpy can differentiate
  and supports GPU and CPU execution.
- `FPNDFMMLibExpansionWrangler` — expansions from {mod}`pyfmmlib` through
  `boxtree.pyfmmlib_integration`. Restricted to 2D/3D Laplace and Helmholtz,
  to a tree whose sources and targets coincide, and considerably faster on CPU
  at high 3D Helmholtz orders given an OpenMP `pyfmmlib` build (see
  {doc}`../getting-started/installation` and {doc}`choosing-a-wrangler`).

Which one to prefer is not obvious and depends on the device as much as on the
kernel — on a CPU OpenCL device a 3D Helmholtz solve at high order is 99 %
sumpy's FFT-based M2L, and FMMLib with an OpenMP `pyfmmlib` is about 9x faster
on the same hardware, while a current GPU runs the sumpy path in seconds.
{doc}`choosing-a-wrangler` has the measurements and the caveats.

Both share the near-field machinery: table marshalling
(`volumential.tables.table`), orbit reconstruction
(`volumential.tables.orbits`), the device-resident Loopty 0.8
canonical-orbit List 1 evaluator ({mod}`volumential.tables.list1`), and
default-on PDE-conforming leaf acceleration
({doc}`../design-notes/pde-conforming-fmm`,
{doc}`../design-notes/loopty-kernels`).

### 5. Drive it

{func}`volumential.fmm.driver.drive_volume_fmm` runs the two FMM passes and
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
On a graded tree the far field forms the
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
wrangler records no far-field stage times.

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
{func}`volumential.mesh.interpolation.interpolate_volume_potential`.

- {func}`volumential.mesh.interpolation.interpolate_volume_potential` evaluates a
  box-mesh potential at an arbitrary set of target points — the explicit form
  of what the automatic path does (or use the high-level
  {meth}`~volumential.source.VolumePotentialSource.interpolate` method).
- {mod}`volumential.mesh.interpolation` transfers between the box mesh and a
  {mod}`meshmode` discretization in both directions, which is how Volumential
  couples to a `pytential` boundary-integral solve (see
  {doc}`pytential-interop` and
  `examples/poisson2d_pytential_volumential.ipynb`).

The interpolation is $O(N \log N)$, but in practice indistinguishable from
$O(N)$: the geometry lookup is a very small fraction of the runtime.

## Sources

A source density can be supplied directly as an array evaluated at the
quadrature nodes (transfer host NumPy arrays to the device with
`cl.array.to_device(queue, values)` when using the Sumpy wrangler), or
constructed with the built-in helpers:

- {mod}`volumential.kernels.gaussian` supplies Gaussian fixtures with closed-form
  potentials, which is what most accuracy checks measure against.
- {mod}`volumential.extensions.function_extension` continues a density given on a *curved*
  domain to the surrounding box using layer potentials, so that the extended
  values can be evaluated directly at volume quadrature targets. That is the
  route from a Poisson problem on a non-box domain to a volume potential on a
  box.
- {mod}`volumential.extensions.source_extension_3d` does this in 3D to high order,
  from the values at the box nodes inside the body ({doc}`curved-bodies`).

## Kernels

Laplace, Helmholtz, and Yukawa are supported in 2D and 3D for potential and
target gradient, alongside Stokes, Kelvin, Biharmonic, Biot–Savart, Maxwell,
Cahn–Hilliard, radial basis functions, and the integral fractional Laplacian.
See {doc}`supported-kernels` for the full capability and validation matrix,
{doc}`derivative_support` for derivative wrappers and regularized mixed
derivatives, and {doc}`fractional-laplacian` for the cell-constant fractional
operator.

For parameterized kernels (Helmholtz, Yukawa, and complex damped waves),
get one table per source box level from the table manager
({ref}`requests-auto-builds-by-windowed-rke`). They work identically with
both the `sumpy` and `pyfmmlib` wranglers.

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
The default factor is zero. See {doc}`fractional-laplacian` for an
extent-aware graded-tree workflow with the cell-constant fractional Laplacian.
