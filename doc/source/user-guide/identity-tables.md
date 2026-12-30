# Identity-built near-field tables

{mod}`volumential.tables.identity` builds near-field tables from recurrences
of a dimension-reducing identity, with Gauss quadrature for targets far from
the source box: the 3D Laplace table with its target-gradient tables
`Laplace-Dx`, `Laplace-Dy` and `Laplace-Dz`, the 2D Laplace table with its
target-gradient tables `Laplace-Dx` and `Laplace-Dy`, and the 3D and 2D
biharmonic tables with their target-gradient tables. It fills the same
stored entries as the default Duffy build, to within Duffy's own quadrature
error, without OpenCL. In 3D it is much faster, especially at high order; see
{doc}`../benchmarks/identity-laplace3d`. In 2D it is about as fast as Duffy at
low order, up to about five times faster at order 16, and far more accurate
than Duffy at its default quadrature orders; see
{doc}`../benchmarks/identity-laplace2d`. For the biharmonic see
{doc}`../benchmarks/identity-biharmonic`, and for the 3D gradients
{doc}`../benchmarks/identity-laplace3d-gradient`.
{doc}`../design-notes/identity-tables` explains the method. Laplace and
biharmonic source derivatives and Biot–Savart tables are assembled from these tables
({ref}`requests-auto-builds-by-recipe`).

The table manager's automatic builder (`builder="auto"`, the default of
{meth}`~volumential.tables.cache.NearFieldInteractionTableManager.get_table`)
builds the pairs of
{data}`~volumential.tables.identity.layout.AUTOMATIC_IDENTITY_KERNELS`, all
the tables above, by this module when the request is one it builds:

- an order up to
  {func}`~volumential.tables.identity.layout.max_identity_order`: the
  configuration's `max_q_order` (24 by default), and 14 for the 3D
  Laplace gradients;
- a table dtype of `float64` or `complex128`, or of `float32` or
  `complex64`, whose tables are the double-precision ones rounded;
- no `sumpy_knl` other than the `kernel_type`'s own kernel, no kernel
  arguments, no Duffy configuration (`build_config`), and no other request
  option besides `dtype` and `identity_config`;
- no table option on the manager besides `progress_bar`, `queue`, `cl_ctx`,
  `verbose` and `use_symmetry=True`.

Any other request, an order-25 Laplace table for instance, is built by
Duffy quadrature; {ref}`requests-auto-builds-by-identity` lists the cases.
`builder="identity"` builds the table of the
`kernel_type`'s own kernel, without kernel arguments: it refuses a
`sumpy_knl` that is another kernel, or kernel arguments, with `ValueError`.
Duffy quadrature remains the reference.

## Building a table

```python
from volumential.tables.identity import build_identity_table

table, certificate = build_identity_table(3, "Laplace", 8)
print(certificate.rows_by_route, certificate.seconds["total"])
```

The table is a {class}`~volumential.tables.table.NearFieldInteractionTable`
with `build_method == "ExternalAssembly"`. It stores the same symmetry
representatives a Duffy build stores, so any wrangler that takes a near-field
table takes this one. `source_box_level` and `root_extent` choose the box
width, $b = \text{root\_extent} \cdot 2^{-\text{level}}$, as for the table
manager.

In 2D the same call builds the potential or a gradient table:

```python
table, certificate = build_identity_table(2, "Laplace", 8)
dx_table, _ = build_identity_table(2, "Laplace-Dx", 8)
```

A 2D table carries the mode integrals (`mode_normalizers`) that a Duffy build
computes and that the 2D level scaling uses. The gradient tables are the
derivatives in the target's $x$ and $y$ of $-\tfrac{1}{2\pi} \log r$, with
the displacement taken from source to target, as for the `Laplace-Dx` and
`Laplace-Dy` kernels of the table manager.

In 3D the gradient tables are `"Laplace-Dx"`, `"Laplace-Dy"` and
`"Laplace-Dz"`, the derivatives of $1/(4\pi r)$ in the target's
coordinates, as for the table manager's kernels of those names, up to
order 14:

```python
dz_table, certificate = build_identity_table(3, "Laplace-Dz", 8)
```

Above order 14 the call raises `NotImplementedError` before any work; build
those tables by Duffy quadrature, which is what the table manager's
automatic builder does for them.

Whole gradient tables are built at every accepted order, 1 to 14: their
stored representatives are listed from the symmetry group in closed form,
case by case, so the build holds no array over all $139 q^6$ table
entries. A whole table at order 14 took about a minute and peaked at
1.5 GiB on a Haswell-class host with 4 threads, and at orders 12 to 14 the
whole tables agree with the high-precision references within the
$5\times10^{-12}$ bar of the table scale
({ref}`identity-attained-order-memory`). The table cache stores them at
every accepted order: a payload above 256 MiB is stored in chunks (see
[large payloads](#large-payloads-and-older-caches)), so the 1.05 GB payload
of a whole gradient table at order 14, above SQLite's default limit of
$10^9$ bytes on a value, registers and loads, and List 1 applies from it
within 8 GiB ({ref}`identity-attained-order-end-to-end`). At order 14 the
default wrangler's PDE-conforming leaf engine refuses the `Laplace-Dx` and
`Laplace-Dy` tables (its parity check of the modal-to-nodal matrix is just
above its tolerance); a wrangler made with `pde_conforming=None` applies
List 1 from them.
[Rows at chosen targets](#rows-at-arbitrary-targets) stay cheap at any
supported order.

A gradient table scales with one power of
the box width, so one level-0 table serves every level, as for a Duffy-built
gradient table.

The biharmonic tables are `"Biharmonic"` in either dimension, the tables of
{class}`sumpy.kernel.BiharmonicKernel`: $-r/(8\pi)$ in 3D and
$r^2 \log r/(8\pi)$ in 2D.

```python
table_3d, _ = build_identity_table(3, "Biharmonic", 6, source_box_level=4)
table_2d, _ = build_identity_table(2, "Biharmonic", 6, source_box_level=4)
```

Their derivatives in the target's coordinates are `"Biharmonic-Dx"`,
`"Biharmonic-Dy"` and, in 3D, `"Biharmonic-Dz"`, at orders 1 to 24:

```python
dx_table, _ = build_identity_table(3, "Biharmonic-Dx", 6, source_box_level=4)
```

Its second and third derivatives are built too, as bases for the tables of
other kernels rather than as kernels of their own. A name lists two or three
axes in increasing order: `"Biharmonic-Dxx"`, `"Biharmonic-Dxy"` and
`"Biharmonic-Dyy"`, and in 3D also `"Biharmonic-Dxz"`, `"Biharmonic-Dyz"` and
`"Biharmonic-Dzz"`; `"Biharmonic-Dxxx"`, `"Biharmonic-Dxxy"` and so on, and in 3D
`"Biharmonic-Dxyz"` among them.

```python
dxy_table, _ = build_identity_table(3, "Biharmonic-Dxy", 6, source_box_level=4)
dxxz_table, _ = build_identity_table(3, "Biharmonic-Dxxz", 6, source_box_level=4)
```

The table manager builds and stores them under these names
(`mgr.get_table(3, "Biharmonic-Dxy", 6, source_box_level=4)`), and assembles
the tables of the Stokeslet, of the Kelvin displacement, of their first
derivatives and of the stresses from them
({ref}`requests-auto-builds-by-recipe`). A
{class}`~volumential.source.VolumePotentialSource` for a second or third
derivative of the biharmonic uses them as well.

Unlike the Laplace tables, a biharmonic table serves one box width only; see
[the biharmonic in a solve](#the-biharmonic-in-a-solve-one-table-per-level).

## Using it in a solve: prime the cache

The solvers ask a {class}`~volumential.tables.cache.NearFieldInteractionTableManager`
for their tables. Register an identity-built table in the manager's cache
before the first solve, and the solve loads it instead of building one by
Duffy quadrature:

```python
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.identity import register_identity_table

with NearFieldInteractionTableManager("nft.sqlite", root_extent=1.0) as mgr:
    request, certificate = register_identity_table(mgr, 3, "Laplace", 8)
    table, recomputed = mgr.get_table(3, "Laplace", 8)
    assert not recomputed and table.provenance_method == "identity"
```

Register at the level the solver requests, which is level 0 for
{class}`~volumential.source.VolumePotentialSource` and the drivers, with the
manager's own `root_extent`; the helper uses it. In 2D, register each kernel
the solve uses:

```python
with NearFieldInteractionTableManager("nft2d.sqlite", root_extent=1.0) as mgr:
    for kernel_type in ("Laplace", "Laplace-Dx", "Laplace-Dy"):
        register_identity_table(mgr, 2, kernel_type, 8)
```

In 3D the same goes for the potential and its gradients:

```python
with NearFieldInteractionTableManager("nft3d.sqlite", root_extent=1.0) as mgr:
    for kernel_type in ("Laplace", "Laplace-Dx", "Laplace-Dy", "Laplace-Dz"):
        register_identity_table(mgr, 3, kernel_type, 8)
    dx_table, recomputed = mgr.get_table(3, "Laplace-Dx", 8)
    assert not recomputed and dx_table.provenance_method == "identity"
```

The 2D Laplace tables use Volumential's exact level scaling (one level-0
table serves every box size, with the log term of the size for the
potential), so the level-0 table is the one to register. The record carries the
certificate's scalars as provenance (`provenance_method`,
`provenance_route_threshold`, `provenance_rows_route_V`, ...), and the cache
checks its payload checksum on every load.

Alternatively, hand the table to the source directly:
{class}`~volumential.source.VolumePotentialSource` takes a
`near_field_table=` argument. Build it at level 0 with `root_extent` equal to
the root extent of the source's box tree, which is what the manager path
would have requested.

A later request for the same slot that passes a `build_config` is not served
from the record, which stores none: a writable manager builds that request's
table by Duffy quadrature and returns it, and the record stays
({ref}`cached-records-under-auto`); a read-only one raises `RuntimeError`. Registration itself needs a writable
manager: a read-only one raises `RuntimeError` before anything is built.

### Large payloads and older caches

A record's payload (the stored ids and values, compressed) is one SQLite
value up to {data}`~volumential.tables.cache.PAYLOAD_CHUNK_BYTES` (256 MiB,
or half the connection's value limit if that is smaller). A larger one is
split into chunks of that size, stored in their own table of the same
database within the same write, and the record's payload holds a short
manifest (chunk count, total size and a CRC-32 of the whole payload). A
load reassembles the chunks and checks the manifest's size and CRC-32 and
then the record's checksum, as for any payload; a missing or damaged chunk is a
corrupt record, which a writable manager rebuilds and a read-only one
refuses. The record's key, its provenance, its checksum and the schema
version (5.0) are unchanged: chunking is below them.

An existing cache keeps working: its records are single values and load as
before, and a writable manager adds the empty chunk table when it opens the
database. A payload of at most 256 MiB is written as a single value, as
before, and every release reads it. A record whose payload is above
256 MiB is written by this release in chunks, and an older install sharing
the cache cannot read it: a release before this one opens the cache but
treats that record as corrupt. A writable older manager then rebuilds the record and writes it as
one value, which works only if the payload is below that release's limit on
one SQLite value ($10^9$ bytes by default): whole gradient tables at orders
12 and 13 and the potential at orders 14 to 16. The rebuild leaves the
chunks in place until this release next writes that record, which removes
them. A payload above that limit, such as a whole gradient table at order
14, the older release cannot store at all, so its rebuild raises when it
writes the record (SQLite's "string or blob too big"). A read-only older
manager refuses every chunked record: `get_table` raises `RuntimeError`.

### The biharmonic in a solve: one table per level

Volumential has no level law for `BiharmonicKernel`
({mod}`volumential.kernels.symmetry` infers none), so its List 1 evaluation
takes one table per source box level, whichever builder made it. A single
table must have the level of every source box, such as the leaf level of a
uniform tree, and a list of tables covers consecutive levels from the
coarsest. Build one table per level the solve uses and pass the list,
keyed by the kernel, to a wrangler or as the `near_field_table=` argument of
{class}`~volumential.source.VolumePotentialSource`:

```python
from sumpy.kernel import BiharmonicKernel

tables = [build_identity_table(3, "Biharmonic", 6, source_box_level=level)[0]
          for level in (3, 4, 5)]
near_field_table = {repr(BiharmonicKernel(3)): tables}
```

Registering them in a manager's cache primes the requests made under the
name `"Biharmonic"`, such as
`mgr.get_table(3, "Biharmonic", 6, source_box_level=4)`:

```python
with NearFieldInteractionTableManager("bh.sqlite", root_extent=1.0) as mgr:
    for level in (3, 4, 5):
        register_identity_table(mgr, 3, "Biharmonic", 6, source_box_level=level)
```

The gradients work the same way, under their own names and keyed by
`repr(AxisTargetDerivative(axis, BiharmonicKernel(3)))`.

{class}`~volumential.source.VolumePotentialSource` makes those requests, one
per level of its active leaves, so it loads the registered records, and its
manager builds by the identity any level the cache does not hold.

## Rows at arbitrary targets

{func}`~volumential.tables.identity.layout.identity_cardinal_rows` returns every
source mode's integral at any targets, with no table involved:

```python
import numpy as np
from volumential.tables.identity import identity_cardinal_rows

rows = identity_cardinal_rows(np.array([[1.3, 0.5, 0.5]]), 4)  # shape (1, 64)
rows_2d = identity_cardinal_rows(np.array([[1.3, 0.5]]), 4,
                                 kernel_type="Laplace-Dy")  # shape (1, 16)
dx_rows = identity_cardinal_rows(np.array([[1.3, 0.5, 0.5]]), 4,
                                 kernel_type="Laplace-Dx")  # shape (1, 64)
```

Entry `[t, a0 q^2 + a1 q + a2]` is the integral over $[0, b]^3$ of the
product of the cardinal functions $l_{a_0}, l_{a_1}, l_{a_2}$ against
$1/(4\pi |x_t - y|)$ (against $-|x_t - y|/(8\pi)$ with
`kernel_type="Biharmonic"`, and the derivative in the target's $x$, $y$
or $z$ with `-Dx`, `-Dy` or `-Dz` appended to either name), in the mode
order of
{class}`~volumential.tables.table.NearFieldInteractionTable`. The dimension
is the targets' own, and in 2D entry `[t, a0 q + a1]` is the integral over
$[0, b]^2$ against the kernel `kernel_type` names (`"Laplace"` by default).
Targets may lie anywhere: inside the box, outside it, or on its faces, edges
and corners.

## The certificate

{class}`~volumential.tables.identity.layout.IdentityBuildCertificate` records what a
build did: the rows computed per route (`V` identity, `S0`-`S2` slabs, `T`
tensor Gauss; in 2D the strips `S0` and `S1`, and `S2` is always 0), the
threshold of the identity route before and after the small-order cap, the
table scale it refers to, the largest Gauss node counts used, the face
problems by method (none in 2D), the dimension and kernel, and wall time by
stage. `certificate.as_provenance()` is its scalar summary without the wall
times.

## Settings and refusals

{class}`~volumential.tables.identity.routes.IdentityBuildConfig` holds the settings:

- `route_threshold_cap` (100): the largest growth the identity route may
  admit. It binds at small orders, and at every order for the 2D tables;
  see the design note.
- `error_target` ($10^{-11}$): the rounding error, relative to the table
  scale, the threshold is set for.
- `quadrature_tolerance` ($10^{-17}$): the Gauss truncation target of the
  node counts.
- `row_node_cap` and `face_node_cap` (unset): the Gauss nodes per axis of a
  quadrature row and of a semi-analytic face. Unset, they are a budget,
  $8q + 32$ and $32q$: every row is planned within it first, and only a row
  with no route within the budget is planned again with up to
  `node_ceiling` nodes. Set to an integer, a cap is a hard limit for its
  own count, the row axis or the face, as in earlier releases; a count whose
  cap is unset stays a budget. In 2D every edge has a closed form, so
  `face_node_cap` does not apply.
- `node_ceiling` (2,048): the most Gauss nodes a row axis or
  a face may use beyond the budget. It guards against a runaway count; no
  row of a supported table comes near it (the largest count measured is
  given in {doc}`../benchmarks/identity-attained-order`).
- `max_q_order` (24): the highest order accepted, a positive integer. The
  default covers tested orders up to 24; a higher value is accepted at the
  caller's discretion, and rows without an admissible route are still refused.
  The hardest rows of the 3D Laplace and biharmonic tables were measured within
  $10^{-12}$ of the table scale up to order 24, and those of the 2D tables up
  to order 32; what limits those tables there is the memory and time of a whole
  table ({doc}`../benchmarks/identity-attained-order`). The 3D Laplace gradient
  tables have their own limit, 14
  ({data}`~volumential.tables.identity.layout.IDENTITY_ORDER_LIMITS`), which
  no setting raises: above it they are refused with `NotImplementedError`,
  which points to Duffy quadrature, whatever `max_q_order` is, and an order
  within it but above `max_q_order` with `ValueError`;
  {func}`~volumential.tables.identity.layout.max_identity_order`
  gives the order limit of a pair under a configuration.

A row with no admissible route within the ceiling (or within the caps, where
they are set) raises
{class}`~volumential.tables.identity.routes.IdentityRouteError`, which names the
target, its growth indicator, the node counts it needs and the setting to
raise. The builder has no fallback, and nothing is returned or registered.
With the defaults no row is refused at any supported order, in 2D or 3D,
for any of the supported tables. The certificate's `rows_beyond_budget`
counts the rows that used more nodes than the budget. They are rows next
to a corner of the box: in the supported range only the 3D gradient tables
from order 14 have them (8 rows over all cases at order 14; 368 at 15 and 392
at 16 for the biharmonic's; the certificate counts the stored rows among
them); with `max_q_order`
raised, the 3D biharmonic from order 18 and the 3D Laplace potential from
order 20 have them too, and the 2D tables have none up to order 32
({doc}`../benchmarks/identity-attained-order`).

## Supported range

This release builds, on uncut source boxes at orders 1 to 24 by default
(1 to 14 for the 3D Laplace gradients):

| `dim` | `kernel_type` | table |
|---:|---|---|
| 3 | `"Laplace"` | $1/(4\pi r)$ |
| 3 | `"Laplace-Dx"`, `"Laplace-Dy"`, `"Laplace-Dz"` | its derivative in the target's $x$, $y$, $z$, orders 1 to 14 |
| 2 | `"Laplace"` | $-\tfrac{1}{2\pi} \log r$ |
| 2 | `"Laplace-Dx"`, `"Laplace-Dy"` | its derivative in the target's $x$, $y$ |
| 3 | `"Biharmonic"` | $-r/(8\pi)$ |
| 3 | `"Biharmonic-Dx"`, `"Biharmonic-Dy"`, `"Biharmonic-Dz"` | its derivative in the target's $x$, $y$, $z$ |
| 2 | `"Biharmonic"` | $r^2 \log r/(8\pi)$ |
| 2 | `"Biharmonic-Dx"`, `"Biharmonic-Dy"` | its derivative in the target's $x$, $y$ |

and, as bases for other kernels' tables, the second and third derivatives of the
biharmonic
({data}`~volumential.tables.identity.layout.INTERNAL_IDENTITY_KERNELS`):

| `dim` | `kernel_type` |
|---:|---|
| 3 | `"Biharmonic-Dxx"`, `"Biharmonic-Dxy"`, `"Biharmonic-Dxz"`, `"Biharmonic-Dyy"`, `"Biharmonic-Dyz"`, `"Biharmonic-Dzz"` |
| 2 | `"Biharmonic-Dxx"`, `"Biharmonic-Dxy"`, `"Biharmonic-Dyy"` |
| 3 | `"Biharmonic-Dxxx"`, `"Biharmonic-Dxxy"`, `"Biharmonic-Dxxz"`, `"Biharmonic-Dxyy"`, `"Biharmonic-Dxyz"`, `"Biharmonic-Dxzz"`, `"Biharmonic-Dyyy"`, `"Biharmonic-Dyyz"`, `"Biharmonic-Dyzz"`, `"Biharmonic-Dzzz"` |
| 2 | `"Biharmonic-Dxxx"`, `"Biharmonic-Dxxy"`, `"Biharmonic-Dxyy"`, `"Biharmonic-Dyyy"` |

The powers of the distance, without a constant
({data}`~volumential.tables.identity.layout.POWER_IDENTITY_KERNELS`), are the terms
of an expansion of another radial kernel, such as Yukawa's or Helmholtz's, about the
target. {func}`~volumential.tables.identity.layout.build_identity_table` and
{func}`~volumential.tables.identity.layout.identity_cardinal_rows` build them by name.
The table manager has no slot for them, and {doc}`unwindowed-rke-tables` assembles
such kernels from them:

| `dim` | `kernel_type` | table |
|---:|---|---|
| 3 | `"Power-1"`, `"Power0"`, ..., `"Power10"` | $r^p$ |
| 2 | `"PowerLog0"`, `"PowerLog2"`, ..., `"PowerLog10"` | $r^p \log r$ |
| 2 | `"Power0"`, `"Power2"`, ..., `"Power10"` | $r^p$ |

One table serves every box size $b$: from the table $T_p$ of the unit box, the table
of $r^p$ is $b^{d + p}\, T_p$, and that of $r^p \log r$ is $b^{2 + p}$ times itself plus
$\log b$ times the table of $r^p$.

Every other `(dim, kernel_type)` raises `NotImplementedError`; the list of the
first table is
{data}`~volumential.tables.identity.layout.SUPPORTED_IDENTITY_KERNELS`.
The second derivatives of the Laplace kernel, other kernels and cut cells are later work, listed in
the design note's scope section. For them Duffy quadrature ({doc}`table-build-routing`)
and the windowed channels ({doc}`windowed-rke-tables`) remain the builders.
