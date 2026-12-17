# Identity-built 3D Laplace tables

{mod}`volumential.tables.identity` builds the 3D Laplace near-field table
from recurrences of a dimension-reducing identity, with Gauss quadrature for
targets far from the source box. It fills the same stored entries as the
default Duffy build, to within Duffy's own quadrature error, without OpenCL
and much faster, especially at high order; see
{doc}`../benchmarks/identity-laplace3d`. {doc}`../design-notes/identity-tables`
explains the method. Duffy quadrature stays the default builder: nothing
changes unless you call this module.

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
manager's own `root_extent`; the helper uses it. The record carries the
certificate's scalars as provenance (`provenance_method`,
`provenance_route_threshold`, `provenance_rows_route_V`, ...), and the cache
checks its payload checksum on every load.

Alternatively, hand the table to the source directly:
{class}`~volumential.source.VolumePotentialSource` takes a
`near_field_table=` argument. Build it at level 0 with `root_extent` equal to
the root extent of the source's box tree, which is what the manager path
would have requested.

One existing behaviour of the cache applies here too. A later request for the
same slot that passes a `build_config` is not served from the record, which
stores none. A writable manager rebuilds the slot by Duffy quadrature and
replaces the record once that build and the cache write succeed; a read-only
manager raises `RuntimeError`. To keep an identity-built table, request it
without a `build_config`. Registration itself needs a writable manager: a
read-only one raises `RuntimeError` before anything is built.

## Rows at arbitrary targets

{func}`~volumential.tables.identity.layout.identity_cardinal_rows` returns every
source mode's integral at any targets, with no table involved:

```python
import numpy as np
from volumential.tables.identity import identity_cardinal_rows

rows = identity_cardinal_rows(np.array([[1.3, 0.5, 0.5]]), 4)  # shape (1, 64)
```

Entry `[t, a0 q^2 + a1 q + a2]` is the integral over $[0, b]^3$ of the
product of the cardinal functions $l_{a_0}, l_{a_1}, l_{a_2}$ against
$1/(4\pi |x_t - y|)$, in the mode order of
{class}`~volumential.tables.table.NearFieldInteractionTable`. Targets may lie
anywhere: inside the box, outside it, or on its faces, edges and corners.

## The certificate

{class}`~volumential.tables.identity.layout.IdentityBuildCertificate` records what a
build did: the rows computed per route (`V` identity, `S0`-`S2` slabs, `T`
tensor Gauss), the threshold of the identity route before and after the
small-order cap, the table scale it refers to, the largest Gauss node counts
used, the face problems by method, and wall time by stage.
`certificate.as_provenance()` is its scalar summary without the wall times.

## Settings and refusals

{class}`~volumential.tables.identity.routes.IdentityBuildConfig` holds the settings:

- `route_threshold_cap` (100): the largest growth the identity route may
  admit. It binds at small orders; see the design note.
- `error_target` ($10^{-11}$): the rounding error, relative to the table
  scale, the threshold is set for.
- `quadrature_tolerance` ($10^{-17}$): the Gauss truncation target of the
  node counts.
- `row_node_cap` ($8q + 32$) and `face_node_cap` ($32q$): the most Gauss
  nodes per axis of a quadrature row and of a semi-analytic face.
- `max_q_order` (16): the highest order accepted, a positive integer. The
  tests cover orders 1 to 16; a higher value is accepted at the caller's
  discretion, and rows without an admissible route are still refused.

A row with no admissible route raises
{class}`~volumential.tables.identity.routes.IdentityRouteError`, which names the
target, its growth indicator and node counts. The builder has no fallback,
and nothing is returned or registered. Raising the caps admits more rows to
the quadrature routes. With the defaults no row is refused at any order
from 1 to 16.

## Supported range

This release builds the 3D Laplace potential table (`dim=3`,
`kernel_type="Laplace"`) on uncut source boxes, at orders 1 to 16. Every
other `(dim, kernel_type)` raises `NotImplementedError`. Other kernels and cut
cells are later work, listed in the design note's scope section. For them,
and for derivative tables, Duffy quadrature ({doc}`table-build-routing`) and
the windowed channels ({doc}`windowed-rke-tables`) remain the builders.
