# Identity-built biharmonic tables against Duffy

This study compares two builders of the biharmonic near-field tables on the
unit source box: {func}`~volumential.tables.identity.layout.build_identity_table`
({doc}`../design-notes/identity-tables`) and the default target-grouped
batched Duffy build ({doc}`../user-guide/table-build-routing`). The tables
are `Biharmonic` in 3D, $-r/(8\pi)$, and in 2D, $r^2 \log r/(8\pi)$, as
{class}`sumpy.kernel.BiharmonicKernel` defines them. Both builders fill the
same stored entries, one representative per symmetry orbit (the same entries
as the Laplace table of that order), whose counts are listed below. Errors
are the largest absolute difference over a scale at that order: on the
reference entries the largest magnitude among that order's entries, as in
the tests; between two tables the largest entry of the Duffy table.

## References

`test/reference_data/identity_biharmonic3d_references.csv` holds 633 entries
and `identity_biharmonic2d_references.csv` 634, at orders 3, 5, 8, 12 and 16.
Their selection follows the Laplace references
({doc}`identity-laplace3d`, {doc}`identity-laplace2d`):

- in 3D, for each of the ten 2:1 orbit classes, the targets nearest the
  source box (for the self case, the central and the outermost one), the
  target with the largest identity growth and a seeded random target; in 2D,
  for each of the 33 List 1 cases, the nearest and a seeded target, and for
  each of the seven classes the target with the largest growth;
- at odd orders, coarser targets that lie in the plane of a source-box face
  (3D) or on the line of an edge (2D);
- at orders 3 and 8, targets on the faces, edges and corners of the box,
  which are not table entries and serve the tests of arbitrary targets.

The entries are computed in 80-bit extended precision by methods that share
nothing with either builder. A target in the box or on its boundary uses the
decomposition of the box into cones (3D) or triangles (2D) with the target
as apex. Along each ray the integrand is a polynomial in the ray parameter
$t$ in 3D, and a polynomial plus a polynomial times $\log t$ in 2D, whose
moments are exact; the face or edge integrals use panels graded toward the
target's foot. An exterior target uses an octree (quadtree) of tensor Gauss
leaves, each at least one of its widths from the target. Every entry is
computed at two resolutions, and the two agree within
$1.2\times10^{-18}$ (3D) and $1.5\times10^{-18}$ (2D) of the scale. The
generators are `test/reference_data/generate_identity_biharmonic3d_references.py`
and `generate_identity_biharmonic2d_references.py`; each file header records
its generator's SHA-256 and the Volumential commit that supplied the table
geometry.

## Accuracy

Identity tables at the default settings and Duffy at its default orders
(angular 20, radial 61), on the reference entries. "Rows" evaluates
{func}`~volumential.tables.identity.layout.identity_cardinal_rows` at every
reference target, including the boundary targets; "table" reads each
reference entry from the built table through its stored image.

| Dim | Order | Identity, rows | Identity, table | Duffy 20/61, table |
|---:|---:|---:|---:|---:|
| 3 | 3 | 1.0e-15 | 1.8e-15 | 3.1e-13 |
| 3 | 5 | 1.5e-15 | 1.6e-15 | 3.5e-10 |
| 3 | 8 | 4.3e-15 | 2.8e-15 | 4.8e-06 |
| 3 | 12 | 2.3e-15 | 2.3e-15 | not measured |
| 3 | 16 | 3.7e-15 | not measured | not measured |
| 2 | 3 | 1.3e-15 | 1.1e-15 | 3.5e-15 |
| 2 | 5 | 3.2e-15 | 3.2e-15 | 2.6e-12 |
| 2 | 8 | 3.9e-15 | 3.9e-15 | 1.4e-09 |
| 2 | 12 | 2.1e-15 | 2.1e-15 | 5.2e-05 |
| 2 | 16 | 8.0e-15 | 8.0e-15 | 2.2e-02 |

The identity tables stay within $8\times10^{-15}$ of the scale at every
order measured. Duffy at its default orders loses accuracy with the order,
in both dimensions from order 5 on; at order 16 in 2D it is off by 2 % of
the scale. The whole 3D table of order 16 was not read against the
references: its rows were (above). The test suite asserts $10^{-12}$ for
identity rows and tables against these references.

### Agreement with Duffy

The difference between the two tables, entry by entry, over the Duffy
table's largest entry, on the stored entries:

| Order | 3D, Duffy 20/61 | 3D, Duffy 40/121 | 2D, Duffy 20/61 | 2D, Duffy 48/151 |
|---:|---:|---:|---:|---:|
| 1 | 6.6e-14 | 3.5e-13 | 1.1e-15 | 2.1e-15 |
| 2 | 6.0e-14 | 3.0e-13 | 1.8e-15 | 2.8e-15 |
| 3 | 2.7e-13 | 6.4e-13 | 2.2e-15 | 2.4e-15 |
| 4 | 9.6e-12 | not measured | 1.2e-13 | 5.1e-15 |
| 5 | not measured | not measured | 1.4e-12 | 5.6e-15 |
| 6 | not measured | not measured | 2.7e-12 | not measured |
| 8 | not measured | not measured | 3.6e-09 | not measured |

At orders 1 to 3 in 3D and 1 to 4 in 2D the comparison was repeated on every
entry of the full tables (139 to 101,331 entries in 3D, 33 to 8,448 in 2D),
each read through the table's own symmetry reconstruction, and gave the same
maxima. In 3D the two Duffy settings differ from each other by about as much as,
or more than, the identity differs from either ($2.7\times10^{-13}$ to
$6.0\times10^{-13}$ at orders 1 to 3), and at order 3 the identity is within
$1.8\times10^{-15}$ of the references where Duffy 20/61 is within
$3.1\times10^{-13}$: the difference is Duffy's error. In 2D, Duffy 48/151
agrees with the identity to $5.6\times10^{-15}$ up to order 5. A table at
level 1 (2D, orders 2 and 3) agrees with Duffy's to $3.4\times10^{-15}$. The
default test suite compares whole tables at orders 1 and 2 in 3D and 1 to 3
in 2D, and at order 2 and level 1 in 2D, with bars of ten to twenty times
these differences; the full-accuracy tier adds 3D order 3.

### The threshold and the small-order cap

The identity route is admitted where its growth indicator is at most
$\tau = \min(\tau_{\max}, \tau_0)$; the design note gives $\tau_0$ and the
two changes these kernels need, the magnitude of the negative 3D centre
potential and the table scale of a kernel that grows with the distance.
Without the cap, $\tau_0$ for the 3D table is 18,940 at order 3, 1,894 at
order 5, 174 at order 8, 66.9 at order 10, 30.4 at order 12 and 8.7 at
order 16 (the 3D Laplace table's are 4,820, 756, 105, 50.0, 27.1 and 10.2).
The default cap $\tau_{\max} = 100$ binds up to order 9 in 3D and at every
order in 2D, where $\tau_0$ is above $7\times10^{4}$ at every order up to 16.
On the reference entries of the table:

| Cap | 3D, order 3 | 3D, order 5 | 3D, order 8 | 2D, order 3 | 2D, order 5 | 2D, order 8 |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 1.0e-15 | 1.8e-15 | 2.8e-15 | 7.4e-16 | 3.2e-15 | 3.9e-15 |
| 30 | 1.0e-15 | 1.8e-15 | 2.8e-15 | 7.4e-16 | 3.2e-15 | 3.9e-15 |
| 100 | 1.8e-15 | 1.6e-15 | 2.8e-15 | 1.1e-15 | 3.2e-15 | 3.9e-15 |
| 300 | 1.8e-15 | 1.6e-15 | 1.7e-15 | 2.0e-15 | 3.2e-15 | 3.9e-15 |
| none | 9.3e-14 | 5.6e-15 | 1.7e-15 | 7.5e-14 | 3.3e-12 | 3.4e-14 |

As for Laplace, admitting the identity without a cap costs digits, and the
default cap keeps them. Uncapped, the 2D table of order 5 lost
$3.3\times10^{-12}$ of the scale: within the error target of $10^{-11}$ the
uncapped threshold is set for, but not within the tests' bar of $10^{-12}$,
which the default cap meets with three orders of magnitude to spare.

## Build time and memory

| Dim | Order | Stored entries | Rows (V / S / T) | Identity, first call (s) | Identity, warm (s) | Identity peak RSS (MiB) | Duffy 20/61, first call (s) | Duffy 20/61, second call (s) | Duffy peak RSS (MiB) |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 2,510 | 195 / 58 / 13 | 0.076 | 0.044 | 179 | 1.28 | 1.14 | 345 |
| 3 | 5 | 48,230 | 439 / 810 / 1 | 0.30 | 0.18 | 187 | 9.22 | 8.67 | 356 |
| 3 | 8 | 776,096 | 935 / 4,185 / 0 | 2.07 | 0.86 | 264 | 88.8 | 74.8 | 787 |
| 3 | 12 | 8,732,616 | 2,399 / 14,610 / 271 | 18.0 | 5.13 | 1,014 | not measured | not measured | not measured |
| 3 | 16 | 48,854,656 | 4,961 / 31,734 / 4,265 | 96.0 | 19.7 | 4,734 | not measured | not measured | not measured |
| 2 | 3 | 357 | 56 / 7 / 0 | 0.034 | 0.0076 | 178 | 0.11 | 0.0079 | 292 |
| 2 | 5 | 2,641 | 87 / 88 / 0 | 0.046 | 0.013 | 177 | 0.12 | 0.013 | 293 |
| 2 | 8 | 17,008 | 118 / 330 / 0 | 0.073 | 0.023 | 180 | 0.18 | 0.057 | 296 |
| 2 | 12 | 85,788 | 220 / 788 / 0 | 0.20 | 0.051 | 188 | 1.76 | 0.15 | 649 |
| 2 | 16 | 270,784 | 354 / 1,438 / 0 | 0.48 | 0.099 | 214 | 2.24 | 0.47 | 667 |

S counts the slab or strip rows of every axis. Every order from 1 to 16 is
in the {download}`timing results <identity-biharmonic-timings.csv>`, with the
raw series, and the accuracy comparisons are in the
{download}`accuracy results <identity-biharmonic-accuracy.csv>`. In 3D the
identity build was 26 times faster than Duffy's second call at order 3 and
87 times faster at order 8, warm; Duffy was not run above order 8. In 2D,
warm, the identity build was about as fast as Duffy's second call up to
order 5 and about five times faster at order 16; the difference that
matters there is accuracy, above. The routes split as for the Laplace table
of the same order, at every order the Laplace benchmarks list, except at
orders 10 and 12 in 3D, where the higher threshold (66.9 and 30.4 against
50.0 and 27.1) admits 50 and 6 more rows to the identity. With the default
caps no row was refused at any order from 1 to 16 in either dimension.

Each identity row is a fresh process making five calls (three from order 13
in 3D): the first call, then the median of the others. Each Duffy row is a
fresh process making two calls. The identity's first call includes one-time
costs, among them Volumential's enumeration of the stored entries, which the
table class caches per process; a Duffy build performs the same enumeration.
The identity build needs no OpenCL runtime. In 3D its peak memory is about
that of the 3D Laplace identity build of the same order
({doc}`identity-laplace3d`): measured on one host in one session, a fresh
process per kernel making two builds, the peak resident set was 1,149 MiB
(biharmonic) against 1,150 MiB (Laplace) at order 12 and 5,478 MiB against
5,481 MiB at order 16. Peak resident set varies between processes: these
figures are 13% and 16% above those of the timing processes in the table
above.

## Environment

All runs used one host of the Zen 5 EPYC CPU class (AVX-512, hardware FMA),
with OpenMP, OpenBLAS and PoCL each capped at 4 threads. The Duffy builds ran
on the PoCL 7.0 CPU device (LLVM 19.1.7), selected explicitly with no GPU
visible to the process, and every one recorded `batched` routing. The
compile caches (the PoCL kernel cache and `XDG_CACHE_HOME`) persisted across
the runs and were not cleared, so the Duffy first calls ran with a warm
cache; a first call with a cold cache adds code generation and compilation,
which was not measured. Python was 3.12.14, NumPy 2.4.3 and SciPy 1.17.1,
from `uv sync --frozen` of the lock. The measured library code is this
change's table builder; a later commit of the change took the 2D table
scale at the far corner too, which changes the uncapped 2D threshold and the
certificate's scale but no route and no value, and the 2D identity rows were timed again after it. Each time is the
wall time of one `build_identity_table` call or one `build_table` call,
measured with `time.perf_counter()`.

To reproduce one row through the public API:

```python
import time

from volumential.tables.identity import build_identity_table

for _ in range(5):
    t0 = time.perf_counter()
    table, certificate = build_identity_table(3, "Biharmonic", 8)
    print(time.perf_counter() - t0, dict(certificate.rows_by_route))
```
