# Identity-built 3D Laplace gradient tables against Duffy

This study compares two builders of the 3D Laplace target-gradient tables
`Laplace-Dx`, `Laplace-Dy` and `Laplace-Dz` on the unit source box:
{func}`~volumential.tables.identity.layout.build_identity_table`
({doc}`../design-notes/identity-tables`, section on target gradients in
three dimensions) and the default target-grouped batched Duffy build
({doc}`../user-guide/table-build-routing`). The tables hold
$\partial/\partial x_k$ of $\int l_i(y)/(4\pi |x - y|)\, dy$, as the table
manager's kernels of those names define them. Both builders fill the same
stored entries, one representative per orbit of the 16 symmetries of the
cube that map the derivative's axis to itself (622 at order 2, 6,816 at
order 3, 2,294,272 at order 8). Errors are the largest absolute difference
over a scale: against references, the table scale the certificate records
(the largest entry of the unit-box rows at the box's nodes and at the 26
points of its boundary in $\{0, 1/2, 1\}^3$); between two tables, the
largest stored entry of the Duffy table at its default orders. The identity
builds these tables at orders 1 to 14 and refuses higher orders; rows of
orders 15 to 24 were measured with that limit lifted, to show where it lies
({doc}`identity-attained-order`).

## References

`test/reference_data/identity_laplace3d_gradient_references.csv` holds 664
entries at orders 3, 5, 8 and 12, with all three components per entry:

- for each of the ten 2:1 orbit classes, the targets nearest the source box
  (for the self case, the central and the outermost one), the target with
  the largest identity growth and a seeded random target;
- at odd orders, coarser targets in the plane of a source-box face;
- at orders 3 and 8, points on the box's faces, edges and corners, and next
  to them by a few units in the last place, which are not table entries and
  serve the tests of arbitrary targets.

The entries are computed in 80-bit extended precision by methods that share
nothing with either builder. A target in the box or on its boundary uses the
decomposition of the box into cones with the target as apex: the gradient
kernel times the face height, $(f - x)_k h / |f - x|^3$, does not depend on
the ray parameter, so the ray integral is a polynomial moment, and the face
integrals use panels graded toward the target's foot. An exterior target
uses an octree of tensor Gauss leaves, each at least one of its widths from
the target. Every entry is computed at two resolutions, which agree within
$1.3\times10^{-18}$ of each component's scale. The file header records the
generator's SHA-256 and the Volumential commit that supplied the table
geometry; the generator is
`test/reference_data/generate_identity_laplace3d_gradient_references.py`.

For the measurements below, more rows (every mode at a target) were
computed with the same generator's integrators and are not stored in the
repository:

- at every order from 1 to 16, the hardest rows of each route: for each
  derivative axis and each route of the identity's plan, the 6 targets of
  largest growth and the 6 nearest the box, chosen once from the plan with
  the potential's threshold and once from the plan with a quarter of it
  (orders 1 to 13), 12 to 60 rows per order and selection;
- at orders 3, 4 and 5, every row that a stored entry of the three tables
  needs (594, 1,408 and 2,750 rows);
- at every order from 1 to 12, the six targets nearest the source box in
  every one of the 139 cases, ranked by the distance from the box and then
  by the distance to its boundary (834 targets per order, one per case at
  order 1).

Their two resolutions agree within $1.1\times10^{-18}$ of the table scale.

## Accuracy

The largest error of the identity rows over the table scale, on the
hardest rows of both selections, for the three components. "Quarter" is the
builder as shipped, whose route threshold is a quarter of the potential's;
"potential's" is the same builder with the potential's own threshold.

| Order | Table scale | Quarter (shipped) | Potential's threshold |
|---:|---:|---:|---:|
| 1 | 0.2067 | 1.7e-16 | 1.7e-16 |
| 2 | 0.05505 | 8.0e-15 | 5.4e-15 |
| 3 | 0.08136 | 2.4e-14 | 3.2e-14 |
| 4 | 0.05601 | 9.0e-14 | 1.3e-13 |
| 5 | 0.04931 | 8.8e-14 | 5.7e-13 |
| 6 | 0.04044 | 2.1e-13 | 1.8e-13 |
| 7 | 0.03500 | 1.5e-12 | 1.5e-12 |
| 8 | 0.02965 | 3.1e-13 | 2.6e-12 |
| 9 | 0.02593 | 1.4e-12 | 4.8e-12 |
| 10 | 0.02308 | 1.3e-12 | 8.9e-12 |
| 11 | 0.02103 | 1.8e-12 | 1.5e-11 |
| 12 | 0.01898 | 1.6e-12 | 5.6e-12 |
| 13 | 0.01740 | 3.2e-12 | 2.6e-12 |
| 14 | 0.01605 | 2.7e-12 | 5.9e-12 |
| 15 | 0.01498 | 5.5e-12 | 1.4e-11 |
| 16 | 0.01391 | 1.0e-11 | 1.0e-11 |

The "potential's threshold" column is measured on the selection made with
that threshold only. At orders 13 to 16 the "quarter" column also covers
the hardest rows of the quarter's own plan of all rows, among them the rows
next to the box's corners that need more Gauss nodes than the node budget
(8, 8 and 392 of the rows of all 139 cases at orders 14, 15 and 16), which
earlier releases refused; see {doc}`identity-attained-order` for orders 13
to 24. Orders 15 and 16 exceed the bar of $5\times10^{-12}$, which is why
the builder stops at order 14. On every row a stored entry needs
at orders 3, 4 and 5 the shipped builder is within $2.8\times10^{-14}$,
$1.9\times10^{-13}$ and $4.6\times10^{-13}$ of the table scale.

The figures in the table above are maxima over the selected rows, not over
whole tables, and a selection can miss the worst row. On the six targets
nearest the box in every case, the largest error of the three components
over the table scale is:

| Order | Six nearest targets in every case |
|---:|---:|
| 1 | 1.7e-16 |
| 2 | 2.2e-14 |
| 3 | 2.4e-14 |
| 4 | 1.0e-13 |
| 5 | 9.8e-14 |
| 6 | 2.5e-13 |
| 7 | 4.8e-13 |
| 8 | 4.8e-13 |
| 9 | 1.4e-12 |
| 10 | 1.3e-12 |
| 11 | 1.8e-12 |
| 12 | 2.7e-12 |

At orders 2, 4, 5, 6, 8 and 12 these rows are worse than the hardest-row
selections, by up to a factor 2.7 (order 2); at order 12 the worst,
$2.7\times10^{-12}$, is at finer 2:1 targets next to a corner of the source
box. Every row measured at orders 1 to 12 is within $2.8\times10^{-12}$ of
the table scale. The tests
assert $5\times10^{-12}$ against the stored references, where the 3D
Laplace and biharmonic tests assert $10^{-12}$: for rows at orders 3, 5, 8
and 12, and for whole tables built at order 8, which are compared at the
156 table entries the reference file lists at that order, not at every
entry.

### The threshold

With the potential's threshold the gradient rows lost up to
$1.5\times10^{-11}$ of the table scale at order 11, on identity rows next to
an edge of the box with growth near the threshold, and up to
$4.8\times10^{-12}$ on slab rows at order 9, whose two end faces (the faces
normal to the derivative's axis, which a gradient takes with weight one)
used the face recurrence. Measured on the first selection, a smaller
threshold for the gradient removes both:

| Threshold | Worst at orders 8 to 16 | Order 8 build, first call (s) | Rows of all cases without a route |
|---|---:|---:|---|
| the potential's | 1.5e-11 | 5.24 | none at orders 1 to 16 |
| a quarter | 2.1e-12 | 5.62 | none up to order 13 |
| an eighth | 1.1e-12 | not measured | 8 at order 12, with the earlier row cap |
| a sixteenth | 1.1e-12 | 6.02 | not measured |
| the potential's, end faces by recurrence only at growth 1 | 6.8e-12 | not measured | not measured |

The builder ships a quarter (`GRADIENT_THRESHOLD_DIVISOR = 4`). With the
row cap of earlier releases (128 nodes at order 12) an eighth left rows next
to a corner of the box at order 12 with no admissible route, because their
Gauss node counts (131) exceeded it; rows may now use more nodes than the
budget, and an eighth and a sixteenth were measured again at orders 13 to
20 ({doc}`identity-attained-order`): they lower the worst row at some
orders and raise it at others, so the quarter stays at every order. The
order-8 builds of this table were single first calls of `Laplace-Dx` in
one session.

### Agreement with Duffy

The difference between the two tables over the Duffy table's largest stored
entry, on all stored entries of `Laplace-Dx`. With Duffy at its default
orders the other two components gave maxima within 5% of these at orders 1
to 4.

| Order | Duffy 20/61 | Duffy 32/91 | Duffy 48/151 | Duffy 20/61 against 48/151 |
|---:|---:|---:|---:|---:|
| 1 | 1.6e-13 | 3.1e-13 | 1.0e-12 | 9.4e-13 |
| 2 | 9.1e-11 | 6.5e-13 | 1.9e-12 | 9.1e-11 |
| 3 | 1.4e-08 | 2.0e-11 | 9.6e-13 | 1.4e-08 |
| 4 | 1.2e-06 | not measured | not measured | not measured |
| 5 | 1.2e-05 | not measured | not measured | not measured |
| 8 | 6.3e-04 | not measured | not measured | not measured |

The difference is Duffy's error: at order 3 the identity agrees with the
tightest Duffy settings to $9.6\times10^{-13}$, where Duffy at its default
orders is $1.4\times10^{-8}$ off, and the identity is within
$2.8\times10^{-14}$ of the references on every stored row. At order 8 the
difference grows to $6.3\times10^{-4}$, where the identity is within
$3.1\times10^{-13}$ of the references on the hardest rows. At orders 1 and
2 the comparison was repeated on every entry of the full tables (139 and
8,896 entries per component), each read through the table's own symmetry
reconstruction with its sign, and gave the same maxima for all three
components. The default test suite compares whole tables at order 1
(`Laplace-Dx`) with a bar of $2\times10^{-12}$; the full-accuracy tier adds
the other components at order 1 and all three at order 2, with a bar of
$10^{-9}$.

## Build time and memory

| Order | Stored entries | Rows (V / S / T) | Threshold | Identity, first call (s) | Identity, warm (s) | Identity peak RSS (MiB) | Duffy 20/61, first call (s) | Duffy 20/61, second call (s) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 16 / 0 / 0 | 25 | 0.105 | 0.049 | 190 | 0.31 | 0.11 |
| 2 | 622 | 115 / 3 / 6 | 25 | 0.148 | 0.080 | 184 | 1.90 | 1.68 |
| 3 | 6,816 | 267 / 149 / 16 | 25 | 0.287 | 0.210 | 187 | 7.60 | 7.26 |
| 4 | 36,640 | 367 / 657 / 0 | 25 | 0.601 | 0.501 | 198 | 24.5 | 21.9 |
| 5 | 139,408 | 474 / 1,525 / 1 | 25 | 1.16 | 1.00 | 231 | 59.1 | 56.3 |
| 6 | 410,670 | 653 / 2,803 / 0 | 25 | 1.96 | 1.65 | 328 | not measured | not measured |
| 7 | 1,036,096 | 934 / 4,554 / 0 | 25 | 3.09 | 2.51 | 540 | not measured | not measured |
| 8 | 2,294,272 | 1,133 / 7,059 / 0 | 25 | 5.61 | 4.22 | 971 | 466 | 463 |
| 9 | 4,655,136 | 1,342 / 10,322 / 0 | 20.5 | 9.73 | 6.83 | 1,771 | not measured | not measured |
| 10 | 8,728,750 | 1,731 / 14,269 / 0 | 12.5 | 16.9 | 10.5 | 3,157 | not measured | not measured |

The rows are those of `Laplace-Dx`; `Laplace-Dy` and `Laplace-Dz` measured
at orders 4 and 8 took the same rows and the same time within 4%, with the
same peak memory within 2%. The order-8 Duffy build's resident memory, sampled
every 5 s, peaked at 1.6 GB. S counts the slab rows of every axis. The
identity build was 35 times faster than Duffy's second call at order 3, 44
times at order 4 and 56 times at order 5, warm, and 110 times at
order 8. At orders 3 to 10 a table needed $16 q^3$ rows, of the $139 q^3$
rows of all cases.

Whole tables of orders 11 and 12 were not built in these measurements, whose
jobs were limited to 8 GB: the peak memory grows with the stored entries, by
about 360 bytes per entry at order 10 over the 184 MiB of the order-2 build.
A later study on the same host class built order 11 (30.1 s first call,
16.6 s warm, 5,604 MiB peak) and found order 12 to pass 8 GiB in the
enumeration of the stored entries, which then held two 8-byte arrays over
all $139 q^6$ entries of the table. The enumeration now lists the stored
entries in closed form, and whole tables of orders 12 to 14 are built in
at most 1.5 GiB ({ref}`identity-attained-order-memory`). The rows of all 139 cases,
computed in chunks of 4,096 targets without a table, took 32.7 s at order 8
(71,168 rows, peak 240 MiB), 157 s at order 11 (185,009 rows, 309 MiB) and
252 s at order 12 (240,192 rows, 343 MiB); every row had a route.

Each identity row of the timing table is a fresh process making three
builds: the first call, then the median of the other two. Each Duffy row is
a fresh process making two calls. The identity's first call includes
one-time costs, among them Volumential's enumeration of the stored entries,
which the table class caches per process; a Duffy build performs the same
enumeration. The identity build needs no OpenCL runtime. The full
{download}`timing results <identity-laplace3d-gradient-timings.csv>` and
{download}`accuracy results <identity-laplace3d-gradient-accuracy.csv>` are
alongside this page; the accuracy rows at orders 13 to 24 are those of
{doc}`identity-attained-order`, measured with the default node budget and
ceiling.

## Environment

All runs used one host of the Haswell Xeon CPU class (AVX2, hardware FMA),
with OpenMP, OpenBLAS and PoCL each capped at 4 threads. The Duffy builds ran
on the PoCL 7.0 CPU device (LLVM 19.1.7), selected explicitly with no GPU
visible to the process, and every one recorded `batched` routing. The
compile caches persisted across the runs and were not cleared, so the Duffy
first calls ran with a warm cache. Python was 3.12.10, NumPy 2.4.3, SciPy
1.17.1 and PyOpenCL 2026.1.4. The Duffy timings at orders 1 to 5 were taken
before the change of the gradient's threshold, which does not touch the
Duffy build. The comparisons with Duffy at orders 4 and 5, and those of
`Laplace-Dy` and `Laplace-Dz`, used the identity with the potential's
threshold, whose rows are within $6.1\times10^{-13}$ of the references on
every row those tables need, like the shipped builder's; the comparisons of
`Laplace-Dx` at orders 1 to 3 were repeated with the shipped builder and did
not change, and the full-table comparisons and the order-8 comparison used
it. Each time is the wall time of one
`build_identity_table` call or one `build_table` call, measured with
`time.perf_counter()`.

To reproduce one row through the public API:

```python
import time

from volumential.tables.identity import build_identity_table

for _ in range(3):
    t0 = time.perf_counter()
    table, certificate = build_identity_table(3, "Laplace-Dx", 8)
    print(time.perf_counter() - t0, dict(certificate.rows_by_route))
```
