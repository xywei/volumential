# Identity-built 2D Laplace tables against Duffy

This study compares two builders of the 2D Laplace near-field tables on the
unit source box: {func}`~volumential.tables.identity.layout.build_identity_table`
({doc}`../design-notes/identity-tables`) and the default target-grouped
batched Duffy build ({doc}`../user-guide/table-build-routing`). It covers
three tables: the potential `Laplace`, $-\tfrac{1}{2\pi}\log r$, and its
derivatives in the target coordinates, `Laplace-Dx` and `Laplace-Dy`. Both
builders fill the same stored entries, one representative per symmetry orbit,
whose counts are listed below. Errors are the largest absolute difference
over a kernel's scale at that order. On whole tables the scale is the
largest reference magnitude in the table; on the reference entries it is the
largest magnitude among that order's entries, as in the tests.

## References

`test/reference_data/identity_laplace2d_references.csv` holds 626 entries at
orders 3, 5, 8, 12 and 16, each with its value and both derivatives. Per
order it has:

- for each of the 33 List 1 cases, the target nearest the source box (for the
  self case, the outermost one) with two modes, and a seeded random target
  with one mode;
- for each of the seven 2:1 orbit classes, the target with the largest
  identity growth, with three modes;
- at odd orders, coarser targets that lie on the line of a source-box edge;
- at orders 3 and 8, seven targets on the edges and corners of the box. These
  are not table entries; they serve the tests of arbitrary targets.

The entries are computed in 80-bit extended precision by methods that share
nothing with either builder. A target in the box or on its boundary uses the
decomposition of the box into four triangles with the target as apex. There
the logarithm splits into $\log t$, integrated exactly through the shifted
Legendre moments, and the logarithm of the distance to the edge point, with
edge panels graded toward the target's foot. The derivatives follow the same
decomposition with an integrand polynomial in $t$. An exterior target uses a
quadtree of tensor Gauss leaves, each at least one of its widths from the
target. Every entry is computed at two resolutions, and the two agree within
$8.5\times10^{-19}$ of the scale. The generator is
`test/reference_data/generate_identity_laplace2d_references.py`, and the
file header records its SHA-256 and the Volumential commit that supplied the
table geometry.

For orders 3 and 5 the same integrators were also run on every entry of the
full tables (2,673 and 20,625 entries per kernel), with the two resolutions
again agreeing within $1.1\times10^{-18}$ of the scale. Those whole-table
values are not in the repository. The
{download}`accuracy results <identity-laplace2d-accuracy.csv>` list the
comparisons made against them.

## Accuracy

Identity tables at the default settings and Duffy at its default 2D orders
(angular 20, radial 61), on the reference entries:

| Order | Identity `Laplace` | Identity `Laplace-Dx` | Identity `Laplace-Dy` | Duffy `Laplace` | Duffy `Laplace-Dx` | Duffy `Laplace-Dy` |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3.3e-15 | 5.1e-15 | 4.5e-15 | 2.0e-11 | 7.8e-10 | 6.5e-10 |
| 5 | 6.5e-15 | 1.3e-14 | 8.1e-15 | 3.3e-08 | 3.6e-06 | 3.6e-06 |
| 8 | 1.1e-15 | 6.5e-15 | 7.8e-15 | 1.2e-06 | 3.7e-04 | 4.3e-04 |
| 12 | 7.6e-15 | 1.9e-14 | 2.4e-14 | not measured | not measured | not measured |
| 16 | 2.1e-14 | 2.7e-14 | 1.3e-13 | not measured | not measured | not measured |

On every entry of the full tables:

| Order | Kernel | Identity | Duffy 20/61 | Duffy 48/151 |
|---:|---|---:|---:|---:|
| 3 | `Laplace` | 5.3e-15 | 1.4e-11 | 4.9e-15 |
| 3 | `Laplace-Dx` | 1.2e-14 | 5.7e-10 | 7.2e-15 |
| 3 | `Laplace-Dy` | 8.1e-15 | 5.7e-10 | 6.1e-15 |
| 5 | `Laplace` | 4.9e-15 | 1.5e-08 | 5.5e-15 |
| 5 | `Laplace-Dx` | 1.5e-14 | 2.1e-06 | 6.4e-13 |
| 5 | `Laplace-Dy` | 1.4e-14 | 2.1e-06 | 6.4e-13 |

At its default orders Duffy loses accuracy quickly with the order, and more
for the gradients than for the potential. At order 8 its gradient tables are
off by $4\times10^{-4}$ of the scale. Raising the orders to 48/151 brings its
potential to the identity's level at orders 3 and 5, and its gradients to
$6.4\times10^{-13}$ at order 5. The identity tables stay within
$1.3\times10^{-13}$ of the scale at every order measured, the largest on one
`Laplace-Dy` entry at order 16 that lies on a strip row. The test suite
asserts $10^{-12}$ for identity rows and tables against these references.

### Agreement with Duffy

The difference between the two tables, entry by entry, over the Duffy
table's largest entry, on the stored entries:

| Order | `Laplace`, Duffy 20/61 | `Laplace-Dx`, Duffy 20/61 | `Laplace-Dy`, Duffy 20/61 | Largest, Duffy 48/151 |
|---:|---:|---:|---:|---:|
| 1 | 6.9e-15 | 2.7e-14 | 2.7e-14 | 8.6e-15 |
| 2 | 5.4e-13 | 4.5e-11 | 4.5e-11 | 5.8e-15 |
| 3 | 1.4e-11 | 5.7e-10 | 5.7e-10 | 1.2e-14 |
| 4 | 6.1e-10 | 1.4e-07 | 1.4e-07 | not measured |
| 5 | 1.5e-08 | 2.1e-06 | 2.1e-06 | not measured |
| 6 | 1.8e-07 | 5.4e-06 | 5.4e-06 | not measured |
| 8 | 1.2e-06 | 1.6e-04 | 1.6e-04 | not measured |

At orders 1 to 4 the comparison was repeated on every entry of the full
tables (33 to 8,448 entries per kernel), each read through the table's own
symmetry reconstruction, and gave the same maxima. At orders 2 and 3 the
difference with Duffy 20/61 equals Duffy's own change from 20/61 to 48/151
to two digits, and against 48/151 the identity agrees to
$1.2\times10^{-14}$ at orders 1 to 3. The default test
suite compares whole tables at orders 1 to 3 for the potential and 2 and 3
for the gradients, with bars of about ten times these differences.

### The small-order cap

The identity route is admitted where its growth indicator is at most
$\tau = \min(\tau_{\max}, \tau_0)$. Without the cap, $\tau_0$ is 24,743 at
order 3, 7,296 at order 5, 1,840 at order 8, 681 at order 12 and 328 at order
16, so the default cap $\tau_{\max} = 100$, shared with 3D, binds at every
order up to 16. On every entry of the full tables, the largest error over the
three kernels:

| Cap | Order 3 | Order 5 |
|---:|---:|---:|
| 10 | 2.2e-15 | 2.9e-15 |
| 30 | 3.9e-15 | 4.4e-15 |
| 100 | 1.2e-14 | 1.5e-14 |
| 300 | 5.8e-14 | 6.1e-14 |
| none | 1.1e-13 | 1.1e-12 |

The default keeps every stored entry within $1.5\times10^{-14}$ of the scale
at orders 3 and 5, and every reference entry within $1.3\times10^{-13}$ up to
order 16.

## Build time and memory

| Kernel | Order | Stored entries | Rows (V / S0 / S1 / T) | Identity, first call (s) | Identity, warm (s) | Identity peak RSS (MiB) | Duffy 20/61, first call (s) | Duffy 20/61, second call (s) | Duffy peak RSS (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `Laplace` | 3 | 357 | 56 / 7 / 0 / 0 | 0.038 | 0.0080 | 179 | 0.11 | 0.0083 | 293 |
| `Laplace` | 5 | 2,641 | 87 / 69 / 19 / 0 | 0.043 | 0.012 | 178 | 0.12 | 0.013 | 294 |
| `Laplace` | 8 | 17,008 | 118 / 260 / 70 / 0 | 0.071 | 0.020 | 181 | 0.17 | 0.052 | 297 |
| `Laplace` | 12 | 85,788 | 220 / 622 / 166 / 0 | 0.18 | 0.042 | 190 | 1.63 | 0.11 | 653 |
| `Laplace` | 16 | 270,784 | 354 / 1,143 / 295 / 0 | 0.47 | 0.074 | 218 | 2.40 | 0.39 | 667 |
| `Laplace-Dx` | 3 | 682 | 81 / 8 / 1 / 0 | 0.040 | 0.0083 | 179 | 0.11 | 0.0088 | 294 |
| `Laplace-Dx` | 5 | 5,194 | 133 / 79 / 38 / 0 | 0.053 | 0.013 | 180 | 0.13 | 0.017 | 295 |
| `Laplace-Dx` | 8 | 33,792 | 162 / 283 / 195 / 0 | 0.062 | 0.023 | 186 | 0.18 | 0.070 | 299 |
| `Laplace-Dx` | 12 | 171,072 | 286 / 670 / 484 / 0 | 0.12 | 0.052 | 210 | 1.69 | 0.26 | 670 |
| `Laplace-Dx` | 16 | 540,672 | 442 / 1,231 / 887 / 0 | 0.26 | 0.12 | 280 | 2.23 | 0.59 | 726 |

`Laplace-Dy` has the same entries and routes as `Laplace-Dx`, and similar
times. Every order from 1 to 16 is in the
{download}`timing results <identity-laplace2d-timings.csv>`, with the raw
series. Warm, the identity build was about as fast as Duffy's second call up
to order 5 (both near 10 ms, mostly fixed costs) and about five times faster
at order 16. Warm, both builds took under 0.6 s at every order; Duffy's
first call took 1.5 to 2.4 s from order 10 up, with a warm compile cache. The
difference that matters in 2D is accuracy, above, and that the identity runs
no OpenCL. Duffy at 48/151 took 0.019 to 0.023 s at order 3 and 0.047 to
0.052 s at order 5 (second calls).

Each identity row is a fresh process making five calls: the first call, then
the median of the other four. Each Duffy row is a fresh process making two
calls. The identity's first call includes one-time costs, among them
Volumential's enumeration of the stored entries, which the table class caches
per process; a Duffy build performs the same enumeration. From
order 10 up, the Duffy process's first call took about 1.5 s longer and its
memory doubled; this was not investigated. The identity build needs no
OpenCL runtime, and its peak memory stayed below 300 MiB at every order.

The routes split as the design note describes. Targets near the box take the
identity (V) and the others a strip (S0, S1). No row of the List 1 gallery
was far enough for tensor Gauss (T) to be cheaper, and with the default caps
no row was refused at any order from 1 to 16.

## Environment

All runs used one host of the Zen 5 EPYC CPU class (AVX-512, hardware FMA),
with OpenMP, OpenBLAS and PoCL each capped at 4 threads. The Duffy builds ran
on the PoCL 7.0 CPU device (LLVM 19.1.7), selected explicitly with no GPU
visible to the process, and every one recorded `batched` routing. The
identity builder runs no OpenCL. The compile caches (the PoCL kernel cache
and `XDG_CACHE_HOME`) persisted across all runs and were not cleared, so the
Duffy first calls ran with a warm cache. A first call with a cold cache adds
code generation and compilation, which was not measured. Python was 3.12.14,
NumPy 2.4.3 and SciPy 1.17.1, from `uv sync --frozen` of the lock. The
measured library code is this change's table builder on base `540944a`; later
commits of the change touched only the certificate's gradient scale, which no
measured value depends on, documentation and tests. Each time is the wall time of one `build_identity_table` call or
one `build_table` call, measured with `time.perf_counter()`.

To reproduce one row through the public API:

```python
import time

from volumential.tables.identity import build_identity_table

for _ in range(5):
    t0 = time.perf_counter()
    table, certificate = build_identity_table(2, "Laplace-Dx", 16)
    print(time.perf_counter() - t0, dict(certificate.rows_by_route))
```
