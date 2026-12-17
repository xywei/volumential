# Identity-built 3D Laplace tables against Duffy

This study compares two builders of the 3D Laplace near-field table on the
unit source box: {func}`~volumential.tables.identity.layout.build_identity_table`
({doc}`../design-notes/identity-tables`) and the default target-grouped
batched Duffy build ({doc}`../user-guide/table-build-routing`). Both fill the
same stored entries, one representative per symmetry orbit, whose counts are
listed below. Errors are the largest absolute difference over an order's
table scale, the largest magnitude among that order's reference entries.

## References

`test/reference_data/identity_laplace3d_references.csv` holds 583 entries at
orders 3, 5, 8, 12 and 16. Per order, each of the ten 2:1 orbit classes
contributes the targets nearest the box, the target with the largest identity
growth, a seeded random target, and three modes per target; odd orders add
coarser targets lying in a face plane. The entries are computed in 80-bit
extended precision by methods that share nothing with either builder. An
interior target uses a cone decomposition with the target as apex, exact in
the radial variable, with face panels graded toward the target's foot. An
exterior target uses an octree of tensor Gauss leaves, each at least one of
its widths from the target. Every entry is computed at two resolutions, and
the two agree within $5.3\times10^{-19}$ of the table scale. The generator is
`test/reference_data/generate_identity_laplace3d_references.py`, and the file
header records its SHA-256 and the Volumential commit that supplied the table
geometry.

For orders 3 and 5 the same integrators were also run on every stored entry:
2,510 and 48,230 entries, again agreeing to $5.3\times10^{-19}$ and
$3.2\times10^{-19}$ between resolutions. Those whole-table values are not in
the repository, but the {download}`accuracy results <identity-laplace3d-accuracy.csv>`
list the comparisons made against them.

## Accuracy

| Order | Identity, reference entries | Identity, every stored entry | Duffy 20/61, reference entries | Duffy 20/61, every stored entry | Duffy 48/121, every stored entry |
|---:|---:|---:|---:|---:|---:|
| 3 | 4.6e-15 | 2.1e-14 | 2.1e-10 | 2.1e-10 | 9.8e-13 |
| 5 | 1.4e-14 | 6.6e-14 | 1.8e-07 | 1.8e-07 | 1.6e-12 |
| 8 | 1.4e-14 | not measured | 3.6e-06 | not measured | not measured |
| 12 | 1.7e-14 | not measured | not measured | not measured | not measured |
| 16 | 1.1e-13 | not measured | not measured | not measured | not measured |

Duffy at its default 3D orders (angular 20, radial 61) loses accuracy with
the order. Its largest errors are on the self case and on the finer case
with one far axis. Raising the orders to 48/121 brings it to about $10^{-12}$
at orders 3 and 5, at 7 to 8 times the build time. The identity
table stays within $1.1\times10^{-13}$ of the scale at every order measured.
The test suite asserts $10^{-12}$ for the identity rows and tables against
these references.

### Agreement with Duffy

The difference between the two tables, entry by entry, over the Duffy
table's largest entry:

| Order | Duffy 20/61, stored entries | Duffy 48/121, stored entries |
|---:|---:|---:|
| 1 | 3.4e-13 | not measured |
| 2 | 1.0e-12 | not measured |
| 3 | 2.1e-10 | 9.8e-13 |
| 4 | 6.8e-09 | 1.4e-12 |
| 5 | 1.8e-07 | 1.6e-12 |
| 6 | 1.6e-06 | not measured |
| 8 | 4.3e-06 | not measured |

At orders 1 to 4 the comparison was repeated on every entry of the full
table (139 to 569,344 entries), each read through the table's own symmetry
reconstruction, and gave the same maxima. The difference tracks Duffy's
error against the references above, and it shrinks when Duffy's orders are
raised. The default test suite compares whole tables at orders 1 to 3 with
bars of $10^{-11}$, $10^{-11}$ and $10^{-9}$.

### The small-order cap

The identity route is admitted where its growth indicator is at most
$\tau = \min(\tau_{\max}, \tau_0)$. Without a cap, $\tau_0$ is 4,820 at order
3 and 756 at order 5. The cap was chosen by a rule fixed before the
measurement: the largest of 30, 100 and 300 that keeps every stored entry
within $10^{-13}$ of the scale at orders 3 and 5.

| Cap | Order 3, every stored entry | Order 5, every stored entry |
|---:|---:|---:|
| 10 | 2.8e-15 | 3.6e-15 |
| 30 | 4.0e-15 | 1.4e-14 |
| 100 | 2.1e-14 | 6.6e-14 |
| 300 | 4.9e-14 | 2.6e-13 |
| none | 6.1e-13 | 6.7e-13 |

The rule gives 100, the default of `route_threshold_cap`. The cap binds up to
order 8 ($\tau_0 = 105$) and not from order 10 on ($\tau_0 = 50$, 27, 16 and
10 at orders 10, 12, 14 and 16), so it costs nothing at high order.

## Build time and memory

| Order | Stored entries | Rows (V / S / T) | Identity, first call (s) | Identity, warm (s) | Identity peak RSS (MiB) | Duffy 20/61, first call (s) | Duffy 20/61, second call (s) | Duffy peak RSS (MiB) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 10 / 0 / 0 | 0.032 | 0.015 | 178 | 0.069 | 0.016 | 346 |
| 2 | 256 | 69 / 0 / 5 | 0.035 | 0.017 | 176 | 0.25 | 0.17 | 348 |
| 3 | 2,510 | 195 / 58 / 13 | 0.049 | 0.028 | 177 | 0.82 | 0.76 | 348 |
| 4 | 12,936 | 313 / 323 / 0 | 0.096 | 0.062 | 179 | 2.49 | 2.40 | 349 |
| 5 | 48,230 | 439 / 810 / 1 | 0.19 | 0.12 | 185 | 8.10 | 7.04 | 702 |
| 6 | 140,496 | 570 / 1,590 / 0 | 0.37 | 0.19 | 197 | 16.8 | 15.6 | 715 |
| 8 | 776,096 | 935 / 4,185 / 0 | 1.35 | 0.50 | 281 | 68.6 | 66.3 | 786 |
| 10 | 2,937,200 | 1,575 / 8,425 / 0 | 4.47 | 1.21 | 547 | not measured | not measured | not measured |
| 12 | 8,732,616 | 2,393 / 14,616 / 271 | 12.3 | 2.89 | 1,155 | not measured | not measured | not measured |
| 14 | 21,962,976 | 3,438 / 23,157 / 845 | 30.2 | 6.16 | 2,605 | not measured | not measured | not measured |
| 16 | 48,854,656 | 4,961 / 31,734 / 4,265 | 65.0 | 12.2 | 5,498 | not measured | not measured | not measured |

Warm, the identity build was 27 times faster than Duffy at its default orders
at order 3, 61 times at order 5 and 132 times at order 8. Duffy at 48/121
took 6.2, 19.6 and 57.6 s at orders 3, 4 and 5 (one call each). Duffy was
not run above order 8, and its times there are not estimated here.

Each identity row is a fresh process making five calls: the first call, then
the median of the other four, with the raw series in the
{download}`timing results <identity-laplace3d-timings.csv>`. Each Duffy row
is a fresh process making two calls at 20/61, or one at 48/121. At order 10
and above, most of the gap between the identity's first and warm calls is
Volumential's enumeration of the stored entries, which the table class caches
per process: 52.6 of the 64.9 s of a first call at order 16, measured in a
separate run. A Duffy build performs the same
enumeration. The identity build's peak memory grows with that enumeration
and the entry arrays: 5.4 GiB at order 16. The Duffy process also holds the
OpenCL runtime.

The routes split as the design note describes. Near targets take the identity
(V), most rows take a slab (S), and far targets of the larger cases take
tensor Gauss (T). With the default caps no row was refused at any order from 1
to 16.

## Environment

All runs used one host of the Zen 5 EPYC CPU class (AVX-512, hardware FMA),
with OpenMP, OpenBLAS and PoCL each capped at 4 threads. The Duffy builds ran
on the PoCL 7.0 CPU device (LLVM 19.1.7, device type `CPU`), selected
explicitly with no GPU visible to the process, and every one recorded
`batched` routing. The identity builder runs no OpenCL. The compile caches
(the PoCL kernel cache and `XDG_CACHE_HOME`) persisted across all runs and
were not cleared. Earlier runs in the same environment had built Duffy
tables, so the Duffy first calls ran with a warm cache, at least for the
kernels those builds share; first and second calls differ by at most 2.3 s at
every order. A first call with a cold cache adds code generation and
compilation, which was not measured. Python was 3.13.14,
NumPy 2.4.3 and SciPy 1.17.1, from `uv sync --frozen` of the lock. The
measured library code is Volumential commit
`55df80b5896a2a407117d1fd74a4fc24b5d90fbb` of this change, on base
`82b7c3f9963dfff9c98649fe5b5b9a0cf9882836`; later commits of the change alter
tests, documentation and one docstring and error message, no computation.
Each time is the wall time of one `build_identity_table` call or one
`build_table` call, measured with `time.perf_counter()`.

To reproduce one row through the public API:

```python
import time

from volumential.tables.identity import build_identity_table

for _ in range(5):
    t0 = time.perf_counter()
    table, certificate = build_identity_table(3, "Laplace", 8)
    print(time.perf_counter() - t0, dict(certificate.rows_by_route))
```
