# Attained order of the identity tables

The identity builder ({doc}`../design-notes/identity-tables`) plans every
row within a node budget, $8q + 32$ Gauss nodes per row axis and $32q$ per
semi-analytic face, and plans again with up to `node_ceiling` nodes (2,048
by default) only the rows with no route within it. Earlier releases refused
those rows. This study measures, for every supported `(dim, kernel_type)`
pair, how far in order the tables go with that rule: whether every row of
every case has a route, how accurate the hardest rows are against
high-precision references, and what a whole table costs in time and memory.
It covers orders 1 to 24 in 3D and 1 to 32 in 2D, with `max_q_order` and
the 3D gradients' order limit lifted for the measurement only. The default
`max_q_order` stays 16.

The 3D gradient tables are supported up to order 14 as a result
({data}`~volumential.tables.identity.layout.IDENTITY_ORDER_LIMITS`): the
highest order up to which every order has a route for every row and
hardest rows within $5\times10^{-12}$ of the table scale. The other pairs
have the same supported range as before, orders 1 to 16. The rest of this
page is the evidence for that limit and for what lies beyond the supported
range.

## Routability

Every row of every case was planned with the default settings: the 139 2:1
cases of a 3D table and the 33 of a 2D table, $139 q^3$ and $33 q^2$ rows per
order. **No row of any pair is left without a route at any order measured**,
1 to 24 in 3D and 1 to 32 in 2D. The rows that need more nodes than the
budget are rows of 2:1 targets just outside the source box: at the first
order where they occur, one next to each corner (at
$1.35/q^2$ outside it on every axis, in the box's reference frame
$[-1, 1]^3$), and at higher orders also targets along its edges (384 of the
392 rows at order 16 for the gradients):

| Pair | First order with rows beyond the budget | Rows beyond the budget (of all cases) | Largest node count, row axis / face |
|---|---:|---|---|
| 3D `Laplace-Dx`, `-Dy`, `-Dz` | 14 | 8 at 14 and 15, 392 at 16, 8,216 at 18, 10,088 at 20, 14,408 at 24 | 152 / 135 at 14, 183 / 172 at 16, 248 / 250 at 20, 296 / 329 at 24 |
| 3D `Laplace` | 20 | 8 at 20 to 22, 560 at 23, 584 at 24 | 214 / 183 at 20, 270 / 254 at 24 |
| 3D `Biharmonic` | 18 | 8 at 18 to 20, 512 at 21, 14,408 at 24 | 193 / 157 at 18, 296 / 272 at 24 |
| 2D `Laplace`, `Laplace-Dx`, `Laplace-Dy`, `Biharmonic` | none up to 32 | 0 | 166 row nodes at order 32 (budget 288) |

The three gradient components plan alike: the same counts of rows beyond the
budget and the same largest node counts at every order from 13 to 24. A
face count of the rows within the budget, measured on 5,000 rows per order
(the rows of most nodes, those nearest the box and seeded random ones), is
at most 306 at order 24, below the 329 of the rows beyond it. The default
ceiling, 2,048, is the smallest power of two at least four times the
largest count measured; no row comes near it.

The threshold of the identity route falls with the order. The cap
`route_threshold_cap = 100` binds at orders up to 8 for the 3D gradients and
the 3D Laplace potential, up to 9 for the 3D biharmonic, up to 25 for the 2D
Laplace tables and at every order up to 32 for the 2D biharmonic. The 3D
gradients' threshold reaches its floor, 1, at order 22.

## Accuracy

The largest error over the table scale (the certificate's `table_scale`) of
the hardest rows at each order: for each route of the plan (V, S0 to S2, T)
and each of the two tiers (within the budget, beyond it), the 3 rows of
largest identity growth and the 3 nearest the box, and the 3 rows beyond the
budget with the most Gauss nodes; 18 to 64 targets per order. For the 3D
gradients every mode of every selected row is compared, for all three
components, from the plans of all three components; for the scalar tables
six modes per row (the nodes nearest to and farthest from the target, and
four seeded ones). The references come from the integrators of the
repository's reference generators (`test/reference_data/`), in 80-bit
extended precision, each at two resolutions that agree within
$3\times10^{-18}$ of the table scale. They are not stored in the repository, except
those of the extended reference file below. The selection is a sample, not
a bound over whole tables: it takes the hardest rows by their route
statistics, and a row elsewhere can be worse (see below).

The worst row over the table scale, per order, from the hardest rows of
each order (for the 2D and 3D gradients, the worst of the components):

| Order | 3D gradients | 3D `Laplace` | 3D `Biharmonic` | 2D `Laplace` | 2D gradients | 2D `Biharmonic` |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 3.2e-12 | | | | | |
| 14 | 2.7e-12 | | | | | |
| 15 | 5.5e-12 | | | | | |
| 16 | 1.0e-11 | | | | | |
| 17 | 6.8e-12 | 7.5e-14 | 9.4e-15 | 1.3e-14 | 1.8e-14 | 4.1e-15 |
| 18 | 4.5e-12 | 8.4e-14 | 2.2e-14 | 2.4e-15 | 3.2e-15 | 5.1e-15 |
| 19 | 8.7e-12 | 1.0e-13 | 8.3e-15 | 2.3e-15 | 1.2e-14 | 1.9e-15 |
| 20 | 8.3e-12 | 9.4e-14 | 1.3e-14 | 1.8e-14 | 1.8e-14 | 4.6e-15 |
| 21 | 1.0e-11 | 6.6e-14 | 3.0e-14 | 3.5e-15 | 8.7e-15 | 8.4e-15 |
| 22 | 1.4e-11 | 1.1e-13 | 2.9e-14 | 1.3e-14 | 1.4e-14 | 1.3e-14 |
| 23 | 3.5e-11 | 1.0e-13 | 1.7e-14 | 1.2e-14 | 1.4e-14 | 4.0e-15 |
| 24 | 1.8e-11 | 2.6e-13 | 5.9e-14 | 8.5e-15 | 1.5e-14 | 6.6e-15 |
| 25 | | | | 4.0e-15 | 1.2e-14 | 6.3e-15 |
| 26 | | | | 1.2e-14 | 1.6e-14 | 8.7e-15 |
| 27 | | | | 5.0e-15 | 1.3e-14 | 7.3e-15 |
| 28 | | | | 2.4e-14 | 3.4e-14 | 1.0e-14 |
| 29 | | | | 1.0e-14 | 3.3e-14 | 1.8e-14 |
| 30 | | | | 2.1e-14 | 4.9e-14 | 1.3e-14 |
| 31 | | | | 1.1e-14 | 2.2e-14 | 7.2e-15 |
| 32 | | | | 1.5e-14 | 5.8e-14 | 1.3e-14 |

Every 3D gradient order from 21 to 24 had its worst row on an S0 or S1 slab
row next to the box. Every 3D and 2D potential and biharmonic order is
within the bar of $10^{-12}$ of the table scale on the rows measured, but
the selection above can miss the worst row by a factor of a few: a second,
independent check with its own extended-precision references, on a wider
selection that adds the identity (V) rows whose growth is next to the
threshold and the targets nearest the box in every case, found
$3.5\times10^{-13}$ for the 3D `Laplace` table at order 20 (on a V row next
to the threshold, against $9.4\times10^{-14}$ in the table above),
$1.3\times10^{-13}$ for it at order 16, and $1.1\times10^{-13}$ for the 2D
`Laplace-Dx` table at order 32 (against $5.8\times10^{-14}$). For the 3D
gradients the same check found $2.7\times10^{-12}$ at order 14 over the six
targets nearest the box in every case, as above, and $5.5\times10^{-12}$ at
order 15.

The bars are those of the test suites: $5\times10^{-12}$ of the table scale
for the 3D gradients and $10^{-12}$ for the other tables. Orders up to 12
for the 3D gradients and up to 16 for the other pairs are in the pages of
each pair ({doc}`identity-laplace3d-gradient`, {doc}`identity-laplace3d`,
{doc}`identity-laplace2d`, {doc}`identity-biharmonic`); every rule there
for a row within the budget is unchanged, bit for bit.

`test/reference_data/identity_laplace3d_gradient_references_extended.csv`
holds the 3D gradient references at orders 13 and 14 (314 entries, chosen
as in the base file) and every mode of the rows at two points just outside
a corner of the box, $-10^{-3}(1, 1, 1)$ and $-10^{-4}(1, 1, 1)$, at order
3, rows that need more nodes than the budget when the route threshold is
capped at 1. Its two resolutions agree within $2.5\times10^{-18}$ of each
component's scale. The full-accuracy tests compare the rows at orders 13
and 14 with it, and the default tests the rows next to the corner.

(identity-attained-order-limits)=
## Which limit binds

**The 3D gradients above order 14: the derivative route's rounding.** At
order 15 the worst row is $5.5\times10^{-12}$ of the table scale, and at
order 16 it is $1.0\times10^{-11}$, on two kinds of row: identity rows whose
growth is near the threshold, and slab rows next to a corner of the box
that use more nodes than the budget. Neither the Gauss rules nor the
potential's own rows are the cause: computing every Gauss rule in
double-double arithmetic moves the worst by at most 2.7%, and the potential
`Laplace` at the same targets is within $1.4\times10^{-13}$ of its scale at
orders 15, 16, 18 and 20. The gradient differentiates the rounding of the rows it is
made from; past order 14 that rounding exceeds the bar at every order
measured but 18 ($4.5\times10^{-12}$ there), and from order 21 the worst
row is above $10^{-11}$. A smaller threshold
than a quarter of the potential's was measured as well (an eighth and a
sixteenth at orders 13 to 20): it lowers the worst at orders 13 to 17 and
19 (to $2.8\times10^{-12}$ at 15 and $2.9\times10^{-12}$ at 16) but not
below the bar at 17, 19 and 20, and it raises it at 18 and 20, so the
builder keeps the quarter at every order.

**The other 3D and 2D tables: memory and time of whole tables.** Their rows
stay within $10^{-12}$ of the table scale at every order measured (table
above), so above order 16 what stops them is the cost of a whole table, not
accuracy or routability. The default `max_q_order` is not changed by this
release.

**Memory of the enumeration, before this change.** A whole 3D gradient
table enumerated its stored entries over all $139 q^6$ table entries: 16
bytes per entry were kept (a canonical id and a scale) and more were held
while it ran. At order 11 that took 5.0 GiB, and the whole build 5.5 GiB;
at order 12 the enumeration alone passed 8 GiB, the limit of these
measurements, and was stopped. The 3D Laplace and biharmonic tables
enumerated their stored entries only, by a Python loop that was most of a
first call (264 of 312 s at order 16), and the build then held several
whole-table index arrays per stored entry: 4.6 GiB at order 16 and 6.6 GiB
at order 17, about 98 bytes per stored entry. The closed-form enumeration
and the per-case build remove all three; see
{ref}`identity-attained-order-memory` for the same rows after it.

## Build time and memory

Whole tables with the enumeration of the previous release (the same rows
with the closed-form enumeration are in
{ref}`identity-attained-order-memory`), each in a fresh process limited to
8 GiB and 4 threads: the enumeration of the stored entries first (which the table class caches per
process), then a first and a second build. "First call" is the enumeration
plus the first build, as a first call in a session pays both; "warm" is the
second build.

| Pair | Order | Stored entries | Rows (V / S / T) | First call (s) | of which enumeration (s) | Warm (s) | Peak RSS (MiB) |
|---|---:|---:|---|---:|---:|---:|---:|
| 3D `Laplace-Dx` | 8 | 2,294,272 | 1,133 / 7,059 / 0 | 5.7 | 1.4 | 4.25 | 975 |
| 3D `Laplace-Dx` | 11 | 15,475,696 | 2,174 / 19,090 / 32 | 30.1 | 13.5 | 16.6 | 5,604 |
| 3D `Laplace-Dx` | 12 | not built: the enumeration passed 8 GiB after 31 s | | | | | |
| 3D `Laplace` | 16 | 48,854,656 | 4,961 / 31,734 / 4,265 | 312 | 264 | 47.7 | 4,742 |
| 3D `Laplace` | 17 | 70,290,490 | 5,896 / 35,774 / 7,460 | 468 | 399 | 68.9 | 6,784 |
| 3D `Biharmonic` | 16 | 48,854,656 | 4,961 / 31,734 / 4,265 | 339 | 276 | 59.2 | 4,740 |
| 2D `Laplace` | 32 | 4,327,168 | 1,173 / 4,654 / 1,341 | 22.9 | 20.6 | 2.17 | 589 |
| 2D `Laplace-Dx` | 32 | 8,650,752 | 1,317 / 7,128 / 1,795 | 10.2 | 6.5 | 3.46 | 1,516 |
| 2D `Biharmonic` | 32 | 4,327,168 | 1,206 / 4,621 / 1,341 | 22.2 | 19.8 | 2.33 | 593 |

No row of these tables needed more nodes than the budget. The order-8
gradient table took the same time as in {doc}`identity-laplace3d-gradient`
on the same host class (5.6 s and 4.2 s there), where Duffy quadrature at
its default orders took 466 s for the first call and 463 s for the second.
Measured here on the same host class and thread count, in one process
that built, in turn, `Laplace-Dx` at order 2, at order 3, `Laplace` at
order 3 and `Laplace-Dx` at order 4, each by Duffy quadrature first and then
by the identity, a first call of the identity and of Duffy at its default
orders 20/61 took 0.23 s against 8.3 s for `Laplace-Dx` at order 3
(65.7 s with Duffy at 48/151, the settings it needs to agree with the
identity to $10^{-12}$) and 0.54 s against 23.0 s at order 4; for
`Laplace` at order 3, 0.11 s against 5.4 s (39.6 s at 48/151). The first
Duffy build of a process also generates and compiles its OpenCL kernels.
At orders 3 and 4 that is a small part of a call: repeated in a second
check, a second Duffy call took 7.2 s and 21.8 s for `Laplace-Dx` at
orders 3 and 4, and 4.4 s for `Laplace` at order 3. At order 2, the first build of the
process, it is most of it: for `Laplace-Dx` there the identity took
0.084 s against 4.1 s for Duffy's first call, and Duffy's second call took
1.7 s. The identity builder is host code without OpenCL. Over the Duffy
table's largest stored entry the two agree within $9.6\times10^{-13}$ (`Laplace-Dx`) and
$8.2\times10^{-13}$ (`Laplace`) at order 3 with Duffy at 48/151, on every
stored entry, and at order 2 within $9.1\times10^{-11}$ on every entry of
the full table read through the symmetry reconstruction, which is Duffy's
error at 20/61 ({doc}`identity-laplace3d-gradient`). Built with the route
threshold capped at 1 and a quadrature tolerance of $10^{-60}$, so that 61
to 260 rows per table take more nodes than the budget, the same tables
agree with Duffy as closely as the default ones ($9.6\times10^{-13}$ for
`Laplace-Dx` at order 3 with Duffy at 48/151).

Above the orders whose whole tables fit, the planning and evaluation of
rows were timed alone, on 4,000 seeded rows of all cases with one route
setup, as a build does them, and scaled to the rows a whole table needs
($16 q^3$ for a 3D gradient, $10 q^3$ for a 3D potential). At the two orders
where whole tables were also built, the estimate was 1.8 times the measured
plan and rows time (28.9 s against 16.1 s for `Laplace-Dx` at order 11,
119 s against 67 s for `Laplace` at 17); divided by that factor:

| Pair | Order | Plan and rows of a whole table, estimated (s) |
|---|---:|---:|
| 3D `Laplace-Dx` | 12 | 28 |
| 3D `Laplace-Dx` | 14 | 55 |
| 3D `Laplace-Dx` | 16 | 114 |
| 3D `Laplace` | 20 | 167 |
| 3D `Laplace` | 24 | 401 |
| 3D `Biharmonic` | 20 | 193 |
| 3D `Biharmonic` | 24 | 558 |

These exclude the enumeration of the stored entries, which grew as $q^6$
with the previous release's loop (264 s at order 16 and 399 s at 17 for
the 3D Laplace table) and takes 5.9 s and 8.4 s with the closed form
({ref}`identity-attained-order-memory`). The rows alone stay under ten
minutes up to order 24.

(identity-attained-order-memory)=
## Memory and time with the closed-form enumeration

The stored representatives of every table are now listed from the symmetry
group in closed form, case by case, and the build groups them by row
without whole-table index arrays
({doc}`../design-notes/orbit-canonicalization`,
{doc}`../design-notes/identity-tables`). Table values are unchanged: every
stored id and value of the tables compared below is bitwise equal before
and after. Both columns were measured for this page, each row in a fresh
process limited to 8 GiB and 4 threads on one host of the Haswell Xeon class;
"before" is the code of the previous release. "Enumeration" is the listing
of the stored ids alone, in its own process; "first call" is a first build
in a fresh process, enumeration included; "warm" is a second build in the
same process.

| Pair | Order | Stored entries | Enumeration (s), before / after | Its peak (MiB), before / after | First call (s), before / after | Its peak (MiB), before / after | Warm (s), before / after |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3D `Laplace-Dx` | 8 | 2,294,272 | 1.21 / 0.27 | 910 / 238 | 5.45 / 4.20 | 932 / 252 | 4.21 / 3.80 |
| 3D `Laplace-Dx` | 9 | 4,655,136 | 2.55 / 0.51 | 1,641 / 281 | 9.15 / 6.71 | 1,721 / 304 | 6.62 / 6.10 |
| 3D `Laplace-Dx` | 10 | 8,728,750 | 5.22 / 0.96 | 2,954 / 403 | 15.4 / 11.3 | 3,145 / 390 | 10.1 / 10.1 |
| 3D `Laplace-Dx` | 11 | 15,475,696 | 11.0 / 1.80 | 5,092 / 488 | 26.5 / 17.5 | 5,512 / 528 | 15.9 / 15.4 |
| 3D `Laplace-Dx` | 12 | 26,026,272 | stopped at 8 GiB / 3.14 | > 8,192 / 674 | stopped at 8 GiB / 26.5 | > 8,192 / 738 | – / 22.9 |
| 3D `Laplace-Dx` | 13 | 42,099,136 | – / 5.36 | – / 884 | – / 38.2 | – / 1,059 | – / 33.0 |
| 3D `Laplace-Dx` | 14 | 65,571,310 | – / 8.21 | – / 1,302 | – / 56.3 | – / 1,574 | – / 48.0 |
| 3D `Laplace-Dy` | 14 | 65,571,310 | – / 8.29 | – / 1,347 | – / 55.2 | – / 1,578 | – / 46.6 |
| 3D `Laplace-Dz` | 14 | 65,571,310 | – / 8.24 | – / 1,400 | – / 60.6 | – / 1,585 | – / 49.2 |
| 3D `Laplace` | 14 | 21,962,976 | 104 / 2.50 | 869 / 722 | 129 / 25.5 | 2,224 / 845 | 23.3 / 22.6 |
| 3D `Laplace` | 16 | 48,854,656 | 228 / 5.85 | 1,704 / 1,232 | 280 / 48.7 | 4,731 / 1,633 | 45.3 / 41.9 |
| 3D `Laplace` | 17 | 70,290,490 | 331 / 8.39 | 2,362 / 1,703 | 399 / 65.2 | 6,710 / 2,217 | 60.6 / 56.0 |

The `-Dy` and `-Dz` tables at orders 12 and 13 took the same time and
memory as `-Dx` (26 and 38 s, 0.74 and 1.06 GiB). Read back through the
closed-form fold at every reference entry that is an entry of the table
(155 to 158 per order), the whole gradient tables agree with the
high-precision references within $1.5\times10^{-12}$, $1.0\times10^{-12}$
and $1.4\times10^{-12}$ of the table scale at orders 12, 13 and 14 (worst
of the three components; the bar is $5\times10^{-12}$), and within
$1.8\times10^{-13}$ at orders 3, 5 and 8; these ran on the Ivy Bridge host
class, where a whole table at order 14 took 66 s and 1.6 GiB. The warm builds, which
plan and evaluate the rows and pay no enumeration, are unchanged within the
host's noise; the first calls lose the enumeration's cost. Every whole
table of every supported order now fits in 8 GiB: a 3D gradient table
peaks at 1.5 GiB at its limit, order 14, 22 to 24 bytes per stored entry
over the interpreter's 0.2 GiB, and the 3D potential at 1.6 GiB at order
16, about 30 bytes per stored entry; a whole 3D biharmonic table at order
16, built once on the Ivy Bridge host class with its peak sampled every
5 s, peaked at 1.6 GiB as well (3.2 GiB before), in 64 s (310 s before). At
order 14 the full table, $139 q^6$ double-precision values, would be 8.4 GB
against 0.5 GB of stored values, so it is a full table, not the build,
that a computation must not form. The List 1 evaluator then indexed the
stored values through a map over all entries (12 bytes per entry for a
derivative table, by the code); it now reads them through the closed-form
fold ({ref}`identity-attained-order-end-to-end`).

(identity-attained-order-end-to-end)=
## End to end: register, load and one List 1 apply

A table is used through the cache and the List 1 evaluator, so this section
measures those around the build: registering a whole identity-built table
in an empty cache, loading it in a fresh process, and one List 1 apply from
the loaded table. The table is built first in the registering process, and
the build is timed apart and left out: the Register column times only the
`register_external_table` call on the built table (the payload preparation
and the cache write), and the peak beside it is the high-water mark over
that call, with the built table already in memory (builds are measured in
the table above). The List 1 payload now reads the
stored values through the closed-form fold a window of rows at a time
({doc}`../design-notes/orbit-canonicalization`), and the cache stores a
payload above 256 MiB in chunks
({doc}`../user-guide/identity-tables`). Before and after were measured for
this page on one host of the Haswell Xeon class, each row in a fresh process
limited to 8 GiB and 4 threads, on the PoCL CPU device; "before" is the code
of the previous release. Peaks are the process's high-water mark over the
phase. "List 1 alone" is
`eval_direct` of a {class}`~volumential.fmm.sumpy.FPNDSumpyExpansionWrangler`
with `pde_conforming=None` on a uniform two-level mesh of the table's order
(8 leaves), which prepares the payload, unpacks and uploads every canonical
block and evaluates; "default wrangler" is the same call with the default
PDE-conforming leaf engine, whose setup prepares the same payload and
unpacks the single blocks it compresses. The `Laplace` rows at orders 17
and 18, above that table's limit of 16, were built with the limit raised for
this measurement only.

| Pair | Order | Payload (MB) | Chunks | Register (s), before / after | Its peak (MiB), before / after | Load (s), before / after | Its peak (MiB), before / after |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3D `Laplace-Dx` | 8 | 37 | 0 | 1.3 / 0.9 | 375 / 375 | 0.3 / 0.2 | 286 / 272 |
| 3D `Laplace-Dx` | 9 | 75 | 0 | 2.1 / 1.6 | 555 / 556 | 0.5 / 0.4 | 395 / 363 |
| 3D `Laplace-Dx` | 10 | 140 | 0 | 3.5 / 3.0 | 872 / 872 | 0.8 / 0.7 | 581 / 523 |
| 3D `Laplace-Dx` | 11 | 248 | 0 | 6.6 / 5.4 | 1,344 / 1,345 | 1.4 / 1.3 | 890 / 788 |
| 3D `Laplace-Dx` | 12 | 417 | 2 | 9.5 / 8.9 | 1,990 / 1,708 | 2.4 / 2.6 | 1,351 / 1,200 |
| 3D `Laplace-Dx` | 13 | 674 | 3 | 17.8 / 17.1 | 2,974 / 2,201 | 3.7 / 4.1 | 2,108 / 1,788 |
| 3D `Laplace-Dx` | 14 | 1,049 | 4 | refused / 31.6 | – / 2,920 | refused / 6.3 | – / 2,684 |
| 3D `Laplace-Dy` | 14 | 1,049 | 4 | – / 20.4 | – / 2,919 | – / 6.4 | – / 2,684 |
| 3D `Laplace-Dz` | 14 | 1,049 | 4 | – / 20.9 | – / 2,919 | – / 6.4 | – / 2,683 |
| 3D `Laplace` | 12 | 140 | 0 | 3.8 / 2.9 | 940 / 941 | 0.8 / 0.7 | 582 / 523 |
| 3D `Laplace` | 14 | 352 | 2 | 8.3 / 7.3 | 1,913 / 1,754 | 2.0 / 2.2 | 1,175 / 1,041 |
| 3D `Laplace` | 16 | 782 | 3 | 16.0 / 16.0 | 3,765 / 2,785 | 4.3 / 4.8 | 2,412 / 2,046 |
| 3D `Laplace` | 17 | 1,125 | 5 | – / 22.2 | – / 3,608 | – / 6.8 | – / 2,864 |
| 3D `Laplace` | 18 | 1,583 | 6 | – / 37.2 | – / 4,785 | – / 9.6 | – / 3,956 |

| Pair | Order | List 1 alone (s), before / after | Its peak (MiB), before / after | Default wrangler (s), before / after | Its peak (MiB), before / after | Outputs equal |
|---|---:|---:|---:|---:|---:|---|
| 3D `Laplace-Dx` | 8 | 6.8 / 4.2 | 1,660 / 559 | 20.4 / 6.6 | 1,904 / 621 | List 1 alone: bitwise; default: bitwise |
| 3D `Laplace-Dx` | 9 | 16.6 / 7.5 | 2,871 / 686 | 19.9 / 10.6 | 2,880 / 740 | List 1 alone: bitwise; default: bitwise |
| 3D `Laplace-Dx` | 10 | 27.9 / 13.8 | 5,056 / 935 | 34.1 / 17.7 | 5,059 / 1,106 | List 1 alone: bitwise; default: bitwise |
| 3D `Laplace-Dx` | 11 | stopped at 8 GiB / 26.7 | > 8,192 / 1,542 | stopped at 8 GiB / 33.5 | > 8,192 / 1,318 | – |
| 3D `Laplace-Dx` | 12 | – / 39.5 | – / 1,986 | stopped at 8 GiB / 48.2 | > 8,192 / 1,781 | – |
| 3D `Laplace-Dx` | 13 | – / 66.7 | – / 2,918 | stopped at 8 GiB / 76.9 | > 8,192 / 2,518 | – |
| 3D `Laplace-Dx` | 14 | refused / 96.8 | – / 4,308 | refused / refused | – / – | – |
| 3D `Laplace-Dy` | 14 | – / 104 | – / 4,306 | – / refused | – / – | – |
| 3D `Laplace-Dz` | 14 | – / 113 | – / 4,305 | – / 127 | – / 3,616 | – |
| 3D `Laplace` | 12 | 12.6 / 6.3 | 1,758 / 1,177 | 23.3 / 13.5 | 1,648 / 1,273 | List 1 alone: bitwise; default: bitwise |
| 3D `Laplace` | 14 | 33.1 / 13.7 | 3,357 / 2,286 | 47.8 / 27.8 | 3,230 / 2,260 | List 1 alone: bitwise; default: bitwise |
| 3D `Laplace` | 16 | 78.9 / 33.1 | 7,052 / 4,617 | 105 / 60.1 | 6,139 / 4,331 | List 1 alone: bitwise; default: bitwise |
| 3D `Laplace` | 17 | – / 43.3 | – / 6,414 | – / 86.1 | – / 5,985 | – |
| 3D `Laplace` | 18 | – / stopped at 8 GiB | – / > 8,192 | – / refused | – / – | – |

A dash marks a row not run: the previous release cannot read a chunked
record, and its List 1 apply had already stopped at 8 GiB at order 11.
"Refused": before, the cache could not store the table; after, for the
default wrangler, its leaf engine's setup refuses the table (see below).

Where the previous release runs, every output of both applies is bitwise
the same. It stops at 8 GiB from order 11 of a gradient table, where its
maps over all $139 q^6$ entries take it past the limit, and cannot store a
gradient table at order 14, whose 1.05 GB payload is above SQLite's limit of $10^9$ bytes on
one value. Now the whole `Laplace-Dx` table registers, loads and runs List 1
inside 8 GiB at every order measured, 8 to 14, and so do the `Laplace-Dy`
and `Laplace-Dz` tables at order 14, the only order measured for them (the
default wrangler's leaf engine refuses two of the three at order 14,
below): at order 14 the payload is stored in four chunks, the load peaks at 2.6 GiB and List 1 alone at 4.2 GiB, in
97 to 113 s, most of it the payload preparation (90 to 106 s), which still
checks the compact layout and its signs at every entry of the table. For the
potential at its limit, 16, List 1 alone peaks at 4.5 GiB (6.9 GiB before)
and, beyond it, at 6.3 GiB at order 17; at order 18 it exceeds 8 GiB. The
loads of chunked payloads are within 0.5 s of the single-value loads before
(the reassembly copy and a CRC-32), and lighter.

Above the orders the previous release reaches, the List 1 blocks of a whole
gradient table at order 12 are checked against the closed-form unfold of
the stored values at every entry of every canonical block, as are those of
the potential at order 16 (`test/test_list1_reduced_payload.py`, full
tier). No test checks the values of the blocks at gradient orders 13 and
14. There the evidence is indirect: the stored values are those measured
against the high-precision references above, the order 14
payload registers in chunks and loads with its record's checksum verified
(same file, full tier), and the
evaluation is the same code that is bitwise equal to the previous release
at every order it runs.

What binds next:

- **The PDE-conforming setup at order 14.** The default wrangler refuses the
  `Laplace-Dx` and `Laplace-Dy` tables at order 14 (and the potential at
  18): its check that the modal-to-nodal matrix has the expected parity
  symmetry finds $1.1\times10^{-11}$ and $1.6\times10^{-11}$ against a
  tolerance of $10^{-11}$; `Laplace-Dz` passes. That is a tolerance of the
  leaf engine, not memory, and is unchanged here.
- **The dense blocks.** List 1 multiplies by one dense block per canonical
  case and level, $8 L O q^{2d}$ bytes for $O$ canonical cases (16 for a
  3D gradient, 10 for the potential), held on the host and on the device:
  for the two levels of this mesh, 1.9 GB at gradient order 14 and 3.9 GB
  at potential order 17, which is what takes the potential past 8 GiB at
  order 18.
- **The payload preparation's time**, which grows with the $139 q^6$ entries
  it checks.

The rows are in {download}`identity-end-to-end.csv <identity-end-to-end.csv>`.

## Gauss-Legendre rules

Rows beyond the budget use Gauss rules of more nodes than any row within
it. NumPy's `leggauss` gives every node within half a unit in the last
place at every count measured (8 to 8,192 nodes), but the relative error of
its weights next to the ends of the interval grows with the count:
$1.4\times10^{-11}$ at 128 nodes, $1.1\times10^{-10}$ at 512, $6\times10^{-8}$
at 2,048 and 0.35 at 8,192, against 40-digit rules. Up to 512 nodes the
builder keeps `leggauss` and its bits; every row within the budget, at every
order measured, uses fewer. Above 512 it computes the rule by Newton's
method on the three-term recurrence with the last step and the weights in
double-double arithmetic: nodes within 0.5 and weights within 4 units in
the last place at every count measured from 8 to 4,096 (the largest
measured, 3.6, at 600 nodes), at 0.42 s for 513
nodes, 1.7 s for 2,048 and 4.2 s for 4,096, once per count and process.

## Provenance

The {download}`results <identity-attained-order.csv>` per pair and order are
alongside this page: rows of all cases, rows beyond the budget, rows
without a route, the largest node counts, the threshold and whether its
cap or its floor binds, the planning time of all rows, and, where measured,
the number of hardest rows, their worst error with its route, and the
largest difference between the references' two resolutions, all over the
table scale. The 3D gradient components share one line per order.

## Environment

The routability census and the accuracy measurements ran on one host of the
Ivy Bridge Xeon CPU class (AVX, no hardware FMA), the builds, the timings
and the comparison with Duffy on one host of the Haswell Xeon CPU class
(AVX2, hardware FMA), each job with OpenMP, OpenBLAS and PoCL capped at 4
threads and its memory at 8 GiB. Both hosts were shared with other work, so
the times are of a loaded host. The Duffy builds ran on the PoCL CPU device,
selected explicitly with no GPU visible to the process. Python was 3.12.10
and NumPy 2.4.3. The library code measured is that of this release, with
the measurements run at a ceiling of 4,096 nodes and the gradients' order
limit lifted; neither changes a row, as no row measured needs more than 329
nodes and the order limit only refuses. A second, independent check of the
accuracy, of the agreement with Duffy and of the cost of a second Duffy call
ran later on the code of this change, on hosts of the same two classes under the
same caps.
