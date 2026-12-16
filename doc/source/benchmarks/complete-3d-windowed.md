# Complete 3D windowed near-field tables

This study covers scalar Yukawa and outgoing Helmholtz tables at
parameters 1, 8 and 16 in a unit source box. The order-three tensor
Gauss basis gives 27 source modes. ORBIT reduces the adaptive 2:1 table
to 2,510 independent entries in 266 case/target groups. Every comparison
joins values by canonical entry ID before computing maximum error.

## Independent full-kernel check

For target points outside the source box, integrate the full kernel
against each cardinal mode with tensor Gauss quadrature. Split each axis
at the target coordinate when it lies in the interval, so quadrature
nodes cluster near the closest point. For an interior target, decompose
the source box into six pyramids sharing the target as apex. For a face
point $f$ and radial parameter $t$ the substitution
$y=x+t(f-x)$ gives $r=t|f-x|$. The Jacobian is $t^2$ times the normal
distance to the face. This cancels the kernel's $1/r$ singularity.
Integrate the resulting radial and two face coordinates by Gauss rules,
splitting each face at the projected target coordinates. Reflections and
coordinate permutations allow reuse across isotropic geometries.

This method evaluates $e^{-kr}/(4\pi r)$ or $e^{ikr}/(4\pi r)$ directly.
It uses neither windowed channels nor the native Duffy rule. Increasing
the order per coordinate from 32 to 48 changed any reference entry by at
most $8.84\times10^{-15}$ across the six tables. The independent
reference at order 48 was used for the acceptance test of $10^{-12}$
maximum absolute error over the complete table.

| Kernel | Parameter × box width | Windowed max error, smooth order 28 | Windowed max error, smooth order 40 | Assembly condition at order 28 |
|---|---:|---:|---:|---:|
| Yukawa | 1 | 1.11e-16 | 3.26e-16 | 1.000 |
| Yukawa | 8 | 9.28e-17 | 6.85e-17 | 1.094 |
| Yukawa | 16 | 3.41e-14 | 2.25e-16 | 2.135 |
| Helmholtz | 1 | 1.23e-16 | 4.91e-16 | 1.002 |
| Helmholtz | 8 | 1.17e-16 | 2.18e-16 | 1.132 |
| Helmholtz | 16 | 3.56e-14 | 2.62e-16 | 1.788 |

The separable family uses window parameter 16, six normalized channels
and 16 heat nodes per graded panel. The production smooth quadrature
uses 28 points per coordinate. At the edge of the declared parameter
range the refinement to 40 points improved absolute agreement by two
orders of magnitude. If the acceptance criterion is scaled by the peak
reference magnitude, smooth order 28 reaches $1.02\times10^{-11}$ in
the worst case. Setting `smooth_quad_order=40` reduced that metric
below $6.71\times10^{-14}$ across all six tables. Every production-order table passed the channel
magnitude and conditioning checks. The largest condition number was
1.79. These checks cover the algebraic assembly; the independent
integrations test its numerical entry error.

## Build, commit and reload

The native route uses `NearFieldInteractionTableManager.get_table` with
forced recomputation and reports `batched` routing for every recorded
row. The separable route uses `assemble_windowed_parameterized_table`
with `channel_builder="separable"`, followed by `register_external_table`.
**Both times include the SQLite commit.** Every row starts a fresh Python
process and an empty output database. Each database is closed and reopened
through the manager; every ID and binary64 or complex128 entry round-trips
exactly. Reload is timed separately.

A new prefix computes all six channels, validates them and persists
them. A reused prefix checks the six existing records and reads them
from disk. Each route still builds and registers a new fixed-parameter
table. The result preserves the same storage layout: 2,510 float64 or
complex128 entries before metadata, or 20,080 bytes for Yukawa and 40,160
bytes for outgoing Helmholtz.

All six native cases and all six windowed cases passed the same absolute
entry-error gate. The native row uses the fastest observed passing
quadrature among the screened settings. These orders are empirical
settings for the measured cases.

| Kernel | Parameter × width | Native orders (angular/radial) | Native build and commit (s) | New prefix (s) | Reused prefix (s) | Native / new prefix |
|---|---:|---:|---:|---:|---:|---:|
| Yukawa | 1 | 24/61 | 46.03 | 3.10 | 2.94 | 14.8× |
| Yukawa | 8 | 24/61 | 45.25 | 3.04 | 2.89 | 14.9× |
| Yukawa | 16 | 24/61 | 45.46 | 3.07 | 2.98 | 14.8× |
| Helmholtz | 1 | 24/61 | 51.05 | 3.23 | 3.08 | 15.8× |
| Helmholtz | 8 | 32/81 | 110.52 | 3.27 | 3.14 | 33.8× |
| Helmholtz | 16 | 48/121 | 317.87 | 3.28 | 3.12 | 96.8× |

New-prefix builds were **14.8×–96.8× faster** in this CPU comparison.
Peak process RSS was **126–130 MiB** for the windowed measurements and
**385–1401 MiB** for the passing native Duffy builds. RSS includes
the OpenCL runtime for the native route. The smooth remainder dominated
the windowed total; reusing the prefix saved much less in 3D than in the
2D study.

**Decision.** Adopt the explicit separable channel option for order-three
3D scalar Yukawa and outgoing Helmholtz in the tested window. The same
option is already available for 2D. The measurements here cover CPU
construction and persistence; FMM table application was outside the study.
This study kept Duffy as the default for all callers. The separable family
is now the default wherever it applies, after the measurement in
{ref}`default-channel-builder` below.

Both computational paths used the same Zen 5 EPYC CPU class, with one
thread per process. The native CPU OpenCL device resolved to PoCL 7.2
with LLVM 22.1.8. OpenMP, OpenBLAS and PoCL were capped at one worker.
The independent parameter cases ran in up to five one-core processes on
that host. Each time below is a single observed wall time for an entire
table; differences of a few percent should not be interpreted as
repeatable speedups. Native fallback to the scalar builder was disabled.
Python was 3.13.12, NumPy 2.4.3, SciPy 1.17.1 and PyOpenCL 2026.1.4.
These runs used no GPU memory. The timing environment used the frozen
dependencies from the 2D comparison; the NumPy, SciPy, Loopy, Sumpy and
PyOpenCL pins were identical in the implementation revision.

The separable implementation is revision
`512be5c484c6ef8878ce932b9b16e852949e0412`. The direct manager used
the same implementation of the batched Duffy kernel as revision
`128243611e7e9cb12d5eeafe006826ba6ef175a5`. Separate serial CPU runs
provided the direct-volume order refinements and smooth-order check.
The {download}`reference and refinement results <complete-3d-windowed-references.csv>`
contain those numerical controls. The {download}`matched-hardware results <complete-3d-windowed-timings.csv>` give individual stages, reloads,
peak RSS, absolute and peak-scaled errors, and the status of the
absolute-error gate for every screened order.

To assemble the same complete table through the public API:

```python
from volumential.tables.windowed_rke import assemble_windowed_parameterized_table

table, certificate = assemble_windowed_parameterized_table(
    "nearfield.sqlite", 3, "Helmholtz", 3, 8.0,
    root_extent=1.0,
)
assert len(table.get_reduced_entry_ids()) == 2510
assert certificate["channel_builder"] == "separable"
assert certificate["channel_quadrature_orders"] == {"heat": 16}
```

(default-channel-builder)=
## Historical comparison: separable vs. Duffy channel builders

Earlier revisions offered both a Duffy channel builder and a separable channel
builder (`channel_builder="auto"`). The library now always uses the fast
separable channel builder across all orders and window parameters
({doc}`../design-notes/windowed-channels`). The row that decided the switch
is a 3D order-three outgoing Helmholtz table at wave number 32 on a source box
of width 1/16 (root extent 2, source level 5), so parameter times width is 2,
with window parameter 16 and six channels. It has 2,510 canonical entries, and
the smooth order resolves to 28. Each run is a fresh process calling
`assemble_windowed_parameterized_table` with an explicit builder: first with
an empty channel cache, then once more with the family that run stored.

| Builder | Channel cache | Channel family (s) | Smooth remainder (s) | Recombination and certification (s) | Total (s) | Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|
| Duffy 20/61 (its 3D default) | empty | 206.66 | 2.60 | 0.20 | 209.46 | 147 |
| Separable, heat order 16 | empty | 0.20 | 2.62 | 0.20 | 3.02 | 147 |
| Duffy 20/61 | stored family | 0.08 | 2.63 | 0.20 | 2.92 | 147 |
| Separable | stored family | 0.08 | 2.66 | 0.20 | 2.95 | 147 |

With an empty cache the separable builder made the complete assembly **69×
faster** (3.02 s against 209.46 s). Its family took 0.20 s, and the smooth
remainder, which both builders share, now dominates the total. With the
family stored, both builders take the same time. The stored-family runs
reproduced the empty-cache tables bit for bit, and both builders certified a
condition number of 1.007.

By canonical entry ID, the two tables differ by at most
$1.69\times10^{-13}$, which is $1.12\times10^{-9}$ of the peak entry
$1.50\times10^{-4}$. A Duffy build at orders 36/141 settles which one
carries that error. It took 1144.37 s with an empty cache and agreed with
the separable table to $3.59\times10^{-18}$, which is $2.39\times10^{-14}$
of the peak entry, while it differed from Duffy at 20/61 by the same
$1.69\times10^{-13}$. The difference is the quadrature error of Duffy at its
default 3D orders.

The same switch moves 2D tables further, because the default 2D Duffy orders
48/61 are less accurate there. For outgoing Helmholtz at parameter times width
8 in a unit box, against Duffy at 160/251, built in one process with an
empty channel cache for every build, the default Duffy table was off by
$2.0\times10^{-8}$ of the peak entry at order three and $1.06\times10^{-6}$
at order four. The separable table was within $3.5\times10^{-15}$ of the
peak entry at both orders, and its complete assembly took 0.07 s and 0.12 s against 1.13 s and
1.89 s for Duffy at 48/61.

These runs used one Zen 5 EPYC CPU class core, with OpenMP and OpenBLAS
capped at one thread and the process pinned to that core. No OpenCL kernel
runs in this path. The environment was synced from `uv.lock`: Python
3.12.14, NumPy 2.4.3 and SciPy 1.17.1. Volumential was revision
`e4cf98ce7524949b71834e5d978f505a1927bea9`, the parent of the change that
made `"auto"` the default. Each time is a single observed wall time.
"Recombination and certification" is the total less the family and the
remainder.
