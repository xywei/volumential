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
option is already available for 2D. Duffy remains the default for all
callers. Automatic routing would require evidence for the relevant
parameter ranges and accelerator hardware. The measurements here cover
CPU construction and persistence; FMM table application was outside the study.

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
from volumential.rke_table_assembly import assemble_windowed_parameterized_table

table, certificate = assemble_windowed_parameterized_table(
    "nearfield.sqlite", 3, "Helmholtz", 3, 8.0,
    root_extent=1.0, channel_builder="separable",
)
assert len(table.get_reduced_entry_ids()) == 2510
assert certificate["channel_quadrature_orders"] == {"heat": 16}
```
