# Complete 2D near-field table builds at matched accuracy

For a unit source box and order-four Gauss source modes, building and
committing a complete windowed table took **0.101–0.121 seconds** with a
new separable prefix. Reusing its six cached channels took **0.053–0.072
seconds**. Direct batched Duffy took **0.253–0.916 seconds** at
quadrature orders that met the same absolute error target. These are
single-worker CPU measurements for six Yukawa and outgoing Helmholtz
tables, including all touching source/target geometries.

**Decision.** Proceed to an opt-in separable channel builder for this 2D
regime. It paid for itself on the first table in each measured case. For
3D, retain the current routing until the smooth remainder, complete
registered table and accuracy-matched direct builder have been measured
together. The existing 3D measurements cover the prefix.

## Time and accuracy by kernel

For each table, the maximum absolute error over all 1,084 independent
entries must be at most $10^{-12}$. The time columns are seconds through
SQLite commit, with no load included. Each is the median of three
repetitions following one warm-up, using a fresh result database every
time. A new prefix computes, checksums and writes all six channels for
every repetition. A cached prefix reads them from disk and checks their
checksums. Each method rebuilds the fixed-parameter table every time.

| Kernel | Parameter × box width | Passing direct orders (angular/radial) | Direct | New prefix | Cached prefix | Maximum error, direct | Maximum error, windowed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Yukawa | 1 | 24/61 | .714 | .103 | .054 | 6.36e-13 | 1.12e-15 |
| Yukawa | 8 | 24/61 | .763 | .101 | .053 | 6.21e-13 | 2.33e-16 |
| Yukawa | 16 | 24/61 | .669 | .101 | .053 | 5.77e-13 | 1.02e-14 |
| Helmholtz | 1 | 24/61 | .253 | .118 | .069 | 6.37e-13 | 1.34e-15 |
| Helmholtz | 8 | 32/71 | .391 | .121 | .072 | 3.28e-13 | 6.19e-16 |
| Helmholtz | 16 | 60/121 | .916 | .116 | .067 | 2.52e-14 | 1.04e-14 |

Relative to direct Duffy, the new-prefix speedup ranged from **2.15× to
7.89×** and the cached-prefix speedup from **3.68× to 14.49×**. The
ordinary 20/61 direct setting missed the target in all six cases. We
screened 16/45, 20/61, 24/61, 32/71, 40/81, 60/121 and 80/181 and used
the lowest tested passing order for each native comparison. At Helmholtz
parameter 16 the 24/61 setting had a maximum error of $2.02\times10^{-8}$.

Each windowed assembly includes the canonical six-channel prefix, a
tensor-Gauss smooth remainder with 28 nodes per axis, recombination,
the channel magnitude and conditioning checks, and construction of the
fixed-parameter table. Window parameter 16 and heat order 16 were held
fixed. The intermediate channels use binary64. The registered Yukawa
table is real and the outgoing Helmholtz table is complex.

## Memory, storage and stage costs

Both paths write through the library's table manager. The native time
uses its regular direct-build-and-store operation. The windowed time is
assembly plus external registration, including the SQLite commit.
Reopening each database in a new manager gave identical IDs and values
without recomputation. The reload time is reported separately in the CSV.

| Peak process memory or stage time | Native direct | Windowed, new prefix | Windowed, cached prefix |
|---|---:|---:|---:|
| Peak RSS across six per-case medians | 237–241 MiB | 125–127 MiB | 123–127 MiB |
| Six channel quadratures | — | .049–.050 s | Cache hit |
| Smooth remainder, Yukawa | — | .038–.040 s | Same rule |
| Smooth remainder, Helmholtz | — | .052–.058 s | Same rule |
| External registration and commit | Included in total | .0024–.0026 s | .0024–.0026 s |

RSS is the process high-water mark and includes Python, the numerical
libraries, and the OpenCL runtime where used. Each kernel, parameter and
method had its own process for the four repetitions. Compiler caches
were warm for the reported medians. Working arrays, metadata and the six
retained channel payloads differ from the size of the final registered
table. Across these tests, the independent values in that final table
occupy 8,672 bytes for Yukawa and 17,344 bytes for Helmholtz before
indices, normalizers and SQLite storage.

## Reference and reproduction

The independent reference integrates the **whole kernel** on each Duffy
triangle at angular/radial orders 220/321. For outgoing Helmholtz it
integrates the real and imaginary components separately. Using 160/251
changed the reference values by at most $2.1\times10^{-15}$ across all six
tables. Canonical IDs matched exactly before comparing values. The
accuracy target is absolute per entry; the CSV also gives the maximum
error divided by the peak reference magnitude in each table.

For the windowed path, repeating the smooth quadrature at order 48
reduced the maximum discrepancy at parameter 16 below
$2.6\times10^{-16}$ in both kernels. All six production assembly
conditioning checks passed. The largest reported condition number was
2.40. A second control used the existing Duffy-built channel family at
orders 160/251 with the same smooth rule and recombination.

Both datasets used Volumential revision
`1e3631d4c866e5908e035f4121fb77cbae2f1fe0` with the source tree on the Python import path. The comparative timings
used its frozen `uv.lock` on an AMD Zen 5 EPYC CPU with FMA,
PoCL 7.2, LLVM 22.1.8 and one CPU worker. OpenMP and OpenBLAS were also
capped at one thread. The runtime resolved the PoCL CPU device.
Python was 3.13.12, NumPy 2.4.3, SciPy 1.17.1 and PyOpenCL 2026.1.4.
The runs used no GPU memory and pyvkfft was absent.
The independent reference controls ran on one Intel Ivy Bridge Xeon
worker without FMA, using Python 3.13.18, the numerical packages pinned
at `81cb870`, and the same NumPy and SciPy versions.

Use the following sequence to reproduce the comparison.

1. Set dimension 2, order 4, level 0 and root extent 1. For the windowed
   method, group the canonical entry IDs by case and target, call
   `separable_windowed_channel_entries` once per group, and use the
   table's mode-axis map to keep the requested entries for every channel.
2. Supply those values at the cold channel-build step of
   `assemble_windowed_parameterized_table`. Use a separate channel-cache
   directory for each quadrature method to prevent cross-method hits.
   The study used either six freshly built or six intact cached channels.
   Keep the production cache validation, exact smooth remainder,
   recombination, conditioning checks, and external table registration.
3. For the native route use `NearFieldInteractionTableManager.get_table`
   with forced recomputation, the selected `DuffyBuildConfig` and a
   persistent CPU context. Verify that `direct_build_routing` reports
   `batched`. Use an empty SQLite database per call.
4. Compare every canonical ID and value with the refined reference.
   Close and reopen each registered table. Time the reload separately.
   Retain the first call in the raw data and use calls one through three
   after it to summarize steady-state performance.

The {download}`134 raw CPU timing rows <complete-2d-windowed-timings.csv>`
include all screened native orders, warm-ups and repetitions. The
{download}`54 reference and refinement rows <complete-2d-windowed-references.csv>`
were collected on a separate host-only CPU and serve as numerical
controls. Use the first file for between-method performance comparisons.
