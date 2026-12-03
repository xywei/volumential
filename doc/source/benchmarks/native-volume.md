# Native Laplace volume-FMM scaling and accuracy controls

This study times the native two-dimensional volume FMM on a manufactured
Gaussian potential. Each run checks the potential at every volume node.
Volume quadrature order `q`, multipole/local expansion order `p`, and target
radius vary independently at fixed leaf budget. The size ladders use
`q=4`, `p=12` and zero target radius.

![Warm solve seconds, peak process memory and weighted errors versus volume nodes](native-volume.png)

The uniform ladder grew from 1,024 to 16,384 nodes. Warm throughput increased
from 2,076 to 22,573 nodes/s as solve time grew from 0.493 to 0.726 s and
process peak RSS from 403 to 429 MiB. On the graded ladder, 640 to 11,968
nodes took 0.562 to 0.868 s, with 390 to 434 MiB RSS. These problem sizes
include substantial fixed costs. The timings do not establish an asymptotic
complexity exponent. For comparison, the uniform geometry determines the
List 1 point-pair count exactly: for `m` leaves per side the 1D neighbor
count is `3m−2`, so the 2D count weighted by source and target quadrature
nodes is `q⁴(3m−2)²`. The three uniform rows therefore contain 123,904,
541,696 and 2,262,016 List 1 point pairs. At fixed `q` this part of the work
grows linearly with the number of nodes.

At level 5 on the graded mesh, raising `q` from 4 to 5 increased the
node count from 3,712 to 5,800 at the same leaf count. Weighted relative
L2 error fell from 7.24e-7 to 1.51e-7, with warm solve times of 0.760 and
0.765 s. Holding `q=4` and lowering `p` from 12 to 8 reduced warm time to
0.700 s and raised error to 8.7e-6. The {download}`per-case CSV
<native-volume.csv>` includes both geometries, the cold-process first call,
the median of three subsequent calls, weighted error, throughput, mesh setup
time, peak RSS, node counts, and leaf levels.

For the same graded level-5 tree at `q=4`, `p=12`, the default zero target
radius has no direct separated-close entries. Radius factors 0.5 and 1.0
(in leaf widths) moved 592 and 672 source-box entries from expansions into
the direct close lists. The respective warm times were 0.781 and 0.731 s
and both weighted errors were 7.29e-7. The small timing differences are
within a single-machine experiment; the change in close-list work is an
exact structural count. Singular self and adjacent boxes continue to use the
List 1 table throughout.

## What was measured

The native library was revision `1e3631d`. The order controls use probe
revision `bb39b72` and the extent controls use `3492cec`. The CPU was x86-64
Zen 5 with AVX-512 and hardware FMA. The runtime was PoCL 7.2 (OpenCL 3.0,
LLVM 22.1.8), Python 3.13.12, NumPy 2.4.3, and PyOpenCL 2026.1.4. The
selected FFT backend was Loopy; PyVkFFT was absent. OpenMP and PoCL were
capped at four threads and OpenBLAS at one. The manufactured source is
`-Δ exp(-120 |x|²)` on the unit square centered at the origin. The same
0.01 weighted relative L2 requirement applies to every case.

Each row ran in a fresh process. First calls and warm calls drain the device
queue immediately before and after `drive_volume_fmm`. Meshing, geometry and
wrangler construction, table creation, and reference evaluation are outside
this timer. Linux peak RSS covers the whole process including those operations
and its CPU OpenCL allocations. The documented size and order figures use a
complete replay after populating the table and compiler caches. A
{download}`priming-pass CSV <native-volume-priming.csv>` shows the effect of
compilation on process peak RSS. At 1,024 uniform nodes, peak RSS was 788 MiB
on the priming pass and 403 MiB on replay.

## Reproduce

From the repository root, with the project environment installed and an fp64
PoCL CPU selected, use a new output directory for an empty compiler and table
cache. The runner launches one process per geometry and setting on each pass.
Matplotlib is required only to render the plot.

```sh
export PYOPENCL_CTX='portable:0' POCL_MAX_PTHREAD_COUNT=4
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python scripts/run_native_laplace_scaling.py build/native-volume
python scripts/plot_native_volume_scaling.py build/native-volume/measurements.csv \
  build/native-volume/scaling.png
```

## Particle backend tolerance

The {doc}`particle-scaling` study compares direct Volumential particle sums
with the independent FMM3D particle backend. A separate
{download}`six-row tolerance sweep <particle-tolerance.csv>` repeats the
4,096-source, 4,096-target concentrated cloud with requested relative
tolerances 1e-4, 1e-7 and 1e-10. The measured Laplace errors were 2.72e-8,
8.67e-12 and 1.84e-15; the Stokes errors were 2.50e-7, 3.95e-11 and
6.75e-15. Warm time and peak RSS were highest at the intermediate tolerance
for both kernels on this workload. Use the point study's one-thread
environment and seed to repeat:

```sh
for kernel in laplace stokes; do
  for tol in 1e-4 1e-7 1e-10; do
    python scripts/benchmark_free_space_components.py --scaling-case "$kernel" \
      --geometry graded --backend fmm3d --count 4096 --tolerance "$tol"
  done
done
```
