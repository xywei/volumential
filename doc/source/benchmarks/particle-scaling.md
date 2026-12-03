# Particle scaling on uniform and graded point clouds

The native Volumential scalar component expressions and the independent FMM3D
particle backend evaluated the same Laplace potentials and Stokes velocities in
3D free space. The Stokes comparison sums all three force components at every
target. The point solver and the volume FMM have different inputs and operators.

![Warm time and peak memory versus point count for uniform and graded Laplace and Stokes particle interactions](particle-scaling.png)

The {download}`28 measured cases <particle-scaling.csv>` record setup, first-call
and warm timings, throughput, peak RSS, and sampled relative L2 errors. At
4,096 uniform points the warm direct/FMM3D Stokes times were 6.02/1.33 s.
With the same point count but concentrated density they were 5.94/7.40 s.
The graded Stokes FMM3D run used 511 MiB RSS, compared with 190 MiB on the
uniform cloud. At 16,384 points the graded case used 622 MiB and processed
1,072 targets/s; the uniform case used 217 MiB and processed 1,920 targets/s.
These short ladders show the cost of this geometry and tolerance on this
single-thread host. They give no asymptotic exponent.

## Reproduce

The measurements used a Linux x86-64 AVX CPU without hardware FMA, Python
3.12.10, NumPy 2.4.3, FMM3D 2.1.0, Volumential library revision
`1e3631d`, its pinned Sumpy `019e780`, and driver revision `9b21345`.
No OpenCL device or FFT backend participates in the point runs.
With the project dependencies installed, install the optional benchmark
comparator into the same environment and run each row in a fresh process.

```sh
python -m pip install --no-deps fmm3dpy==2.1.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for kernel in laplace stokes; do
  for geometry in uniform graded; do
    for backend in direct fmm3d; do
      sizes="256 1024 4096"
      if [ "$backend" = fmm3d ]; then sizes="$sizes 16384"; fi
      for count in $sizes; do
        python scripts/benchmark_free_space_components.py \
          --scaling-case "$kernel" --geometry "$geometry" \
          --backend "$backend" --count "$count" --tolerance 1e-7
      done
    done
  done
done
```

Source and target clouds are independent draws from the cube, using seed 1847.
The graded case places 75% of both populations inside a cube with one tenth
the side length. Direct evaluation blocks 32 targets at a time. For the direct path, setup includes symbolic kernel construction and
conversion to numerical callables. The FMM3D setup field measures its import.
Each FMM3D call builds its own tree. Both paths time the evaluation with
already-generated coordinates and strengths. The warm
value is the median of three repeats after the first call. Peak RSS includes
imports, setup, input storage and allocator retention in that process, and is
read before allocating reference arrays. Closed-form Laplace and Stokes
expressions evaluated at 48 spread-out target indices give a worst sampled
relative L2 error below 4.7e-10 over all rows, within the 1e-7 tolerance.


## Native Laplace volume probe

The 2D volume probe reuses the adaptive Laplace example's geometry and
`drive_volume_fmm` path. It uses quadrature order 4 and FMM order 12 for a
manufactured potential `exp(-120 |x|²)` and its negative Laplacian on
the unit square centered at zero. The geometric ladder sets the uniform
tree level or the same leaf budget for adaptive refinement. A full solve
is checked at all quadrature nodes with the volume-weighted relative L2 norm.
The acceptance tolerance is 0.01.

Run one case per fresh Linux process with an explicitly selected fp64 device.
For example, in an environment with a PoCL CPU:

```sh
export PYOPENCL_CTX='portable:0' OMP_NUM_THREADS=4 POCL_MAX_PTHREAD_COUNT=4
export OPENBLAS_NUM_THREADS=1
for level in 4 5 6; do
  for geometry in uniform graded; do
    python scripts/benchmark_laplace_volume.py --geometry "$geometry" \
      --level "$level" --cache laplace-q4.sqlite --device-class cpu
  done
done
```

The native timer drains the queue on both sides of `drive_volume_fmm`.
It excludes mesh construction, geometry and wrangler setup, table generation,
and the reference check. The first invocation and the median of three
subsequent solves are reported separately. Native peak RSS covers the process
through the final error calculation, including setup and host-side OpenCL
allocations. GPU device memory requires a separate measurement.
