# Device selection

Volumential runs its near-field evaluation, table builds, DMK sweeps, and
(with the `sumpy` backend) FMM expansions as OpenCL kernels. Which device those
land on changes wall-clock time by two orders of magnitude and, on a host with
several platforms, can change it silently between runs. Select the device
explicitly.

## Recommended entry points

Volumential exports two helpers that select a single double-precision (fp64)
OpenCL device consistently across scripts, notebooks, and applications:

- `volumential.create_fp64_context()` — creates a single-device fp64
  {class}`pyopencl.Context`. When `PYOPENCL_CTX` is set, it passes
  `PYOPENCL_CTX` directly to `pyopencl.create_some_context(interactive=False,
  answers=...)`, so `PYOPENCL_CTX` wins even if `PYOPENCL_TEST` is also set,
  and raises if the selection matches multiple devices or a device without fp64
  support. When `PYOPENCL_CTX` is unset, it selects the first fp64-capable GPU
  (preferring native GPU platforms over PoCL) and falls back to an
  fp64-capable CPU.
- {func}`~volumential.source.create_array_context`
  (`volumential.create_array_context(queue=None, *, profiling=False)`) — builds
  a {mod}`pytential` {class}`~arraycontext.PyOpenCLArrayContext`. When
  `queue=None`, it performs automatic `PYOPENCL_CTX` device discovery via
  `volumential.create_fp64_context()` (enabling queue profiling when
  `profiling=True`). When an explicit {class}`pyopencl.CommandQueue` is
  supplied, it validates that the queue's device supports fp64 (and that
  `PROFILING_ENABLE` is set when `profiling=True`).

```python
from volumential import create_array_context, create_fp64_context

actx = create_array_context()                  # high-level VolumePotentialSource API
ctx = create_fp64_context()                    # low-level pyopencl Context
```

## `PYOPENCL_CTX` and `PYOPENCL_TEST`

Pin both environment variables to the same OpenCL platform and device index:

```bash
export PYOPENCL_CTX=portable:0     # the PoCL ("Portable Computing Language") platform, device 0
export PYOPENCL_TEST=portable:0    # the same, for pytest ctx_factory fixtures
```

Setting both avoids a subtle mismatch:

- `volumential.create_fp64_context()`,
  {func}`~volumential.source.create_array_context`, all eleven maintained example
  scripts in `examples/`, and the self-managed fp64 tests (volume FMM
  regressions, full-accuracy sweeps, windowed RKE tests, manufactured batched
  Duffy checks, batched FMMLib stage tests, and shared table builds) read
  **`PYOPENCL_CTX`** directly and ignore `PYOPENCL_TEST`.
- Code that calls `pyopencl.create_some_context()` with no arguments prefers
  `PYOPENCL_TEST` over `PYOPENCL_CTX` when both are set, prompts interactively
  at a TTY when neither is set, and picks an implementation-defined device in
  non-interactive runs.
- Pytest tests using the `ctx_factory` fixture read **`PYOPENCL_TEST`**.

Pinning both variables to the same selector keeps every example, library
helper, and test fixture on the exact device you intend.

On NixOS, also point ICD discovery at a single vendor directory, otherwise
`pyopencl` fails with `PLATFORM_NOT_FOUND_KHR` even when drivers are
installed:

```bash
export OCL_ICD_VENDORS=/run/opengl-driver/etc/OpenCL/vendors
export OPENCL_VENDOR_PATH=/run/opengl-driver/etc/OpenCL/vendors
```

## Device classes

`PYOPENCL_CTX` names a platform and a device *index*, and an index is
host-specific: `portable:0` is the PoCL CPU on one machine and something else
entirely on the next. Code whose numbers will be quoted therefore tends to
select by *device class* instead, and to fail loudly when the class it was
asked for is absent. The conventional labels are:

| class | selects |
| --- | --- |
| `auto` | the first fp64-capable GPU on any platform, else the first fp64-capable CPU |
| `pocl-cpu` | an fp64-capable CPU device on the PoCL platform |
| `cuda-gpu` | an fp64-capable GPU device on the NVIDIA CUDA platform |

Prefer an explicit selector over `auto` for anything whose timings will be
quoted. `auto` (and `create_fp64_context()` with `PYOPENCL_CTX` unset) prefers
whatever fp64 GPU it finds, so the same command can change cost class between
two hosts — or between two days on one host — without changing the recorded
arguments. Record the device the run *resolved*, not the class you asked for;
see {doc}`../benchmarks/index`.

## Thread caps

Set the thread counts rather than inheriting a host default, and record the
values used alongside any promoted timing:

```bash
export OMP_NUM_THREADS=1          # FMMLib / OpenMP stages
export POCL_MAX_PTHREAD_COUNT=4   # PoCL worker threads
```

## Source and target trees

When validating evaluations *at* source nodes, set

```bash
export VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE=1
```

to fail fast if a traversal was built with separate-but-identical source and
target arrays. Pass `targets=None` to `TreeBuilder` to build a genuinely
coincident tree instead (which {class}`~volumential.source.VolumePotentialSource`
does automatically).

## Native-C CPU execution (`backend="loopty-c"`)

On multi-core CPUs (for example, a `64-core AVX-512 CPU`), executing OpenCL
kernels through PoCL incurs OpenCL runtime dispatch overhead, `cl_mem` buffer
copies, and work-group wrapper penalties.  Volumential provides a zero-copy
**Native-C CPU execution backend** (`backend="loopty-c"`, or the convenience
flag `use_native_c=True`) that compiles statically verified {mod}`loopty` C99
schedules (`Schedule(..., target="c")` and single-`cc` `StageBundle`
families) directly into SHA-256-verified cached shared libraries with
`cc -O3 -march=native -fopenmp` (zero raw inline C99 harnesses or ad-hoc
`ctypes.CDLL` glue) and invokes them directly over host NumPy buffers.

Select the compiler explicitly with `VOLUMENTIAL_CC` (or `CC`) if needed;
otherwise Volumential probes `gcc`, `clang`, and `cc` automatically and raises
a clear error if no working C99 compiler is found.  Control OpenMP parallelism
with `OMP_NUM_THREADS`.

Pass `backend="loopty-c"` (or `use_native_c=True`) directly to DMK/Box-DMK
solvers or PDE-conforming FMM configurations:

```python
from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
from volumential.fmm import PDEConformingConfig

# Table-free Box-DMK running directly in compiled native C99 + OpenMP
solver = make_box_dmk_solver(
    queue,
    tree,
    LaplaceDMKKernel(3),
    eps=1e-7,
    q_order=4,
    backend="loopty-c",
)

# PDE-conforming List 1 canonical-orbit kernels on Native-C AVX-512 CPU
pde_cfg = PDEConformingConfig(backend="loopty-c")
```

In 3D this backend lets mirrored neighbour boxes share one matrix product in the
near field. Pass `list1_fold=False` to switch that off, for example to save table
memory on adaptive trees ({ref}`pde-conforming-list1-fold`).

Keep `backend="opencl"` (the default) whenever targeting a discrete GPU.

## Out-of-core and billion-DOF streaming

Large 3D volume problems (hundreds of millions to billions of DOFs) can easily
exceed the memory of a single discrete GPU — such as an `11 GiB Kepler FP64 GPU`
or a `12 GiB Volta GPU`.  Volumential's Layer-0 out-of-core Morton subtree
streaming engine partitions leaf boxes in DFS Morton order into VRAM-bounded
chunks, extracts exact List-1 surface halos, and overlaps PCIe transfers with
device compute across a 3-queue triple-buffered ring (`H2D || Compute || D2H`)
under a configured `max_vram_bytes` streaming budget (with optional
`numpy.memmap` host backing to cap host RAM alongside GPU VRAM).  Note that
`max_vram_bytes` bounds allocations tracked by the streaming ring allocator —
not total GPU memory — so reserve device VRAM headroom for buffers allocated
outside the streaming ring (such as device-resident source/output fields or
persistent expansion tables), especially for billion-DOF workloads.

### High-level native FMM streaming (`out_of_core=True`)

Enable out-of-core List 1 streaming directly through
{func}`~volumential.fmm.native_driver.build_native_fmm_plan`,
{func}`~volumential.fmm.native_driver.drive_native_fmm`,
{func}`~volumential.fmm.native_driver.drive_native_fmm_batch`, or
{func}`~volumential.fmm.driver.drive_volume_fmm`.  Pass `out_of_core=True` to
the driver call as well so it reuses the planned streaming path instead of
rebuilding a non-streaming plan; for uniform complex-valued fields, also pass
`dofs_per_box=2 * n_q` (where `n_q` is the number of quadrature nodes per leaf)
to `build_native_fmm_plan` so the plan matches execution and retains the
configured `max_vram_bytes` budget:

```python
from volumential.fmm import build_native_fmm_plan, drive_native_fmm

plan = build_native_fmm_plan(
    tree,
    queue=queue,
    out_of_core=True,
    max_vram_bytes=4 * 1024**3,  # 4 GiB budget for tracked streaming ring buffers
    # dofs_per_box=2 * n_q,      # pass for complex fields to retain max_vram_bytes
)
pot = drive_native_fmm(
    plan, wrangler, src_weights, src_func, out_of_core=True
)
```

### Low-level List 1 chunk streaming (`stream_list1_out_of_core`)

For custom List-1 operators, billion-DOF planning, or explicit host `memmap`
configuration, invoke `volumential._runtime.out_of_core.stream_list1_out_of_core`
directly with a `SubtreeStreamConfig`:

```python
from volumential._runtime.out_of_core import (
    SubtreeStreamConfig,
    stream_list1_out_of_core,
)

stream_cfg = SubtreeStreamConfig(
    max_vram_bytes=4 * 1024**3,  # streaming budget across tracked ring & halo slots
    n_ring_slots=3,              # triple-buffered H2D || Compute || D2H ring
    precision_bytes=8,           # 8 (FP64), 4 (FP32), or 2 (FP16)
    use_memmap=True,             # optional disk-backed output to bound host RAM
)

out_values, chunk_plan, stats = stream_list1_out_of_core(
    geom,
    src_values,
    interaction_fn,
    config=stream_cfg,
    queue=queue,
)
```

Repeated calls with the same `(geom, config, queue)` automatically reuse the
cached `SubtreeChunkPlan`, per-chunk `List1ChunkContext` descriptors, and
pre-allocated ring buffers.  For sizing chunks and peak VRAM on multi-billion-DOF
uniform trees without materializing $O(N_{\text{boxes}})$ coordinate arrays in
host RAM, pass a `SyntheticTreeGeometry` to `plan_subtree_stream`.

## Which device for which work

Table builds, channel-family assembly, and the `pyfmmlib` far field are
host-side or lightly parallel work that a modern CPU serves as well as a GPU;
evaluator solves, DMK plane-wave sweeps, and repeated table applications are
where a full-fp64 GPU wins by one to two orders of magnitude. The first solve
in a process is dominated by sumpy code generation, so a one-shot run does not
pay for a GPU unless the compile cache (`XDG_CACHE_HOME`) is already warm.
Measure the candidate classes once, at a reduced size, before committing a
campaign to either.
