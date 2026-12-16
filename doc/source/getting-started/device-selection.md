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
  {func}`~volumential.source.create_array_context`, all ten maintained example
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

## Which device for which work

Table builds, channel-family assembly, and the `pyfmmlib` far field are
host-side or lightly parallel work that a modern CPU serves as well as a GPU;
evaluator solves, DMK plane-wave sweeps, and repeated table applications are
where a full-fp64 GPU wins by one to two orders of magnitude. The first solve
in a process is dominated by sumpy code generation, so a one-shot run does not
pay for a GPU unless the compile cache (`XDG_CACHE_HOME`) is already warm.
Measure the candidate classes once, at a reduced size, before committing a
campaign to either.
