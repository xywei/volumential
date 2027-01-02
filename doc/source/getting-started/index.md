# Getting started

Three pages, in order: provision an environment that produces trustworthy
numbers, evaluate a volume potential, and make sure the computation ran on the
device you intended.

```{toctree}
:maxdepth: 1

installation
first-volume-potential
device-selection
```

Core Volumential runs pure-CPU out of the box with no OpenCL setup (see
{doc}`installation`). The {class}`~volumential.source.VolumePotentialSource` /
{mod}`pytential` walkthrough and OpenCL device-selection pages below use the
optional Inducer OpenCL stack and assume `python -c "import pyopencl"`
succeeds; if it does not, start at {doc}`installation`.

Before running anything, export `PYOPENCL_CTX`:

```bash
export PYOPENCL_CTX=portable:0   # the PoCL platform, device 0
```

Without it, {func}`~volumential.source.create_array_context` (and
`volumential.create_fp64_context`, which every maintained example calls) picks
the first fp64-capable GPU it finds and falls back to an fp64-capable CPU.
Low-level scripts calling `pyopencl.create_some_context()` directly either
prompt at a terminal or pick an implementation-defined device in batch jobs.
Pinning `PYOPENCL_CTX` keeps every run deterministic and reproducible.
{doc}`device-selection` covers the rest; this one line is enough to get through
{doc}`first-volume-potential`.
