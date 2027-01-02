# Examples

:::{tip}
First visit? {doc}`gallery` shows what the maintained examples compute, with
figures from full-settings runs. Come back here when you need cache names,
device behavior, smoke modes, CLI flags, and cost warnings for a specific
program.
:::

`examples/` holds eleven self-contained programs and three notebooks. All but
`poisson3d_curved_body.py` are built on
{class}`~volumential.source.VolumePotentialSource`,
{func}`~volumential.source.V`, and
{func}`~volumential.source.create_array_context`. Each script solves a complete
problem — build a mesh, evaluate a volume potential or integral equation, and
report accuracy diagnostics — so the shortest path from
{doc}`../getting-started/first-volume-potential` to your own driver is usually
to copy the closest example and adapt it.

Two things decide what a run costs, and neither is visible in the file name.

**Small runs.** Ten of the eleven scripts drop to a fast smoke configuration when
`VOLUMENTIAL_EXAMPLE_SMOKE=1` is set (`dmk_multikernel.py` also accepts
`--smoke`); `branched_flow_helmholtz2d.py` uses `--smoke`. A smoke run is a
correctness check, never a measurement — see {doc}`../benchmarks/index` for
what a measurement has to record.

**Near-field tables.** Every FMM-based script caches its table in an SQLite
file named below (or a temporary directory for the quick 2D demonstrations),
except `branched_flow_helmholtz2d.py`, which writes `near_field_table.sqlite`
inside `--output-dir` (`build/branched-flow-helmholtz2d` by default). The
*first* run of a script builds that table and is dominated by the build; later
runs load it in milliseconds. Deleting the file or running from a different
directory pays the build again. Which build path runs, and how long it takes,
is covered in {doc}`../user-guide/table-build-routing`.

## At a glance

| Script | Small run | Table cache | Device |
| --- | --- | --- | --- |
| [`laplace2d.py`][laplace2d] | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | `nft_laplace2d_unit[_smoke].sqlite` | `create_array_context()` (`PYOPENCL_CTX`) |
| {ref}`laplace2d_adaptive.py <laplace2d-adaptive-example>` | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | `nft_laplace2d_unit[_smoke].sqlite`, shared with `laplace2d.py` | `create_array_context()` (`PYOPENCL_CTX`) |
| [`laplace3d.py`][laplace3d] | `VOLUMENTIAL_EXAMPLE_SMOKE=1` (plus size env overrides) | `nft_laplace3d_unit[_smoke].sqlite` (FMM); table-free (`box_dmk`) | `create_array_context()` (`PYOPENCL_CTX`) |
| [`poisson3d.py`][poisson3d] | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | `nft_poisson3d_unit[_smoke].sqlite` | `create_array_context()` (`PYOPENCL_CTX`) |
| {ref}`poisson3d_curved_body.py <poisson3d-curved-body-example>` | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | none (built in memory) | `create_array_context()` (`PYOPENCL_CTX`) |
| [`helmholtz2d.py`][helmholtz2d] | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | `nft_helmholtz2d[_smoke].sqlite` | `create_array_context()` (`PYOPENCL_CTX`) |
| [`helmholtz3d.py`][helmholtz3d] | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | `nft_helmholtz3d[_smoke].sqlite` | `create_array_context()` (`PYOPENCL_CTX`) |
| {ref}`branched_flow_helmholtz2d.py <branched-flow-example>` | `--smoke` | `<output-dir>/near_field_table.sqlite` | `create_array_context()` (`PYOPENCL_CTX`) |
| {ref}`biharmonic_plate_2d.py <biharmonic-plate-example>` | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | temporary directory | `create_array_context()` (`PYOPENCL_CTX`) |
| {ref}`stokes_volume_2d.py <stokes-volume-example>` | `VOLUMENTIAL_EXAMPLE_SMOKE=1` | temporary directory | `create_array_context()` (`PYOPENCL_CTX`) |
| {ref}`dmk_multikernel.py <dmk-multikernel-example>` | `VOLUMENTIAL_EXAMPLE_SMOKE=1` or `--smoke` | temporary by default (or `--table-cache`) | `create_array_context()` (`PYOPENCL_CTX`) |

All eleven scripts initialize OpenCL via
{func}`~volumential.source.create_array_context`, which honours `PYOPENCL_CTX`
directly (ignoring `PYOPENCL_TEST`, and refusing non-fp64 or multi-device
selectors). When `PYOPENCL_CTX` is unset, it selects the first fp64-capable GPU
(preferring native GPU platforms over PoCL) and falls back to an fp64-capable
CPU. Pin `PYOPENCL_CTX` explicitly for reproducible runs; see
{doc}`../getting-started/device-selection`.

In pull-request CI, `Examples (Smoke)` runs `laplace2d.py`,
`laplace2d_adaptive.py`, `helmholtz2d.py`, `helmholtz3d.py`, and
`dmk_multikernel.py` under `VOLUMENTIAL_EXAMPLE_SMOKE=1` in a 30-minute job.
The full-settings suite runs in the `Examples` job of `CI Full` with a
240-minute budget — so treat "full settings" as *tens of minutes* for the
heavier 3D and scattering examples. See {doc}`../development/ci`.

## Laplace and Poisson

### `laplace2d.py`

The reference example behind {doc}`../getting-started/first-volume-potential`.
It evaluates the volume potential of a manufactured Gaussian density over
$[-\tfrac12, \tfrac12]^2$ with the Laplace kernel via
{meth}`~volumential.source.VolumePotentialSource.from_box` and
{func}`~volumential.source.V`, compares against the whole-space Gaussian
reference, and reports both maximum absolute error and relative $L^2$ error.
Set `VOLUMENTIAL_GALLERY_OUTPUT_DIR` to also write the overview and tree SVG
figures.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/laplace2d.py   # seconds
uv run python examples/laplace2d.py                               # full settings
```

(laplace2d-adaptive-example)=

### `laplace2d_adaptive.py`

The same kind of run on a 2:1-balanced adaptive tree built with
{func}`~volumential.mesh.tree.adapt_boxtree`, compared against uniform trees.
The source is manufactured from two Gaussians of different widths,
$u = e^{-400 \lVert \boldsymbol{x} - \boldsymbol{c}_1 \rVert^2} +
0.5\, e^{-6400 \lVert \boldsymbol{x} - \boldsymbol{c}_2 \rVert^2}$ over
$[-\tfrac12, \tfrac12]^2$, and the example evaluates its volume potential on a
uniform tree of $16 \times 16$ leaves and on an adaptive tree allowed at most
as many leaves. At full settings both use quadrature order 9, the near-field
table of `laplace2d.py` from the same cache file, and multipole order 20.
`VOLUMENTIAL_EXAMPLE_SMOKE=1` drops to quadrature order 3, a $4 \times 4$
uniform tree, and multipole order 8, with the smoke table of `laplace2d.py`.

Refinement is driven by a per-leaf Legendre resolution indicator passed as a
callback to {func}`~volumential.mesh.tree.adapt_boxtree`, which maintains 2:1
level balance and stops before a pass would exceed the uniform tree's leaf
budget. The example then prints maximum absolute and relative $L^2$ errors for
the uniform tree, the adaptive tree, and finer uniform trees ($32 \times 32$
and $64 \times 64$ at full settings). {doc}`gallery` shows the two trees and
their errors; `VOLUMENTIAL_GALLERY_OUTPUT_DIR` regenerates that figure.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/laplace2d_adaptive.py   # seconds
uv run python examples/laplace2d_adaptive.py                               # full settings
```

### `laplace3d.py`

Evaluates a 3D Laplace volume potential over $[-\tfrac12, \tfrac12]^3$ for a
manufactured Gaussian and compares two backends on the exact same
{class}`~volumential.source.VolumePotentialSource` mesh using
{meth}`~volumential.source.VolumePotentialSource.copy`:

- `backend="sumpy"` — Duffy near-field table (`nft_laplace3d_unit[_smoke].sqlite`)
  plus Sumpy volume FMM, and
- `backend="box_dmk"` — table-free Box-DMK volume solver.

It reports relative $L^2$ errors, backend parity, and off-node probe accuracy
via {meth}`~volumential.source.VolumePotentialSource.interpolate`. Supports
both `VOLUMENTIAL_EXAMPLE_SMOKE=1` and three size environment overrides:

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/laplace3d.py   # quick smoke run
uv run python examples/laplace3d.py                               # full settings

VOLUMENTIAL_LAPLACE3D_Q_ORDER=3 \
VOLUMENTIAL_LAPLACE3D_N_LEVELS=3 \
VOLUMENTIAL_LAPLACE3D_M_ORDER=8 \
    uv run python examples/laplace3d.py                           # custom sizes
```

(poisson3d-example)=

### `poisson3d.py`

A manufactured 3D Poisson solve over $[-\tfrac12, \tfrac12]^3$ — two shifted
Gaussian bumps and the forcing $f = -\Delta u$ — that interpolates the volume
potential onto orthogonal slice planes via
{meth}`~volumential.source.VolumePotentialSource.interpolate` and writes slice
and point-cloud error PNG files into `poisson3d_output/` (override with
`VOLUMENTIAL_POISSON3D_OUTPUT_DIR`). {doc}`gallery` shows the slice figure of a
full-settings run.

The pictures need matplotlib, which is optional: without it the plotting
helpers skip cleanly and the numerical solve still completes.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run --with matplotlib \
    python examples/poisson3d.py
```

(poisson3d-curved-body-example)=

### `poisson3d_curved_body.py`

A volume potential of a source that is known only inside a ball.
{class}`~volumential.extensions.source_extension_3d.SourceExtension3D` extends it to the
box mesh, the directional M2L solver evaluates the potential, and the mean value
property of harmonic functions checks it without a boundary solver. The geometry
set-up takes most of the time: minutes on a few cores. See
{doc}`../user-guide/curved-bodies`.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/poisson3d_curved_body.py
```

## Helmholtz and scattering

### `helmholtz2d.py`

A `q_order` convergence study for the 2D outgoing Helmholtz volume potential
using preassembled windowed RKE near-field tables
({doc}`../user-guide/windowed-rke-tables`), cached in
`nft_helmholtz2d[_smoke].sqlite`. Reports the manufactured-source PDE residual
$(-\Delta - k^2)u - \rho$ on an interior `CalculusPatch` sampled via
{meth}`~volumential.source.VolumePotentialSource.interpolate`.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/helmholtz2d.py
```

### `helmholtz3d.py`

The 3D counterpart, with a complex-valued source over $[-0.5, 0.5]^3$, table
cache `nft_helmholtz3d[_smoke].sqlite`, and the same interior PDE-residual
diagnostic. Its `run_convergence_study()` function is imported directly by
`examples/helmholtz3d_volumential.ipynb`.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/helmholtz3d.py
```

(branched-flow-example)=

### `branched_flow_helmholtz2d.py`

:::{warning}
The default configuration of this script is a publication-scale pilot, not a
quick example run. Pass `--smoke` unless you have provisioned a machine for the
full run.
:::

Free-space 2D Helmholtz branched flow through a smooth random medium, solved as
a constant-background Lippmann–Schwinger volume integral equation
$\sigma - m V_k[\sigma] = m u_{\mathrm{inc}}$ using
{class}`~volumential.source.VolumePotentialSource`,
{func}`~volumential.source.V`, `BoundExpression.scipy_op`, and
`pytential.linalg.gmres` — with no artificial outer boundary, BIE, or PML.
`--smoke` uses `backend="sumpy"` and needs nothing extra; the default full
configuration uses `fmmlib` and therefore requires `pyfmmlib` (`2026.1` or
later with OpenMP; see {doc}`../getting-started/installation`). Output arrays,
metadata, and plots land under `--output-dir`
(`build/branched-flow-helmholtz2d` by default).

Supported CLI flags: `--smoke`, `--output-dir`, `--q-order`, `--nlevels`,
`--fmm-order`, `--fmm-backend {sumpy,fmmlib}`, `--wave-number`,
`--incident-angle-degrees`, `--refractive-rms`, `--correlation-length`,
`--random-seed`, `--gmres-tolerance`, `--gmres-restart`, and `--gmres-maxiter`.

```bash
uv run python examples/branched_flow_helmholtz2d.py --smoke
```

## Higher-order and vector PDEs

(biharmonic-plate-example)=

### `biharmonic_plate_2d.py`

Evaluates the free-space 2D biharmonic volume potential ($\Delta^2 u = f$) on
$[-1, 1]^2$ using {class}`~volumential.source.VolumePotentialSource` and
`BiharmonicKernel(2)`, comparing standard evaluation (`pde_conforming=False`)
against PDE-conforming leaf acceleration (`pde_conforming=True`) via
{meth}`~volumential.source.VolumePotentialSource.copy`.

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/biharmonic_plate_2d.py
```

(stokes-volume-example)=

### `stokes_volume_2d.py`

Solves the 2D free-space Stokes equations ($\mu \Delta \mathbf{u} - \nabla p =
\mathbf{f}$, $\nabla \cdot \mathbf{u} = 0$) on $[-1, 1]^2$ for a
divergence-free Gaussian vortex using `StokesletKernel`,
{class}`~volumential.source.VolumePotentialSource` (with
`pde_conforming=True`), {func}`~volumential.source.V` with runtime viscosity
`mu=sym.var("mu")`, and `sym.grad` to verify velocity accuracy and
incompressibility ($\nabla \cdot \mathbf{u} \approx 0$).

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/stokes_volume_2d.py
```

(dmk-multikernel-example)=

## Dual-Space Multilevel Kernel-Splitting (DMK)

### `dmk_multikernel.py`

Demonstrates {mod}`volumential.dmk` across all five point-kernel families and
high-level volume-integral DMK:

1. Evaluates {class}`~volumential.dmk.kernels.LaplaceDMKKernel`,
   {class}`~volumential.dmk.kernels.YukawaDMKKernel`,
   {class}`~volumential.dmk.kernels.StokesDMKKernel`,
   {class}`~volumential.dmk.kernels.HelmholtzDMKKernel` (in 2D and 3D), and 3D
   dyadic {class}`~volumential.dmk.kernels.MaxwellDMKKernel` via
   {class}`~volumential.dmk.solver.DMKBoxTreeSolver`, checking accuracy against
   direct summation and CPU/GPU Loopty transform parity.
2. Evaluates 2D uniform and 2:1-balanced adaptive Laplace volume potentials
   through {class}`~volumential.source.VolumePotentialSource` and
   {func}`~volumential.source.V`, comparing `backend="dmk"` (precomputed List 1
   table + DMK) and `backend="box_dmk"` (table-free Box-DMK).

```bash
VOLUMENTIAL_EXAMPLE_SMOKE=1 uv run python examples/dmk_multikernel.py   # ~10 s on CPU
uv run python examples/dmk_multikernel.py                               # higher accuracy
uv run python examples/dmk_multikernel.py --kernels stokes-3d maxwell-3d
```

See {doc}`../user-guide/dmk-solver` for the mathematical overview and API guide.

## Notebooks

The three notebooks below are rendered **without being executed**, from a copy
of the file in `examples/`: the same prose and code, and the outputs the
notebook was committed with — unless the file is larger than 2 MB, in which
case the copy drops its outputs rather than shipping them into the page. All
three are committed output-stripped, so what you see below is the prose and
code; numbers and figures appear when you run them locally.

Neither JupyterLab nor matplotlib is a dependency of the library — bring them
along with `--with` so the notebook kernel uses the Volumential environment:

```bash
uv sync --extra test
uv run --with jupyterlab --with matplotlib jupyter lab examples/
```

Both Poisson notebooks import `matplotlib` in their first code cell. The 3D one
also draws interactive isosurfaces with `plotly` if importable (add
`--with plotly`).

```{toctree}
:maxdepth: 1
:glob:

gallery
notebooks/*
```

The two Poisson notebooks are staged tutorials using
{class}`~volumential.source.VolumePotentialSource` and
{func}`~volumential.source.V` (including a coupled 2D volume–QBX Dirichlet
boundary-value solve with adaptive refinement, and a 3D co-refinement study);
the Helmholtz notebook wraps `run_convergence_study` from
`examples/helmholtz3d.py` and plots its output. The source files are
[`poisson2d_pytential_volumential.ipynb`][nb2d],
[`poisson3d_volumential.ipynb`][nb3d], and
[`helmholtz3d_volumential.ipynb`][nbh3d].

[laplace2d]: https://github.com/xywei/volumential/blob/main/examples/laplace2d.py
[laplace3d]: https://github.com/xywei/volumential/blob/main/examples/laplace3d.py
[poisson3d]: https://github.com/xywei/volumential/blob/main/examples/poisson3d.py
[helmholtz2d]: https://github.com/xywei/volumential/blob/main/examples/helmholtz2d.py
[helmholtz3d]: https://github.com/xywei/volumential/blob/main/examples/helmholtz3d.py
[nb2d]: https://github.com/xywei/volumential/blob/main/examples/poisson2d_pytential_volumential.ipynb
[nb3d]: https://github.com/xywei/volumential/blob/main/examples/poisson3d_volumential.ipynb
[nbh3d]: https://github.com/xywei/volumential/blob/main/examples/helmholtz3d_volumential.ipynb
