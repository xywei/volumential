# Volumential

[![CI](https://github.com/xywei/volumential/actions/workflows/ci.yml/badge.svg)](https://github.com/xywei/volumential/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25632163.svg)](https://doi.org/10.5281/zenodo.25632163)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

Volumential (**VOLUME** pote**NTIAL**) evaluates 1D, 2D, and 3D volume
potentials over uniform and 2:1-balanced adaptive box trees. Core Volumential
is **PyPI-installable and pure-CPU-first** out of the box (`loopty>=0.22.0`,
`lanky>=0.19.0`, `modepy>=2026.1`, `numpy`, `scipy`) — compiling statically
verified Loopty kernels into single-`cc` `StageBundle` shared libraries (zero
raw embedded C99 solvers, typed `@loopty.foreign` FFI) with optional OpenCL/GPU and
Inducer BIE extras (`[gpu]`, `[bie]`, `[inducer]`, `[fmmlib]`; see
[installation][docs-install] and [device selection][docs-device]):

- **Pure-CPU-first native solvers & optional Pytential/GPU extras**:
  run `FastNativeVolumeFMM`, `ExpM2L`, `TaylorM2L`, `DMK`/`Box-DMK`,
  `UnifiedBoxCode`, Wideband Helmholtz, Octree BIE Multigrid (OMG), Cut-Cell
  BVP/Local Fit, and 2D/3D RCIP directly on CPU with zero OpenCL driver setup,
  or install the optional Inducer `[gpu]`/`[bie]`/`[inducer]` extras for
  OpenCL GPUs and first-class `pytential` composition via
  `VolumePotentialSource` and `V(kernel, density, ...)`.
- **Multiple fast volume & surface solvers**:
  - **Directional $2d$-cone M2L (`TaylorM2L` and `ExpM2L`)**: dimension-generic
    (`1D / 2D / 3D`) symbolic PDE-compressed Cartesian Taylor M2L
    (`volumential.fmm.taylor_m2l`, with register-resident `monomial_exp`
    achieving 162×–185× smaller 3D M2L tables than `sumpy` FFT and universal
    `svd` mode for arbitrary symbolic kernels) alongside 3D spherical-harmonic
    `ExpM2L` (`volumential.fmm.exp_m2l`, unified on the same Loopty M2L core),
    with PDE-conforming List 1 coupling in 2D and 3D (unavailable in 1D) and
    declarative `PrecisionBudget`-backed `fp64` / `fp32` / `fp16_mixed`
    precision tiers (`precision="auto"` selects `fp32` on CPU, never
    software-emulated `fp16`);
  - **Volume FMM (`fpnd`)** with PDE-conforming leaf acceleration
    (`pde_conforming="auto"`), portable Loopty canonical-orbit List 1
    evaluation, and `sumpy`, `pyfmmlib`, or Flatiron `fmm2dpy`/`fmm3dpy` far
    fields;
  - **Dual-Space Multilevel Kernel-Splitting (DMK)** (`backend="dmk"`,
    table-free `backend="box_dmk"`, and optional Flatiron `"flatiron_pdmk"` /
    `@loopty.foreign`-bound `"flatiron_bdmk"` bridges);
  - **Surface BIE, Octree BIE Multigrid (OMG), Cut-Cell & RCIP**:
    coarse-mesh-free $O(N)$ Octree BIE Multigrid
    (`volumential.fmm.octree_bie_multigrid`) across all three BIE orders
    ($2s \in \{-1, 0, +1\}$), curved cut-cell solvers
    (`volumential.fmm.cutcell_high_order_bvp` and
    `volumential.fmm.cutcell_local_fit` with `mode="normal_hybrid"`,
    order-adaptive `tol`, Fryklund & Greengard 2023 oversampling, and
    pickle-free `save_geometry`/`load_geometry` caching), Fast BBQ, Universal
    Target-Specific $O(p)$, and 2D/3D recursive RCIP.
- **Iterative solvers, batching, and out-of-core scale**:
  - **Mixed-precision FGMRES and iterative refinement** (`volumential.solvers`)
    pairing `FP64` outer operators with `fp32` / `fp16_mixed` inner
    preconditioners to reach a relative residual target (default `rtol=1e-12`,
    up to 30 outer iterations), typically requiring 2–5 outer `FP64` applies;
  - **Batched multi-RHS** (`solve_batch` / `drive_native_fmm_batch`) and
    **out-of-core Morton subtree streaming** (`out_of_core=True` /
    `stream_list1_out_of_core`) for large / billion-DOF problems under a
    configured streaming ring VRAM budget (reserve GPU memory headroom for
    allocations outside the streaming allocator).
- **Precomputed, symmetry-reduced near-field tables** (target-grouped Duffy
  quadrature, dimension-reducing identity tables up to `max_q_order=24`, and
  fast separable windowed RKE assembly for Helmholtz, Yukawa, and complex
  damped waves) stored in compact SQLite v5.0 caches.
- **Broad PDE support**: Laplace, Helmholtz (real or complex damped
  wavenumber), Yukawa, Biharmonic, Stokes, Kelvin (elasticity), Biot–Savart,
  Maxwell, 2D Cahn–Hilliard, RBFs, and the fractional Laplacian, plus arbitrary
  `sumpy` kernels via `VolumePotentialSource`.

## Quick start

### Pure-CPU volume potential (core PyPI install)

```python
import numpy as np
from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM

solver = FastNativeVolumeFMM(level=3, quad_order=6, tol=1e-9, domain=(-0.5, 0.5))
pts = solver.grid_points()                      # shape (8, 8, 8, 6^3, 3)
r2 = np.sum(pts * pts, axis=-1)
u_exact = np.exp(-55.0 * r2)
f = -(4.0 * 55.0**2 * r2 - 6.0 * 55.0) * u_exact

u = solver.solve(f)
print("max abs error =", float(np.max(np.abs(u - u_exact))))
```

### Coupled symbolic volume potential (optional Inducer GPU/BIE extras)

```python
from pytential import bind, sym
from sumpy.kernel import LaplaceKernel
from volumential import V, VolumePotentialSource, create_array_context

actx = create_array_context()  # honors PYOPENCL_CTX; selects an fp64 GPU or CPU
vol = VolumePotentialSource.from_box(
    actx, q_order=5, nlevels=4, bbox=((-0.5, 0.5), (-0.5, 0.5)), fmm_order=12
)

x, y = actx.thaw(vol.density_discr.nodes())
r2 = x**2 + y**2
u_exact = actx.np.exp(-160.0 * r2)
f = -(4.0 * 160.0**2 * r2 - 4.0 * 160.0) * u_exact

u = bind(vol, V(LaplaceKernel(2), sym.var("f")))(actx, f=f)
print("max abs error =", float(actx.to_numpy(actx.np.max(actx.np.abs(u - u_exact)))))
```

## Installation

Install core Volumential (pure-CPU out of the box with `loopty>=0.22.0` and
`lanky>=0.19.0`, no OpenCL stack required) directly from PyPI:

```bash
pip install volumential
# Optional PyPI extras:
pip install "volumential[fmmlib]"      # OpenMP Fortran pyfmmlib>=2026.1 far-field backend
pip install "volumential[benchmark]"   # mpmath extended-precision references
```

Optional extras add targeted capabilities on demand:

- **`[fmmlib]`** (`pyfmmlib>=2026.1`) and **`[benchmark]`** (`mpmath`) install
  directly from PyPI.
- **`[gpu]`** (`pyopencl`, `loopy`, `boxtree`, `pymbolic`, `pytools`),
  **`[bie]`** (`pytential`, `meshmode`, `arraycontext`, `sumpy`, `gmsh_interop`),
  and **`[inducer]`** (`[gpu,bie]`) are optional Inducer GPU/OpenCL and symbolic
  BIE extras whose tested commits are pinned in `[tool.uv.sources]` (install
  from a clone with `uv sync --extra inducer`; see [Installation][docs-install]).

### Fast first-time clone

The git history contains older binary artifacts, so a partial or shallow clone
is much faster on first download:

```bash
# For contributors (full git history, skips old binary blobs until needed):
git clone --filter=blob:none https://github.com/xywei/volumential.git

# For quick local installs or CI (smallest download, HEAD only; omits older
# commits such as 7c75ed1 required by the boxtree traversal validation check):
git clone --depth=1 https://github.com/xywei/volumential.git
```

### Local development with PoCL OpenCL

See [Installation][docs-install] for macOS, NixOS, GPU, and `pyfmmlib`
verification:

```bash
micromamba create -n volumential-dev -c conda-forge -c nodefaults \
  python=3.12 pocl scipy numpy
eval "$(micromamba shell hook -s bash)" && micromamba activate volumential-dev
export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
git clone --filter=blob:none https://github.com/xywei/volumential.git && cd volumential
uv sync --extra test
```

Run the first example (add `VOLUMENTIAL_EXAMPLE_SMOKE=1` for a quick smoke
check):

```bash
export PYOPENCL_CTX=portable:0
uv run python examples/laplace2d.py
```

## Documentation

Published at <https://xywei.github.io/volumential/>:

- [Getting started][docs-getting-started] — installation, [first tutorial][docs-first], and OpenCL device selection
- [Examples & gallery][docs-examples] — full-settings figures, maintained scripts, notebooks, and run commands
- [User guide][docs-user-guide] — Pytential interop, directional $2d$-cone M2L (`TaylorM2L` / `ExpM2L`), DMK & Box-DMK solvers, mixed-precision FGMRES, volume-FMM workflow, choosing a wrangler, windowed RKE & identity tables, orbit symmetry, table build routing, derivatives, fractional Laplacian, and supported kernels
- [API reference][docs-api] — pipeline-grouped module map and per-module reference
- [Design notes][docs-design-notes] — windowed singular channels and ORBIT canonicalization
- [Benchmarks & reproducibility][docs-benchmarks] — measurement rules and tables
- [Development][docs-development] — contributing, [test tiers][docs-testing], CI, and releases ([Changelog][docs-changelog])

Build locally with `uv sync --extra test --extra doc` and
`sphinx-build -W --keep-going -n -b html doc/source doc/build/html`.

## Repository layout

- `volumential/` — layered library source (strictly acyclic layers, every module `<1,500` LOC, zero raw inline C99 / `loopy`):
  - `tree/` — pure-CPU 2D/3D tree geometry, adaptive quadtree/octree List-1/2/3/4 builders, and sparse `OccupiedBoxTree`
  - `kernels/` — canonical kernel & solver capability registry (`registry.py`), free-space kernels, Gaussian fixtures, symmetry & scaling rules
  - `mesh/` — box meshes, adaptive `BoxTree` (`adapt_boxtree`), barycentric Lagrange & Loopty interpolation
  - `tables/` — target-grouped Duffy, dimension-reducing identity (`max_q_order=24`) & separable windowed RKE builders, ORBIT canonicalization, Loopty List 1 evaluator, SQLite v5.0 cache
  - `fmm/` — volume FMM drivers (`drive_volume_fmm`, `drive_native_fmm`, `drive_native_fmm_batch`), `FastNativeVolumeFMM`, 1D/2D/3D `TaylorM2L`, 3D `ExpM2L`, `UnifiedBoxCode`, Wideband Helmholtz, Octree BIE Multigrid (OMG), Cut-Cell BVP & Local Fit, 2D/3D RCIP, `sumpy` / `pyfmmlib` / Flatiron backends, List 4 upsampling, PDE-conforming engine
  - `dmk/` — boxtree-native OpenCL & Native-C DMK, table-free Box-DMK (`solve_batch`), and optional Flatiron `dmk` / `@loopty.foreign` `BoxDMK` bridges
  - `solvers/` — mixed-precision FGMRES and iterative refinement (`fgmres`, `mixed_precision_fgmres`, `solve_volume_ie_mixed_precision`)
  - `source/` — `VolumePotentialSource`, `V`, and `create_array_context`
  - `extensions/` — function extension, 3D curved-body source extension, and regularized mixed 2D derivative helpers
- `test/` — tiered pytest suite (`pytest`, `--longrun`, `--full-accuracy`)
- `examples/` — maintained end-to-end scripts (11 `.py`) and tutorials (3 `.ipynb`)
- `doc/` — Sphinx documentation site
- `DEVELOPMENT.md` — maintainer workflow, dependency pins, and release process
- `ruff.toml` — single lint configuration

## AI-assisted development

Parts of this codebase, its tests, and its documentation were written or
revised with AI assistance; see [AI-assisted development][docs-ai].

## Citing

If you use Volumential in your work, please cite it via its permanent Zenodo
concept DOI ([`10.5281/zenodo.25632163`](https://doi.org/10.5281/zenodo.25632163),
which always resolves to the latest release) or the metadata in
[CITATION.cff](./CITATION.cff) (also available from GitHub's "Cite this
repository" button):

```bibtex
@software{wei_volumential,
  author  = {Wei, Xiaoyu and Kl{\"o}ckner, Andreas and Fikl, Alexandru},
  title   = {Volumential},
  doi     = {10.5281/zenodo.25632163},
  url     = {https://github.com/xywei/volumential},
  year    = {2026}
}
```

## License

MIT license (third-party dependencies carry their own terms). See
[LICENSE.md](./LICENSE.md).

## Acknowledgements

Started with support from the [National Science Foundation][nsf]
(DMS-1654756), the [Department of Computer Science][uiuc-cs] at
[UIUC][uiuc], the 2017 [HKUST][hkust]–[ICERM][icerm] workshop, and the
[Department of Mathematics][hkust-math] at [HKUST][hkust]. Name `volumential`
[courtesy of Andreas Klöckner][volumential-name].

[docs-install]: https://xywei.github.io/volumential/getting-started/installation.html
[docs-first]: https://xywei.github.io/volumential/getting-started/first-volume-potential.html
[docs-device]: https://xywei.github.io/volumential/getting-started/device-selection.html
[docs-getting-started]: https://xywei.github.io/volumential/getting-started/
[docs-examples]: https://xywei.github.io/volumential/examples/gallery.html
[docs-user-guide]: https://xywei.github.io/volumential/user-guide/
[docs-design-notes]: https://xywei.github.io/volumential/design-notes/
[docs-benchmarks]: https://xywei.github.io/volumential/benchmarks/
[docs-api]: https://xywei.github.io/volumential/api/
[docs-development]: https://xywei.github.io/volumential/development/
[docs-testing]: https://xywei.github.io/volumential/development/testing.html
[docs-changelog]: https://xywei.github.io/volumential/changelog.html
[docs-ai]: https://xywei.github.io/volumential/development/ai-assisted-development.html
[nsf]: https://www.nsf.gov/
[hkust-math]: https://www.math.ust.hk/
[hkust]: https://www.ust.hk/home
[icerm]: https://icerm.brown.edu/
[uiuc-cs]: https://cs.illinois.edu/
[uiuc]: https://illinois.edu/
[volumential-name]: https://gitlab.tiker.net/xywei/volumential/issues/2
