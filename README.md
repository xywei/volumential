# Volumential

[![CI](https://github.com/xywei/volumential/actions/workflows/ci.yml/badge.svg)](https://github.com/xywei/volumential/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

Volumential (**VOLUME** pote**NTIAL**) evaluates 2D and 3D volume potentials
over uniform and 2:1-balanced adaptive box trees on OpenCL CPUs and GPUs:

- **First-class Pytential interoperability** via `VolumePotentialSource` and
  `V(kernel, density, ...)`, enabling seamless composition with boundary layer
  potentials and GMRES solvers (`scipy_op`).
- **Multiple fast volume solvers**:
  - **Volume FMM (`fpnd`)** with PDE-conforming leaf acceleration
    (`pde_conforming="auto"`), portable Loopty 0.8 canonical-orbit List 1
    evaluation, and `sumpy`, `pyfmmlib`, or Flatiron `fmm2dpy`/`fmm3dpy` far
    fields;
  - **Dual-Space Multilevel Kernel-Splitting (DMK)** (`backend="dmk"`,
    table-free `backend="box_dmk"`, and optional Flatiron `"flatiron_pdmk"` /
    `"flatiron_bdmk"` bridges).
- **Precomputed, symmetry-reduced near-field tables** (target-grouped Duffy
  quadrature and fast separable windowed RKE assembly for Helmholtz, Yukawa,
  and complex damped waves) stored in compact SQLite v5.0 caches.
- **Broad PDE support**: Laplace, Helmholtz (real wavenumber in
  `VolumePotentialSource`; complex damped wavenumbers via low-level windowed
  RKE tables), Yukawa, Biharmonic, Stokes, Kelvin (elasticity), Biot–Savart,
  Maxwell, 2D Cahn–Hilliard, RBFs, and the fractional Laplacian, plus arbitrary
  `sumpy` kernels via `VolumePotentialSource`.

## Quick start

```python
import numpy as np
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

Install a tagged release from GitHub (or `@main`):

```bash
uv pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"
# Optional CPU Fortran far-field backend (requires Fortran + OpenMP):
uv pip install "volumential[fmmlib] @ git+https://github.com/xywei/volumential@v2026.1"
```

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
- [User guide][docs-user-guide] — Pytential interop, DMK & Box-DMK solvers, volume-FMM workflow, choosing a wrangler, windowed RKE tables, orbit symmetry, table build routing, derivatives, fractional Laplacian, and supported kernels
- [API reference][docs-api] — pipeline-grouped module map and per-module reference
- [Design notes][docs-design-notes] — windowed singular channels and ORBIT canonicalization
- [Benchmarks & reproducibility][docs-benchmarks] — measurement rules and tables
- [Development][docs-development] — contributing, [test tiers][docs-testing], CI, and releases ([Changelog][docs-changelog])

Build locally with `uv sync --extra test --extra doc` and
`sphinx-build -W --keep-going -n -b html doc/source doc/build/html`.

## Repository layout

- `volumential/` — layered library source:
  - `kernels/` — free-space kernels, Gaussian fixtures, symmetry & scaling rules
  - `mesh/` — box meshes, adaptive `BoxTree` (`adapt_boxtree`), barycentric Lagrange & Loopty interpolation
  - `tables/` — target-grouped Duffy & separable windowed RKE builders, ORBIT canonicalization, Loopty List 1 evaluator, SQLite v5.0 cache
  - `fmm/` — volume FMM driver (`drive_volume_fmm`, `make_volume_fmm_wrangler`), `sumpy` / `pyfmmlib` / Flatiron backends, List 4 upsampling, PDE-conforming engine
  - `dmk/` — boxtree-native OpenCL DMK, table-free Box-DMK, and optional Flatiron `dmk`/`BoxDMK` bridges
  - `source.py` — `VolumePotentialSource`, `V`, and `create_array_context`
  - `extensions/` — function extension and regularized mixed 2D derivative helpers
- `test/` — tiered pytest suite (`pytest`, `--longrun`, `--full-accuracy`)
- `examples/` — maintained end-to-end scripts (10 `.py`) and tutorials (3 `.ipynb`)
- `doc/` — Sphinx documentation site
- `DEVELOPMENT.md` — maintainer workflow, dependency pins, and release process
- `ruff.toml` — single lint configuration

## AI-assisted development

Parts of this codebase, its tests, and its documentation were written or
revised with AI assistance; see [AI-assisted development][docs-ai].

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
