# Volumential

[![CI](https://github.com/xywei/volumential/actions/workflows/ci.yml/badge.svg)](https://github.com/xywei/volumential/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)

Volumential (**VOLUME** pote**NTIAL**) evaluates volume potentials over
box-shaped domains with the Fast Multipole Method (`fpnd`): well-separated far
fields use particle FMM expansions (`sumpy` or `pyfmmlib`), while singular and
near-singular List 1 interactions use precomputed, hyperoctahedrally
symmetry-reduced tables evaluated via CPU tiled BLAS GEMM or GPU OpenCL CSR.

Supports Laplace, Helmholtz (real & complex), Yukawa, Biharmonic, Stokes,
Kelvin, Biot–Savart, Maxwell, Cahn–Hilliard, RBFs, and the fractional Laplacian
on uniform and 2:1-balanced adaptive trees in 2D and 3D.

## Quick start

Install a tagged release from GitHub (or `@main`):

```bash
uv pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"
# Optional CPU Fortran far-field backend (requires Fortran + OpenMP):
uv pip install "volumential[fmmlib] @ git+https://github.com/xywei/volumential@v2026.1"
```

For local development with PoCL OpenCL (see [Installation][docs-install] for
macOS, NixOS, GPU, and `pyfmmlib` verification):

```bash
micromamba create -n volumential-dev -c conda-forge -c nodefaults \
  python=3.12 pocl scipy numpy
eval "$(micromamba shell hook -s bash)" && micromamba activate volumential-dev
export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
git clone https://github.com/xywei/volumential.git && cd volumential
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
- [Examples & gallery][docs-examples] — full-settings figures, notebooks, and run commands
- [User guide][docs-user-guide] — volume-FMM workflow, choosing a wrangler, windowed RKE tables, orbit symmetry, table build routing, derivatives, fractional Laplacian, and supported kernels
- [API reference][docs-api] — pipeline-grouped module map and per-module reference
- [Design notes][docs-design-notes] — windowed singular channels and ORBIT canonicalization
- [Benchmarks & reproducibility][docs-benchmarks] — measurement rules and tables
- [Development][docs-development] — contributing, [test tiers][docs-testing], CI, and releases ([Changelog][docs-changelog])

Build locally with `uv sync --extra test --extra doc` and
`sphinx-build -W --keep-going -n -b html doc/source doc/build/html`.

## Repository layout

- `volumential/` — library source (`wranglers/`, tables, RKE, symmetry, geometry, FMM driver)
- `test/` — tiered pytest suite (`pytest`, `--longrun`, `--full-accuracy`)
- `examples/` — maintained end-to-end scripts and notebooks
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
