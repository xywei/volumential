# Installation

Core Volumential (`loopty>=0.19.0`, `modepy>=2026.1`, `numpy`, `scipy`) and the
optional `fmmlib` (`pyfmmlib>=2026.1`) and `benchmark` (`mpmath`) extras are
100% PyPI-installable. The optional OpenCL/GPU and `inducer` BIE extras
(`gpu`, `bie`, `inducer`) depend on upstream `inducer` packages whose tested
commits are pinned in `[tool.uv.sources]` of `pyproject.toml`. For a full
development environment, `pyproject.toml` plus
[uv](https://docs.astral.sh/uv/) are the source of truth for dependency
resolution, and `uv.lock` records the exact resolution an environment was
built from — those pinned commits, and a version and artifact hashes for each
dependency that comes from PyPI. `DEVELOPMENT.md` at the repository root
carries the same recipe in the form a maintainer runs it; this page is the
version a new user needs.

## Install a release

Install core Volumential (CPU/native FMM, OMG-BIE, DMK, and CLI) directly from
PyPI:

```bash
pip install volumential
uv pip install volumential
```

Optional PyPI extras install the same way:

```bash
pip install "volumential[fmmlib]"      # adds pyfmmlib>=2026.1
pip install "volumential[benchmark]"   # adds mpmath
```

You can also install directly from a Git release tag (`@v<version>`), `@main`,
or `@<commit>`:

```bash
pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"
uv pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"
```

Core dependencies (`loopty>=0.19.0`, `modepy>=2026.1`, `numpy`, `scipy`) and
the `fmmlib` (`pyfmmlib>=2026.1`) and `benchmark` (`mpmath`) extras resolve
directly from PyPI without requiring `git` or an OpenCL stack.

To enable the optional OpenCL/GPU and `inducer` BIE extras (`gpu`, `bie`,
`inducer`, plus the full `test` and `doc` suites), clone the repository and
install with `uv sync` (see [Install](#install) below). `[project.optional-dependencies]`
uses plain PEP 508 package names (zero `git+` direct references) so
distributions upload cleanly to PyPI, while `[tool.uv.sources]` and `uv.lock`
pin the tested `inducer` Git commits (`arraycontext`, `boxtree`,
`gmsh_interop`, `loopy`, `meshmode`, `pymbolic`, `pytential`, `pytools`,
`sumpy`) because `pytential` has no installable PyPI release and `sumpy`,
`boxtree`, `meshmode`, and `arraycontext` only have older releases on PyPI
([#211](https://github.com/xywei/volumential/issues/211)). Those optional
`inducer` extras need:

- **`git`**, to clone each pinned dependency;
- **a C compiler**, for the extension `pytential` builds;
- an **OpenCL runtime**: the conda-forge environment of
  [Install](#install) below provides PoCL, and a vendor ICD works too.

`pyopencl` comes from PyPI's wheel (`pyopencl>=2026.1.4`), which brings its
own ICD loader. On Linux that loader reads `/etc/OpenCL/vendors` unless
`OCL_ICD_VENDORS` names another directory, so to use conda-forge's PoCL, point
it at the conda environment:
`export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"`. On macOS the
wheel links Apple's OpenCL framework, which cannot load PoCL. To use PoCL
there, build `pyopencl` from source in a conda environment that has
`libopencl-devel` (`--no-binary pyopencl` for `pip` and `uv pip`,
`--no-binary-package pyopencl` for `uv sync`): it then links that
environment's ICD loader, which finds the environment's PoCL. conda-forge's
own `pyopencl` is built that way, but conda-forge has no `2026.1.4` yet, so
syncing the optional `gpu`/`inducer` extras replaces it with the wheel.

Each release is published to PyPI and attached to a matching GitHub Release.
The rest of this page builds a full development environment from a clone, which
is also the recipe for any environment that produces evidence.

## Prerequisites

- Python **3.12** or **3.13** (`requires-python = ">=3.12,<3.14"`, matching
  `loopty>=0.19.0`). Python 3.12 is the version CI tests.
- For a pure-PyPI CPU install (`pip install volumential`), no OpenCL runtime
  or `git` checkout is required (a C compiler is used when JIT-compiling native
  Loopty C kernels).
- For the full development environment and optional `gpu` / `bie` / `inducer`
  extras:
  - An **OpenCL runtime**. [PoCL](https://portablecl.org/) is the default tested
    backend; a vendor ICD (CUDA, ROCm) works too.
  - **`uv`**.
  - **`micromamba`** (or `conda`/`mamba`), which is how this recipe provides the
    OpenCL runtime. Skip it only if the host already has a working ICD and a
    3.12 interpreter, in which case create the environment however you normally
    would and pick the recipe up at the `git clone`.
  - **`git` and a C compiler**: the pinned `inducer` dependencies are cloned,
    and `pytential` builds a C extension.
- **A Fortran compiler with OpenMP** (`gfortran`), only if building `pyfmmlib`
  from source on a platform without PyPI or conda-forge wheels (Linux x86_64
  PyPI wheels include OpenMP and need no Fortran compiler).

## Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
"${SHELL}" <(curl -L micro.mamba.pm/install.sh)      # if micromamba is absent
```

The OpenCL runtime is easiest to obtain from conda-forge, so create the base
environment there and let `uv` fill in the rest:

```bash
micromamba create -n volumential-dev -c conda-forge -c nodefaults \
  python=3.12 pocl scipy numpy

eval "$(micromamba shell hook -s bash)"   # once per shell, if not shell-init'd
micromamba activate volumential-dev
export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"

git clone --filter=blob:none https://github.com/xywei/volumential.git
cd volumential
uv sync --extra test --extra doc
```

:::{tip} Fast first-time clone
The repository history includes older binary assets, so a partial or shallow
clone avoids downloading unnecessary blobs on first checkout:

- **Contributors** (full Git history, fetches old blobs lazily only if needed):

  ```bash
  git clone --filter=blob:none https://github.com/xywei/volumential.git
  ```

- **Quick local installs or CI** (smallest download, `HEAD` commit only):

  ```bash
  git clone --depth=1 https://github.com/xywei/volumential.git
  ```

  Note that `--depth=1` omits historical commits such as `7c75ed1` required by
  the `git archive` boxtree traversal regression check later on this page
  (which is required before using the environment for validation/evidence
  runs); use `--filter=blob:none` above (or fetch commit `7c75ed1` explicitly)
  when running that check.
:::

Three lines there are load-bearing, and they fail differently if you skip
them: without the `eval`, `micromamba activate` fails at once because the
shell function does not exist yet; without `UV_PROJECT_ENVIRONMENT`, `uv`
fails quietly and installs into a checkout-local `.venv` instead; without
`OCL_ICD_VENDORS`, `pyopencl` looks for platforms in `/etc/OpenCL/vendors`
and not in the environment, so it finds the host's ICDs, if any, rather than
the environment's PoCL, or fails with `PLATFORM_NOT_FOUND_KHR`.

The environment carries PoCL but not `pyopencl`: `uv sync` installs the
`pyopencl` that `uv.lock` records, `2026.1.4`, from PyPI, and would replace a
conda-forge one anyway, since conda-forge has nothing that recent yet. PyPI's
wheel brings its own ICD loader, which is what `OCL_ICD_VENDORS` steers. On
macOS that wheel links Apple's OpenCL framework instead, which cannot load
PoCL, so add `libopencl-devel` to the environment and sync with
`--no-binary-package pyopencl`, which builds it against the environment's ICD
loader (see [Install a release](#install-a-release)).

`micromamba activate` is a shell function, not a binary, so a fresh shell has
to evaluate the hook before it exists. `micromamba shell init -s bash` makes it
permanent; the `eval` line above is the per-shell form.

`UV_PROJECT_ENVIRONMENT` is what makes `uv` use the conda environment as the
project environment. Activating conda sets `CONDA_PREFIX`, not `VIRTUAL_ENV`,
and `uv`'s `--active` flag keys on `VIRTUAL_ENV` — so `uv sync --active` inside
an activated conda environment does **not** target it: it creates `.venv` in
the checkout and installs there, and every later `uv run` uses that same
`.venv`. The result builds and imports, and has none of the conda-provided
OpenCL runtime this recipe exists to supply. Export the variable once after
activating and both `uv sync` and `uv run` do the right thing.

## Why the dependencies come from Git

`pyproject.toml` keeps both core dependencies (`loopty>=0.19.0`,
`modepy>=2026.1`, `numpy`, `scipy`) and `[project.optional-dependencies]` free
of `git+` direct references so built wheels and sdists upload cleanly to PyPI.
The tested commits for the optional `inducer` extras (`gpu`, `bie`, `inducer`)
are pinned in `[tool.uv.sources]` and locked in `uv.lock`: `arraycontext`,
`boxtree`, `gmsh_interop`, `loopy`, `meshmode`, `pymbolic`, `pytential`,
`pytools`, and `sumpy`. **`modepy`, `pyopencl`, and `pyfmmlib` are not
Git-pinned** — they resolve from PyPI (`modepy>=2026.1`, `pyopencl>=2026.1.4`,
and `pyfmmlib>=2026.1`), and `uv.lock` pins exact releases rather than commits,
so those are the versions an audit of an evidence environment should expect to
find; so do `cgen`, `genpy` and `islpy`, which Volumential only needs through
the packages above. These upstream `inducer` projects release rarely, and older
released wheels have shipped defects that corrupt results *silently*, which is
a different and worse failure than a crash.

The specific one that matters here: `boxtree` must be at or after the upstream
commit that fixed `refine_and_coarsen_tree_of_boxes` (parent/child id remapping
after the level reorder, the tile-versus-repeat parent assignment, and an
`np.inf` sentinel on an integer array). Anything older — the `2024.10` wheel
included — silently corrupts List 1 neighbour lists on reordered adaptive
trees. Do not substitute PyPI wheels in an environment that produces evidence,
and capture the locked commits in the metadata of any promoted result.

A patch that exists only inside one environment's `site-packages` is an
incident to remediate, never a fix: patches belong upstream, on a tracked fork
branch, or vendored and committed.

## The FMMLib backend

From PyPI:

```bash
pip install "volumential[fmmlib]"
```

Or in a development checkout synced with `uv`:

```bash
uv sync --extra test --extra doc --extra fmmlib
```

`uv sync` is an *exact* sync unless `--inexact` is passed: it uninstalls
whatever the requested set does not include. Naming only `--extra fmmlib` would
therefore remove the `test` and `doc` extras installed above, `pytest`
included, so list every extra you want in the environment on each sync (or add
`--inexact` when keeping additional conda-installed packages).

The `fmmlib` extra requires `pyfmmlib>=2026.1` from PyPI. `2026.1` is the
first release with both the restored OpenMP feature option
([inducer/pyfmmlib#93](https://github.com/inducer/pyfmmlib/pull/93)) and the
batched `{l,h}{2,3}dformmp_imany` wrappers
([inducer/pyfmmlib#94](https://github.com/inducer/pyfmmlib/pull/94));
earlier releases, `2024.1.1` included, have neither. PyPI provides Linux x86_64
wheels for `pyfmmlib>=2026.1` that carry the batched wrappers and link
`libgomp` (no Fortran compiler required), and conda-forge also provides
`2026.1`. On platforms without a prebuilt wheel, installing from the sdist
builds `pyfmmlib` from source and needs a Fortran compiler with OpenMP
(`gfortran`); `meson-python` and `ninja` come from build isolation. The
`openmp` feature option defaults to `auto`, so a host without a usable OpenMP
toolchain builds a serial `pyfmmlib` without complaint, which the check below
catches.

Verify the installation before trusting any FMMLib timing —
`FPNDFMMLibExpansionWrangler` falls back to the serial per-box path *without
complaining* when the batched entry points are missing, so a mis-provisioned
environment is correct but slow:

```bash
# Batched wrappers present.  The backend picks {l,h}{2,3}dformmp_imany from the
# equation and the dimension, so check all four: a successful 3D Laplace import
# does not rule out a 2D or Helmholtz fallback.  This covers charge sources
# only.
python -c "from pyfmmlib import \
    h2dformmp_imany, h3dformmp_imany, l2dformmp_imany, l3dformmp_imany"
# Dipole sources (a DirectionalSourceDerivative kernel, i.e. a dipole_vec)
# take a different P2M wrapper, {l,h}{2,3}dformmp_dp_imany, and fall back to
# the per-box routine just as silently when it is absent.  pyfmmlib 2026.1
# generates both families, so an import failure here means
# the dipole P2M will run per box, not that the charge path is broken.
python -c "from pyfmmlib import \
    h2dformmp_dp_imany, h3dformmp_dp_imany, \
    l2dformmp_dp_imany, l3dformmp_dp_imany"
python - <<'PY'
import pathlib
import platform
import subprocess

import pyfmmlib

so = next(pathlib.Path(pyfmmlib.__file__).parent.glob("_internal*.so"))
print(so)
if platform.system() == "Darwin":
    # macOS has no ldd, and the OpenMP runtime is libomp rather than libgomp.
    subprocess.run(["otool", "-L", str(so)], check=True)
else:
    subprocess.run(["ldd", str(so)], check=True)
PY
```

Expect a line for *an* OpenMP runtime: `libgomp` for a GCC build, `libomp`
for Clang (the usual case on macOS, and a possible one on Linux), `libiomp`
for Intel. The name follows the compiler, not the operating system, so do not
read a missing `libgomp` on Linux as a missing OpenMP. A missing runtime and
an unavailable `ldd` look the same otherwise, which is why the check branches
instead of assuming Linux.

Batched P2M is bit-identical to the per-box path and GEMM L2P agrees at
roundoff (`test/test_fmmlib_batched_stages.py`), so adopting them needs no
accuracy re-measurement — but any FMMLib-stage *timing* narrative must be
re-measured after adoption.

## Verify the environment

### Imports and quick tests

These need `UV_PROJECT_ENVIRONMENT` exported, as above — `uv run` otherwise
creates and uses `.venv` rather than the conda environment.

```bash
uv run pytest -q test/test_import.py
uv run pytest -q test/test_public_surface.py
uv run pytest -q test/test_duffy_tanh_sinh.py
```

### The traversal check

Run this once after creating an environment, and again after any inducer-stack
update, *before* the environment is used for evidence. The driver that builds
the graded 3D case `(q_order, initial levels, adapt steps) = (3, 4, 3)` and
reports its List 1 diagnostics left the tree with the rest of the benchmark
drivers ({doc}`../benchmarks/index`), but it is one `git archive` away:
`7c75ed1` is the last revision of `main` that carries it, and it imports only
its sibling `adaptive_timing.py` besides the installed library.

```bash
mkdir -p build/traversal-check
git archive 7c75ed1 benchmarks | tar -x -C build/traversal-check
python build/traversal-check/benchmarks/adaptive_timing_3d.py --mode full \
  --out build/traversal-check/adaptive-timing-3d.csv
```

In the `laplace3d-q3-l4-a3` row of that CSV, `cross_level_list1_fraction` must
equal `0.16588653810147913`, that is `n_cross_level_list1_interactions` =
`3544` out of `n_list1_interactions` = `21364`. A different value means the
tree-of-boxes refinement is the broken one: stop and re-provision. The driver
also fails loudly if the adaptive tree comes out uniform, unbalanced, or free
of cross-level List 1 work; that is the same verdict.

This check is the reason the Git pins above are not optional. It is cheap,
it is decisive, and skipping it is how a corrupted neighbour list reaches a
plot.

## Next

- {doc}`first-volume-potential` — a volume potential in about twenty lines.
- {doc}`device-selection` — make sure the run lands on the device you meant.
- `DEVELOPMENT.md` and {doc}`../development/index` — the maintainer-facing
  version of all of the above, plus lint, types and the test tiers.
