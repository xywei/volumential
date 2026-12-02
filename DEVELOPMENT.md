# Development Environment

`pyproject.toml` + `uv` are the source of truth for dependency resolution.
`pyproject.toml` pins each dependency that comes from Git to a commit, and
`uv.lock` records the exact resolution an environment was built from: those
same commits, and a version and artifact hashes for each dependency resolved
from PyPI.

## Supported Setup

- Python: `3.12` (the version CI tests; see the note below)
- OpenCL runtime: required (`pocl` is the default tested backend)
- Package manager: `uv`
- `git` and a C compiler: required, since the pinned dependencies are cloned
  and `pytential` builds a C extension
- A Fortran compiler with OpenMP (`gfortran`): only for the `fmmlib` extra,
  which builds `pyfmmlib` from its Git pin (meson-python and ninja come from
  build isolation)

`requires-python` in `pyproject.toml` is still `>=3.11`, and nothing in
Volumential itself needs 3.12. CI pins 3.12 because that is the environment
the suite is exercised in. The original reason was harder than that: `loopy`
imported `override` from the standard-library `typing` module, which gained it
only in 3.12, so `import loopy` failed outright under 3.11. At the `loopy`
commit `pyproject.toml` currently pins, that import comes from
`typing_extensions`, so 3.11 is untested rather than known-broken -- but
nothing runs it, so do not provision an evidence environment on it without
re-measuring.

## Local Setup

1. Install `uv`:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Create and activate an environment that includes OpenCL runtime support.
   Using micromamba is recommended:

   ```bash
   micromamba create -n volumential-dev -c conda-forge -c nodefaults \
     python=3.12 pocl scipy numpy
   eval "$(micromamba shell hook -s bash)"   # unless the shell is init'd
   micromamba activate volumential-dev
   export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
   export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
   ```

   `micromamba activate` is a shell function, so a shell that has not been
   `micromamba shell init`-ed needs the hook first, or activation fails.

   The environment provides PoCL, not `pyopencl`: `uv sync` installs the
   `pyopencl` `uv.lock` records from PyPI (conda-forge has nothing as recent
   as the `2026.1.4` floor yet, so a conda-forge one would be replaced
   anyway). That wheel's ICD loader reads `/etc/OpenCL/vendors` unless
   `OCL_ICD_VENDORS` says otherwise; see
   [OpenCL ICD discovery](#opencl-icd-discovery), which also covers macOS.

   `UV_PROJECT_ENVIRONMENT` is what makes `uv` use the conda environment.
   Activating conda sets `CONDA_PREFIX`, not `VIRTUAL_ENV`, and `uv --active`
   keys on `VIRTUAL_ENV` -- so `uv sync --active` inside an activated conda
   environment creates `.venv` in the checkout and installs there instead, and
   every later `uv run` uses that `.venv`. The result imports fine and has none
   of the conda-provided OpenCL runtime.

3. Sync project dependencies:

   ```bash
   uv sync --extra test --extra doc
   ```

4. Run targeted checks. These need the `UV_PROJECT_ENVIRONMENT` export of
   step 2; without it `uv run` uses the project's own `.venv`:

   ```bash
   uv run pytest -q test/test_import.py
   uv run pytest -q test/test_public_surface.py
   uv run pytest -q test/test_duffy_tanh_sinh.py
   ```

## Dependency Provisioning Rules

These rules exist because released wheels of the scientific stack have shipped
defects that corrupt results *silently*. They apply to every environment that
produces evidence, local or remote.

### Inducer stack pinned to Git commits

Most of the `inducer` stack releases rarely, and `pytential` not at all, so
`pyproject.toml` declares those dependencies as direct references pinned to a
commit, `name @ git+https://github.com/inducer/<repo>.git@<commit>`:
`arraycontext`, `boxtree`, `loopy`, `meshmode`, `modepy`, `pymbolic`,
`pytential`, `pytools` and `sumpy`, `gmsh_interop` in the `test` and
`gmsh_support` extras, and `pyfmmlib` in the `fmmlib` extra, at the commit of
its `v2026.1` tag. `uv.lock` records the same commits. The pins are part of
the package metadata, so every install gets them: `uv sync`,
`pip install -e .`, and `pip install` of a release tag (see
[Releasing](#releasing)). Everything else resolves from PyPI, and `uv.lock`
pins a release: `pyopencl` (`2026.1.4`, the floor `pyproject.toml` sets), and
the inducer packages Volumential only needs through others (`cgen`, `genpy`,
`islpy`), so run metadata records their versions rather than commits. Do
not swap the pinned packages for PyPI wheels in an experiment environment,
and capture the pinned commits in the run metadata of any promoted result.

There is no `[tool.uv.sources]` table, and there must not be one for a pinned
package: uv lets such a source override the direct reference without a
warning (0.12.17 does), so `uv lock`, `uv sync` and `uv pip install` would all
take the source's branch head and ignore the pin, while pip honoured it.

`boxtree` in particular must be at or after the upstream commit that fixed
`refine_and_coarsen_tree_of_boxes` (parent/child id remapping after the level
reorder, the tile-vs-repeat parent assignment, and an `np.inf` sentinel on an
integer array). Anything older -- including the `2024.10` wheel -- silently
corrupts List 1 neighbor lists on reordered adaptive trees. A patch that only
exists inside one environment's `site-packages` is an incident to remediate,
never a fix: patches belong upstream, on a tracked fork branch, or vendored and
committed.

### Moving the pins

`scripts/bump_git_pins.py` moves the pins and relocks:

```bash
python scripts/bump_git_pins.py --dry-run         # print the moves, write nothing
python scripts/bump_git_pins.py                   # every pin to its repository's head
python scripts/bump_git_pins.py sumpy pytential   # only these two
python scripts/bump_git_pins.py loopy=<commit>    # loopy to a given commit
```

It asks `git ls-remote` for the head of each repository's default branch,
rewrites the pins in `pyproject.toml`, runs `uv lock`, and prints a compare
link for every pin it moved. `uv lock` resolves the new commits and whatever
they require, and otherwise keeps the locked versions. Commit `pyproject.toml`
and `uv.lock` together in a pull request of their own: its CI installs the new
pins and runs the suite on them, which is the check that decides the bump.
Then run the traversal check below in an environment synced to the new lock,
before it produces evidence. `--no-lock` rewrites `pyproject.toml` only.

Nobody has to bump to find out whether a bump would break. Every week, the
`Testing (Linux, dependency heads)` job of `CI Full` moves every pin to its
head with `--no-lock`, `pyfmmlib`'s included, installs (building `pyfmmlib`'s
head), and runs the pull-request suite; its summary lists the commits it
tested. A failure there is the next bump's problem,
found before anyone tries it, and the pins on `main` are unaffected.

### pyfmmlib with OpenMP and the batched P2M wrappers

The FMMLib backend needs a `pyfmmlib` with both the restored OpenMP feature
option (inducer/pyfmmlib#93) and the batched `{l,h}{2,3}dformmp_imany`
wrappers (inducer/pyfmmlib#94). `2026.1` is the first release that has them;
releases before it, `2024.1.1` included, have neither. The `fmmlib` extra
pins `pyfmmlib` to the commit of its `v2026.1` tag, `c168359a`, as a direct
reference like the inducer packages above, so the extra builds it from
source: that needs a Fortran compiler with OpenMP (`gfortran`), and
meson-python and ninja come from build isolation.

```bash
uv sync --extra test --extra doc --extra fmmlib
```

`uv sync` is an exact sync, so naming only `--extra fmmlib` uninstalls the
`test` and `doc` extras: list every extra the environment needs on each sync.

Since #135 the extra has taken `pyfmmlib` from Git; `uv.lock` pinned a commit
of upstream `main` until the pin moved into `pyproject.toml`, and `v2026.1` is
that commit plus a version bump and a CI change. The `openmp` feature option
defaults to `auto`, so a host with a usable OpenMP toolchain needs no extra
build flag, and a host without one builds a serial `pyfmmlib` without
complaint — the `ldd` check below is what confirms OpenMP took.

Without a Fortran compiler, leave the extra out and install `pyfmmlib`
`2026.1` or later from PyPI's wheels (Linux x86_64; they carry all eight
batched wrappers, charge and dipole, and link `libgomp`) or from conda-forge,
then `uv sync --inexact`, or the next exact sync uninstalls it. Asking for
the extra as well does not help: pip reads the pin's metadata first, which
runs `pyfmmlib`'s meson configure step and fails without a Fortran compiler
(with one, pip keeps an installed `2026.1` instead of building the pin), and
uv replaces an installed release with a build of the pin.

Verify the build before trusting FMMLib timings -- `FPNDFMMLibExpansionWrangler`
falls back to the serial per-box path without complaining when the batched
entry points are missing, so a mis-provisioned environment is correct but slow:

```bash
# Batched wrappers present.  The backend selects {l,h}{2,3}dformmp_imany from
# the equation and dimension, so check all four.  Charge sources only.
python -c "from pyfmmlib import \
    h2dformmp_imany, h3dformmp_imany, l2dformmp_imany, l3dformmp_imany"
# Dipole sources (a DirectionalSourceDerivative kernel, i.e. a dipole_vec) go
# through {l,h}{2,3}dformmp_dp_imany instead, with the same silent per-box
# fallback when it is missing.  The pinned pyfmmlib generates both families,
# so an import failure here means a per-box dipole P2M, not a broken build.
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
    # macOS has no ldd; otool -L is the equivalent.
    subprocess.run(["otool", "-L", str(so)], check=True)
else:
    subprocess.run(["ldd", str(so)], check=True)
PY
```

Expect a line for *an* OpenMP runtime, and accept any of them: the name
follows the compiler, not the operating system -- `libgomp` for a GCC build,
`libomp` for Clang (the usual case on macOS, and a possible one on Linux),
`libiomp` for Intel. A Linux build that shows `libomp` is a working OpenMP
build, not a mis-provisioned one; only the absence of any OpenMP runtime is.
`doc/source/getting-started/installation.md` states the same rule.

Batched P2M is bit-identical to the per-box path and GEMM L2P agrees at
roundoff (`test/test_fmmlib_batched_stages.py`), so adopting them needs no
accuracy re-measurement -- but any FMMLib-stage *timing* narrative must be
re-measured after adoption.

### Traversal sanity check after provisioning

Run this once after creating an environment and after any inducer-stack update,
before the environment is used for evidence. The driver that builds the graded
3D case `(q_order, initial levels, adapt steps) = (3, 4, 3)` and reports its
List 1 diagnostics left the tree with the rest of the benchmark drivers
([benchmarks and reproducibility](doc/source/benchmarks/index.md)), but it is
one `git archive` away: `7c75ed1` is the last revision of `main` that carries
it, and it imports only its sibling `adaptive_timing.py` besides the installed
library.

```bash
mkdir -p build/traversal-check
git archive 7c75ed1 benchmarks | tar -x -C build/traversal-check
python build/traversal-check/benchmarks/adaptive_timing_3d.py --mode full \
  --out build/traversal-check/adaptive-timing-3d.csv
```

In the `laplace3d-q3-l4-a3` row of that CSV, `cross_level_list1_fraction` must
equal `0.16588653810147913`, i.e. `n_cross_level_list1_interactions` = `3544`
out of `n_list1_interactions` = `21364`. A different value means the
tree-of-boxes refinement is the broken one; stop and re-provision. The driver
also fails loudly if the adaptive tree comes out uniform, unbalanced, or free of
cross-level List 1 work; that is the same verdict.

### Thread caps and run metadata

Set the thread counts explicitly rather than inheriting a host default, and
record the values you used alongside any promoted timing:

```bash
export OMP_NUM_THREADS=1          # FMMLib/OpenMP stages
export POCL_MAX_PTHREAD_COUNT=4   # pocl worker threads
```

Run metadata for a promoted result should carry, at minimum: the pinned
dependency commits (`pyfmmlib`'s, or its version for a release wheel),
`OMP_NUM_THREADS`,
the pocl thread cap, the selected OpenCL platform, and the benchmark
parameters. Keep host-identifying details out of anything published.

### OpenCL ICD discovery

Select the pocl platform explicitly instead of taking whichever platform
enumerates first:

```bash
export PYOPENCL_CTX=portable:0
export PYOPENCL_TEST=portable:0
```

`pyopencl` comes from PyPI's wheel: `uv.lock` records `2026.1.4`, and
conda-forge has nothing that recent yet, so even a conda-forge `pyopencl` is
replaced by the wheel. The wheel brings its own ICD loader. On Linux it reads
`/etc/OpenCL/vendors` unless `OCL_ICD_VENDORS` names another directory, so in
a conda environment point it at the environment's PoCL:

```bash
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
```

Without it, a host with no system ICDs fails with `PLATFORM_NOT_FOUND_KHR`,
and one with them gets those instead of the environment's PoCL. On macOS the
wheel links Apple's OpenCL framework, which cannot load PoCL, so build
`pyopencl` from source there, in an environment that also has
`libopencl-devel`: `uv sync --no-binary-package pyopencl ...`, or
`--no-binary pyopencl` for `uv pip install` and pip. The build links the
environment's ICD loader, as conda-forge's own build does, and that finds
the environment's PoCL. `Testing (macOS)` in `CI Full` installs it this way.

The `portable` match has to be unique. `pip install "pyopencl[pocl]"` puts a
PoCL inside `pyopencl`'s own loader directory, which pip's `pyopencl` wheel
reads whatever `OCL_ICD_VENDORS` says, so with a second PoCL installed there
are two `portable` platforms, and `pyopencl.create_some_context` takes the
last of them while the test parametrization takes the first.

On NixOS, point ICD discovery at a single vendor directory as well; without it
`pyopencl` fails with `PLATFORM_NOT_FOUND_KHR` even when drivers are installed:

```bash
export OCL_ICD_VENDORS=/run/opengl-driver/etc/OpenCL/vendors
export OPENCL_VENDOR_PATH=/run/opengl-driver/etc/OpenCL/vendors
```

## Remote Setup

Heavier numerical experiments belong on a suitable, currently idle remote
machine. Select the host through the private remote-compute tracker; keep host
names, user names, remote paths and load figures out of the repository and out
of any published artifact.

```bash
ssh <remote-host>
git clone <repo-url>
cd volumential
micromamba create -n volumential-dev -c conda-forge -c nodefaults \
  python=3.12 pocl scipy numpy
eval "$(micromamba shell hook -s bash)"
micromamba activate volumential-dev
export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
uv sync --extra test --extra doc
```

The `UV_PROJECT_ENVIRONMENT` export matters as much here as locally, and it is
easier to miss: without it `uv sync` builds a `.venv` beside the checkout, the
run uses that instead of the conda environment, and the missing PoCL runtime
surfaces as a device error hours into a job rather than at provisioning time.

Then run the provisioning checks above on that host before using it for
evidence, and run long jobs under `tmux` with `nice`, logging to a file.

## Lint, Types and Tests

```bash
# Lint: ruff.toml is the single configuration (85 columns, py311).
uvx ruff@0.13.0 check
uvx ruff@0.13.0 check --fix          # fixable rules only; re-read every hunk

# Types: basedpyright, configured in pyproject.toml.
uvx basedpyright -p pyproject.toml --level error

# Tests.
uv run pytest -q                     # default suite
uv run pytest --longrun              # include long-running checks
uv run pytest --full-accuracy        # include the high-cost accuracy markers
```

`ruff.toml` carries a `[lint.per-file-ignores]` baseline of pre-existing
violations so that `ruff check` passes on the tree as it stands. When you clean
a file, delete its baseline entry in the same commit. `ruff format` is not a
gate: adopting it (or the `Q` quote rules) would rewrite most of the tree at
once, so the `[format]` section only records the intended style.

## Documentation

The site is built with Sphinx and `pydata-sphinx-theme`; the `doc` extra
carries everything it needs. The build imports `volumential`, so it needs an
environment with the OpenCL stack (`pyopencl`, `loopy`) installed.

```bash
# uv sync is exact: name every extra the environment needs, or --extra doc
# alone uninstalls the test extra.
uv sync --extra test --extra doc

# The build the Documentation job of CI runs on every pull request: -W makes
# every warning an error, --keep-going reports all of them, -n (nitpicky) is
# what makes an unresolvable cross-reference one.  conf.py sets nitpicky too
# and suppresses no warning class.
sphinx-build -W --keep-going -n -b html doc/source doc/build/html

# External links.  The builder exits non-zero on a broken link by itself;
# linkcheck_ignore in conf.py carries the few hosts that cannot be checked
# from CI, with a reason each.
sphinx-build -b linkcheck doc/source doc/build/linkcheck

# What CI checks and keeps as the docs-coverage artifact.  Two questions.
#
# Is every module, function, class and method of the package on a page
# (properties excepted -- the builder does not inspect them)?  -q is
# load-bearing: an undocumented object is logged at info level unless the app
# is quiet, and only a warning is what -W fails on.  The report lands in
# doc/build/coverage/python.txt, which names the objects that reach no page.
sphinx-build -q -W --keep-going -b coverage doc/source doc/build/coverage

# And does every public object have a docstring?  interrogate answers that
# from the syntax tree, so it needs no OpenCL stack, no import and no Sphinx.
# -v prints the per-file table, -vv names every object it counted and whether
# it is covered.  [tool.interrogate] in pyproject.toml sets what counts as
# public and the fail-under percentage, which is a ratchet.
interrogate -v volumential

# Live preview at http://127.0.0.1:8000, rebuilding on save.  --watch is what
# picks up an edit to a notebook: they live outside doc/source, and the staging
# copy in conf.py only runs when a build starts.
sphinx-autobuild --watch examples doc/source doc/build/html
```

New pages are MyST Markdown (`.md`); the remaining reStructuredText pages are
substantial existing documents kept as they are. `doc/source/development/`
documents the section layout and which section a new page belongs in.

The notebooks under `examples/` are rendered as pages by `myst-nb` and are
**never executed** by the build (`nb_execution_mode = "off"`): they all need a
working OpenCL device, and the two Poisson tutorials run co-refinement studies
far past a documentation build's budget (the Helmholtz one is a smoke-mode
wrapper and is cheap, but a docs build is not where it belongs either). `conf.py` stages a copy of each into
`doc/source/examples/notebooks/` at the start of every build; that directory is
generated and git-ignored. Commit notebooks with their outputs stripped.

`doc/source/api/generated/` is generated -- only that subdirectory.
`sphinx.ext.autosummary` writes one page per module there from the templates in
`doc/source/_templates/autosummary/`, so a new module needs no edit; the
`doc/source/api/index.rst` above it is committed and hand-written. The build is `nitpicky`, which means an
unresolvable cross-reference in a docstring fails it; add an intersphinx
target when the name belongs to a dependency, and a commented
`nitpick_ignore` entry in `doc/source/conf.py` only when a third-party project
publishes no inventory for it.

## Releasing

A release is a Git tag `v<version>`, installed from GitHub. The first is
`2026.1`:

```bash
pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"
uv pip install "volumential @ git+https://github.com/xywei/volumential@v2026.1"
```

Extras go before the `@`: `"volumential[fmmlib] @ git+...@v2026.1"`.
pip or uv builds Volumential from the tag and installs the dependency commits
its `pyproject.toml` pins, the ones `uv.lock` records and CI tested, and
releases from PyPI for everything else, `pyopencl` `2026.1.4` or later among
them. That needs `git`, a C compiler for the extension `pytential` builds, a
Fortran compiler with OpenMP for the `fmmlib` extra, which builds `pyfmmlib`
from its pin (see
[pyfmmlib with OpenMP and the batched P2M wrappers](#pyfmmlib-with-openmp-and-the-batched-p2m-wrappers)
for what to do without one), and, to run anything, an OpenCL runtime as
before: conda-forge's `pocl`, which CI tests, or a vendor ICD (see
[OpenCL ICD discovery](#opencl-icd-discovery), which says how PyPI's
`pyopencl` wheel finds it). Not the PoCL that
`pip install "pyopencl[pocl]"` adds: that is PoCL 3.0, from 2022, which
failed to build some of the suite's kernels on a recent CPU
(`unknown target CPU`).

Releases are not on PyPI. PyPI rejects any distribution whose metadata has a
direct reference (`name @ git+https://...`), pinned or not, in an extra or
not, and the pins above are direct references because `pytential` has no
installable release there and `sumpy`, `boxtree`, `meshmode` and
`arraycontext` only years-old ones (#211).

To check whether the upstream releases can now resolve, run this preflight
from a clean environment with uv configured for public PyPI only:

```bash
set -o pipefail
uv run --script scripts/pypi_candidate_requirements.py --extra test --extra fmmlib |
    uv pip compile --no-config --default-index https://pypi.org/simple --refresh \
        --python-version 3.12 - -o /tmp/volumential-pypi-candidate.txt
```

The helper substitutes registry names for the direct Git pins in the core
and selected extras. The resolver then applies the actual transitive
constraints, independently of the development lock. A missing package such
as `pytential` stops the command. After a successful resolution, install the
candidate requirements into a fresh environment with the OpenCL runtime,
install this checkout there with `uv pip install --no-deps .`, and run the
Linux test suite. This separates availability on PyPI from API compatibility.
The GitHub release workflow continues to use the tested Git pins until a
registry-only distribution passes these checks.

To release:

1. Choose the version: a calendar version like the `inducer` packages use,
   `<year>.<n>` (`2026.1` was the first, then `2026.2`), with a suffix for a
   pre-release (`2026.2a1`, `2026.2rc1`).
2. Set it in both places it is written: `version` in `pyproject.toml`, and
   `VERSION` and `VERSION_STATUS` in `volumential/version.py` (`VERSION_TEXT`
   is built from them).
   The same change gives the release its section in the changelog;
   `doc/source/development/releases.md` lists the pieces.
3. Merge that change to `main`.
4. Tag the merge commit and push the tag, e.g. `git tag -a v2026.2 -m
   "volumential 2026.2"` and `git push origin v2026.2`.

`.github/workflows/publish.yml` then checks that the tag, `pyproject.toml`
and `volumential.version` agree, and stops before building if they do not.
It builds the sdist and the wheel and checks that they are one of each, of
that version, and that `twine check --strict` accepts them. A second job
creates the GitHub Release of the tag with the two files attached, with the
install command in its notes, and marks it as a pre-release when the version
has a pre-release or development segment (`2026.1rc1`, `2026.1.dev1`). The
build runs with read access only; the release job is the only one allowed to
write to the repository, and it runs no checkout or build of its own. The
attached files carry the same pinned metadata as the tag.

The PyPI project keeps its Trusted Publisher for this workflow (owner
`xywei`, repository `volumential`, workflow `publish.yml`, no environment),
so the file name has to stay. Publishing to PyPI again needs plain-name
dependencies, so it waits for releases of the `inducer` packages Volumential
uses that pass the test suite (#211), and for a job that uploads with
`pypa/gh-action-pypi-publish` and alone holds `id-token: write`, as
`publish.yml` had before the switch to GitHub Releases.

## Notes

- Keep local and remote environments on the same Python minor version.
- The pytest configuration is `[tool.pytest.ini_options]` in `pyproject.toml`.
  Do not add a `pytest.ini`: pytest reads that file first and ignores the
  table in `pyproject.toml` whenever both exist.
