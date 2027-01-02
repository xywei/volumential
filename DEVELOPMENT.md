# Development Guide

`pyproject.toml` + `uv.lock` are the source of truth for dependencies (Python
3.12 and 3.13 are supported via `requires-python = ">=3.12,<3.14"`; CI tests
3.12). For full installation, fast git clones (`--filter=blob:none` /
`--depth=1`), OpenCL ICD discovery (Linux/macOS/NixOS), and `pyfmmlib` OpenMP
verification, see [Installation](doc/source/getting-started/installation.md).

## Local environment

```bash
micromamba create -n volumential-dev -c conda-forge -c nodefaults \
  python=3.12 pocl scipy numpy
eval "$(micromamba shell hook -s bash)" && micromamba activate volumential-dev
export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
export PYOPENCL_CTX=portable:0
export PYOPENCL_TEST=portable:0

# uv sync is exact: list every extra you need together (add --extra fmmlib if desired).
uv sync --extra test --extra doc
```

Without `UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"`, `uv` creates a `.venv`
without conda's PoCL runtime.

## Dependency pins

Core dependencies (`loopty>=0.22.0`, `lanky>=0.19.0`, `modepy>=2026.1`, `numpy`, `scipy`) and
optional PyPI extras (`fmmlib` via `pyfmmlib>=2026.1`, `benchmark` via
`mpmath`) resolve directly from PyPI. The optional `inducer` GPU/BIE stack
(`arraycontext`, `boxtree`, `gmsh_interop`, `loopy`, `meshmode`, `pymbolic`,
`pytential`, `pytools`, `sumpy`) is pinned to tested Git commits in
`[tool.uv.sources]` of `pyproject.toml` (keeping `[project]` free of `git+`
direct references so built wheels and sdists remain PyPI-publishable, while
`uv sync` installs the pinned commits because older PyPI wheels ship silent
adaptive-tree bugs).

Bump pins and relock with `.github/scripts/bump_git_pins.py`:

```bash
python .github/scripts/bump_git_pins.py --dry-run
python .github/scripts/bump_git_pins.py [pkg ...]
```

Commit `pyproject.toml` and `uv.lock` together. The weekly `Testing (Linux,
dependency heads)` job in `CI Full` tests upstream heads continuously without
touching `main`.

### Post-provisioning traversal sanity check

After provisioning a new environment or bumping `boxtree`, verify the graded 3D
List 1 count (`cross_level_list1_fraction == 0.16588653810147913`, i.e. 3,544
of 21,364 interactions) using the archived driver at `7c75ed1`:

```bash
mkdir -p build/traversal-check
git archive 7c75ed1 benchmarks | tar -x -C build/traversal-check
python build/traversal-check/benchmarks/adaptive_timing_3d.py --mode full \
  --out build/traversal-check/adaptive-timing-3d.csv
```

## Lint, architecture, types, tests, and docs

```bash
# Lint (ruff.toml is the single config; CI runs unpinned ruff + fatal-error check)
uvx ruff check
uvx ruff check --select E9,F63,F7,F82 volumential/ test/ examples/
uvx typos --config .typos.toml .github/workflows .github/scripts volumential README.md DEVELOPMENT.md pyproject.toml

# Type check
uvx basedpyright -p pyproject.toml --level error

# Loopty & architecture layering check (also its own CI job)
uv run pytest -vv test/test_architecture_and_loopty.py

# Tests (pytest config lives in pyproject.toml; never add pytest.ini)
uv run pytest -q                                     # default PR suite
uv run --with pytest-xdist pytest -q -n 4            # parallel PR suite
uv run pytest --longrun                              # long-running quadrature checks
uv run pytest -m full_accuracy --full-accuracy       # full-accuracy tier

# Documentation & coverage (all run in CI on every PR)
sphinx-build -W --keep-going -n -b html doc/source doc/build/html
sphinx-build -q -W --keep-going -b coverage doc/source doc/build/coverage
sphinx-build -b linkcheck doc/source doc/build/linkcheck
interrogate -v volumential
sphinx-autobuild --watch examples doc/source doc/build/html
```

CI helper scripts live exclusively under `.github/scripts/`
(`bump_git_pins.py` and `validation_report.py`). See
[doc/source/development/](doc/source/development/index.md) for test tiers, CI
workflows, gallery asset policy, and contribution guidelines.

## Remote compute

Run heavier numerical experiments on an idle shared compute host using explicit
thread caps (`OMP_NUM_THREADS`, `POCL_MAX_PTHREAD_COUNT`) under `tmux` + `nice`.
Never commit hostnames, usernames, remote paths, or load figures to the
repository or published artifacts (see
[Benchmarks and reproducibility](doc/source/benchmarks/index.md)).

## Releasing

Releases are Git tags `v<year>.<n>` published as GitHub Releases via
`.github/workflows/publish.yml` (PyPI rejects distributions with direct Git
dependencies):

1. Update `version` in `pyproject.toml`, `VERSION` / `VERSION_STATUS` in
   `volumential/version.py`, and `doc/source/changelog.md` (see
   [doc/source/development/releases.md](doc/source/development/releases.md)).
2. Merge to `main`.
3. Tag and push: `git tag -a v2026.2 -m "volumential 2026.2" && git push origin v2026.2`.
