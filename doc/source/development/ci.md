# CI and the review bots

Three GitHub Actions workflows and two automated reviewers stand between a
branch and a published site: `CI` gates a pull request, `CI Full` carries the
long jobs on `main`, and `Docs Pages` publishes this site.

## `CI` — pull requests targeting `main`

`.github/workflows/ci.yml` runs on pull requests **whose base is `main`**, on
pushes to `main`, weekly, and on demand. It is the gate; everything in it
should stay bounded in runtime.

The base-branch restriction has a consequence worth stating before the table:
a stacked pull request, which targets its parent branch rather than `main`,
gets **none** of these checks. See
[Stacked pull requests](#stacked-pull-requests).

| Job | What it does |
| --- | --- |
| Changed paths | on a pull request, lists the changed files through the GitHub API and says whether any lies outside `doc/source/` and the top-level Markdown files; the four jobs that install and run the package (type checking, the Loopty gates, the test suite, the example smokes) need it and skip a documentation-only pull request. On pushes, the schedule and manual runs it lets everything run |
| Typos | `crate-ci/typos` over `.github/workflows`, `.github/scripts`, `volumential/`, `README.md`, `DEVELOPMENT.md`, and `pyproject.toml`, configured by `.typos.toml` |
| Ruff | full `ruff check` against `ruff.toml`, plus `ruff check --select E9,F63,F7,F82 volumential/ test/ examples/` |
| Lock | `uv lock --check`: `uv.lock` records the commits `pyproject.toml` pins the Git dependencies to, and the versions it resolved, for `pyproject.toml` as it stands |
| Type checking | `basedpyright -p pyproject.toml --level error` |
| Loopty & Architecture Check | `pytest -vv test/test_architecture_and_loopty.py` and the source scan of `volumential/dmk/` in `test/test_dmk_loopy.py` — enforces Loopty obligation, no-raw-loopy, and 6-layer package import boundaries |
| Testing (Linux, dmk), (Linux, wave8), (Linux, wave9), (Linux, wave10), (Linux, solvers) and (Linux, rest) | the default pytest suite in six shards on six runners, each on four `pytest-xdist` workers (three on `wave10`), run by `.github/scripts/run_pytest_shard.sh` under a micromamba environment, installing `.[test,fmmlib]`, so the Git dependencies at the commits `pyproject.toml` pins, `pyfmmlib` built from its pin among them, with a wrapper timeout, a memory guard, and a diagnostics artifact (`linux-pytest.log`, `memory.log`, `pytest.xml`, `validation-cases.csv` via `.github/scripts/validation_report.py`) uploaded on every outcome |
| Examples (Smoke) | five examples under `VOLUMENTIAL_EXAMPLE_SMOKE=1` — `laplace2d.py`, `laplace2d_adaptive.py`, `helmholtz2d.py`, `helmholtz3d.py`, and `dmk_multikernel.py` — under `set -euo pipefail`; the two Laplace examples run through `doc/tools/render_gallery.py`, and the upload of their figures and manifest as a `gallery-laplace2d-*` artifact is attempted on every outcome, so the artifact exists whenever the renderer wrote files, even if a later example fails (see {doc}`gallery-assets`) |
| Documentation | this site: `sphinx-build -W --keep-going -n -b html`, then the two coverage reports (`-b coverage` and `interrogate`), then `-b linkcheck` last. The built HTML is uploaded as a `docs-html-*` artifact and the reports as `docs-coverage-*`; the job installs `.[test,doc]` |

`PYOPENCL_CTX` and `PYOPENCL_TEST` are pinned to `portable:0` at the workflow
level, so CI always runs on PoCL rather than on whatever enumerates first.
The documentation job needs no device, but it does import `volumential`, so it
uses the same micromamba environment as the rest: `pyopencl` and `loopy` have
to be importable.

A new push to a pull request cancels the `CI` run it supersedes. On `main` a
run that has started is never cancelled, so every push there gets a verdict; a
push that lands while a run is in progress waits for it, and a later push
replaces the waiting run rather than the running one. `CI Full` queues the
same way.

The suite runs in six shards, each on a runner of its own:
`.github/scripts/run_pytest_shard.sh dmk` runs the DMK solvers and their
kernels (`test_dmk_*.py` and the other files its `DMK_GLOBS` names), `wave8`,
`wave9` and `wave10` run the kernel performance suites (`test_wave2*.py` to
`test_wave8*.py`, `test_wave9*.py`, and `test_wave10*.py` to
`test_wave19*.py`), `solvers` runs the boundary, cut-cell, layer-potential,
RCIP, singular-lifting, fractional, PDE-conforming, extension, mixed-problem,
windowed, ExpM2L, and distributed solver suites (`SOLVERS_GLOBS`), and `rest`
runs every other file in `test/`, so a new test file runs there unless it
matches one of those globs. The `rest` shard leaves out `test_architecture_and_loopty.py`,
which the Loopty & Architecture Check job already runs. A GitHub-hosted runner
has four vCPUs and 16 GiB, and the whole suite on four xdist workers peaked at
13.1 to 14.2 GiB on it in December 2026: every worker keeps what the tests it
ran compiled and allocated, so the peak grows with the share of the suite each
worker runs, and neither `--dist loadfile` nor a fixed glibc `mmap` threshold
changed it measurably. The DMK and `test_wave*.py` files, as one shard, still
peaked at 13.7 GiB, 0.4 GiB short of the memory guard below, so they were
made two. By 2026-12-22 the `test_wave*.py` files alone reached the guard's
limit in run after run, each time at the cost of one worker, and became three.
By 2026-12-26 the catch-all `rest` shard approached the 40-minute wrapper
timeout as new solver suites accumulated, so `solvers` was split out to balance
runtime between `solvers` and `rest`. The
shards' matrix has `fail-fast: false`, so each reports all of its tests
whatever the others do. Test times vary by up to 1.7 times between the CPU
models the hosted runners draw; the script prints the model in the log and in
the job summary.

Each shard runs pytest under `timeout 2400` with `SIGINT`, so a shard that
overruns still writes its JUnit file and the summary of what ran, and a run
that reaches the limit fails, whatever pull request it belongs to. It runs
four xdist workers, one per core of the runner, each with one PoCL thread and
one OpenMP thread so that they do not oversubscribe the cores; the log shows
`created: 4/4 workers` before the first test, and the `slowest 25 durations`
near the end show where the time goes. The script calls pytest directly
rather than through `ci-support`, which until December 2026 the job
downloaded on every run. There the scheme was the variable
`CISUPPORT_PARALLEL_PYTEST`, and until
[#194](https://github.com/xywei/volumential/issues/194) it read `yes`, which
`ci-support` does not know. It printed
`unrecognized scheme in CISUPPORT_PARALLEL_PYTEST` and ran the suite in one
process. In 2026-09 that serial step took from 437 to 772 s, depending on the
runner. The two 3D assembled-vs-direct batched RKE cases, 190 to 231 s of the slowest
runs, then moved to the full-accuracy tier, which `CI Full` runs
([#186](https://github.com/xywei/volumential/issues/186)), and the serial
suite took 475 and 559 s on the next two pushes to `main`. Under xdist it took
215 to 288 s in the first three runs of the pull request that turned it on, 288 s on
a runner of the same CPU model as the 559 s run. Under xdist the durations are
the times of single tests, and the workers run four of them at once.

A runner that runs out of memory takes the whole job with it: the log stops
mid-test with *The runner has received a shutdown signal* or *The hosted
runner lost communication with the server*, and no JUnit file, summary or
artifact is left. From 2026-12-18 to 2026-12-21 every run of the job ended
that way, about four fifths of the way through the suite, and the cause was
one test, not the size of the suite: a monkeypatched `pyopencl` `Array.get`
that failed an `assert`, whose report pytest builds by calling `repr` on the
array, which calls the patched `get` again. Under `-vv` the nested reports
have no size limit and grew until the machine ran out of memory. Two guards
keep the next such test from hiding the rest of the suite:

- The script passes `-v`, not `-vv`. At `-v` pytest still prints the start and
  the outcome of every test, which is what locates a crash in the log, but
  caps the size of each repr in an assertion report.
- `.github/scripts/memory_guard.sh` runs beside pytest. It samples the
  runner's memory every second into `memory.log`, which the diagnostics
  artifact carries, and writes the peak to the job summary. When less than
  1.5 GiB is left, it kills the python process with the largest resident set.
  Under xdist that is a worker: xdist reports it as crashed, naming the test
  it was running, starts a replacement, and the rest of the suite runs and
  reports.

Two details of these jobs are load-bearing rather than incidental, and both
were added in [#151](https://github.com/xywei/volumential/issues/151):

- The smoke job runs every one of its commands in **one** `run:` block, and
  the shell `setup-micromamba` generates does not pass `-e`. Without the
  `set -euo pipefail` that now opens the block, only the last command's exit status
  reaches GitHub, and a failing example is reported green — which is exactly
  what happened to `helmholtz2d.py` for as long as it was broken. Keep the
  `set` line if the block is ever rewritten, or give each command its own step.
- `Testing (Linux)` installs the `fmmlib` extra, which pins `pyfmmlib` to the
  commit of its `v2026.1` tag, the first release with the batched
  `{l,h}{2,3}dformmp_imany` entry points that `test/test_fmmlib_batched_stages.py`
  exercises; without them eight of its tests skip and the batched-P2M path has
  no CI coverage (see {doc}`../getting-started/installation`). The pin is a Git
  requirement, so uv **builds `pyfmmlib` from source**, with the Fortran
  compiler `.test-conda-env-py3.yml` installs, and replaces the conda-forge
  build the environment also carries (for the jobs that install no `fmmlib`
  extra). The step then imports the four wrappers, because
  `FPNDFMMLibExpansionWrangler` falls back to the serial per-box path
  *without complaining* when they are missing: an environment that ended up
  without them has to fail rather than quietly reduce the suite to what it
  covered before. And it checks that the installed `pyfmmlib` is what a user
  of the extra gets: its `direct_url.json` names the pinned commit, so it is
  the build of the pin and not the conda-forge one, and its extension links an
  OpenMP runtime.

Every job that installs Volumential also replaces the conda environment's
`pyopencl`. `pyproject.toml` asks for `2026.1.4` or later, and conda-forge has
nothing that recent yet, so `uv pip install` takes PyPI's wheel. On Linux the
wheel's ICD loader reads `/etc/OpenCL/vendors` unless `OCL_ICD_VENDORS` names
another directory, so the jobs that run OpenCL export
`OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"`; without it the loader
would look only in `/etc/OpenCL/vendors`, not at the environment's PoCL.
`Testing (macOS)` in `CI Full` builds `pyopencl` from the sdist instead
(below).

Every job that installs Volumential tests the commits `pyproject.toml` pins
the Git dependencies to. `uv pip install` does not read `uv.lock` — only
`uv sync` does, and an exact sync would uninstall the conda-provided half of
the environment — but the pins are direct references in the package
metadata, so `uv pip install --editable .` installs them as they stand, and
the `Lock` job checks that `uv.lock` records the same commits. Before the
pins, the Git dependencies were `[tool.uv.sources]` entries that named a
repository but no commit, so these jobs installed whatever upstream `main`
was on the day, whatever `uv.lock` said.

The link check runs last on purpose: it is the only step whose outcome depends
on hosts nobody here controls, so a rate-limited or unreachable third party
cannot stop the deterministic checks from being reported. The URLs that cannot
be checked from a runner at all — a publisher and an OpenCL specification page
that answer a runner with 403, and the local `sphinx-autobuild` address — are
named one by one in `linkcheck_ignore` in `conf.py`, each with its reason. They
are spelled out as single URLs rather than as hosts, so that the next link to
the same site is still checked.

To review a change to the site rather than to its build, download the
`docs-html-*` artifact from the run's **Artifacts** section and open
`index.html`. It is built with the command the deployment uses, so it is what
would go live; it is kept for 14 days.

Note what the standalone `Examples (Smoke)` job does **not** invoke directly:
`laplace3d.py`, `poisson3d.py`, `poisson3d_curved_body.py`,
`biharmonic_plate_2d.py`,
`stokes_volume_2d.py`, and `branched_flow_helmholtz2d.py` run as scripts only
in the `Examples` job of `CI Full` (or locally), which has no `pull_request`
trigger. (`test/test_branched_flow_example.py` does run a branched-flow smoke
solve inside the default pull-request pytest suite `Testing (Linux)`, whereas
a change that breaks the other five examples is not caught before it reaches
`main`.)

## `CI Full` — `main`, weekly, and on demand

`.github/workflows/ci-full.yml` does not run on pull requests.

The documentation build used to live here. It moved into `CI` in 2026-09, so
that a broken page, a dead link or a docstring that fell off the API reference
fails on the pull request that caused it rather than on `main`; `CI` also runs
on pushes to `main` and on the weekly schedule, so nothing was given up by the
move.

| Job | What it does |
| --- | --- |
| Testing (macOS, shard) | the suite on macOS in two shards on two runners, `wave` (the `test_wave*.py` files) and `rest` (every other file), each serially and without coverage (in one job, the suite was at 96% when the 90 minutes ran out on 2026-12-23); installs `pyopencl` with `--no-binary pyopencl`, because PyPI's macOS wheel links Apple's OpenCL framework, which cannot load PoCL, while a build from the sdist links the conda environment's ICD loader, as conda-forge's own does; gives PoCL's worker threads the 8 MiB stack they get on Linux (below) |
| Full Accuracy Tests | scheduled or manual only — collects **and** runs the `full_accuracy` marker on the PoCL CPU, and fails if any of it skips |
| Testing (Linux, dependency heads) | scheduled or manual only — moves the Git pins, `pyfmmlib`'s included, to the heads of their repositories and runs the `Testing (Linux)` suite there, in the same six shards |
| Examples | the maintained examples at full settings, with a cached Laplace 3D table |

PoCL's CPU driver runs each work-group on a worker thread that it starts with
default attributes. macOS gives such a thread a 512 KiB stack, whatever
`ulimit -s` says; Linux gives it 8 MiB. A work-group function keeps one copy
of each private array per work-item on that stack. sumpy uses its own loopy
FFT, because PoCL 7 miscompiles VkFFT, and that FFT keeps two complex arrays
of the transform length per work-item, with 32 work-items to a group. At
length 1323, in the 3D far field at order 16, that is 1.3 MiB. From
2026-12-13, when the far field went back to sumpy's translations, to
2026-12-21, `Testing (macOS)` died on every run that reached those tests. The
worker ran past the end of its stack, and the process died with
`Fatal Python error: Bus error` (now and then a segmentation fault, an
illegal instruction or an abort, from what the overrun wrote before it
reached the guard page). faulthandler printed only the main thread, labelled
`Thread` rather than `Current thread`, because the thread that crashed runs no
Python. So the job builds `.github/scripts/macos_thread_stack.c`, a
`pthread_create` interposer that gives threads started with default
attributes 8 MiB, and starts the test run's Python with it in
`DYLD_INSERT_LIBRARIES`. The variable goes to Python alone, which ci-support
starts through a `PY_EXE` wrapper, and the library removes it from Python's
environment when it loads. On the runner, dyld honours the variable in
Apple's own tools too, and stops them, as arm64e processes, when they cannot
load an arm64 library. Before the tests,
`.github/scripts/check_pocl_worker_stack.py` runs a kernel whose work-group
keeps 1 MiB of private data across a barrier, which PoCL holds on the
worker's stack. It runs once without the interposer, as a control that
crashes while the interposer is needed and posts a notice once it is not,
and once with it, in the Python the tests run in; the job fails if that run
does. When the test run fails, a last step prints the crashed thread from
the macOS crash reports written since the tests started, the control's left
out, and uploads the same reports.

The full-accuracy job runs on a GitHub-hosted CPU runner, on the PoCL CPU that
`PYOPENCL_CTX=portable:0` selects: the marked tests build their context from
that variable (see {doc}`testing`). Until 2026-09 they looked for an fp64 GPU
instead, found none on the runner, and all of them skipped while the job
stayed green. So the job now names the device first and stops if it is not an
fp64 PoCL CPU, and after the run it fails if any test was skipped. The
collection step still runs on its own, so marker drift and import errors
surface before the long run starts. Both steps select the marker over the
whole `test` directory. Until 2026-09 they named two files instead, and the
five `full_accuracy` cases of `test_windowed_rke.py` ran in no CI job.

At full size the tier took 90 minutes on the runner, 57 of them in the two 3D
split-versus-nonsplit tests. So the job sets
`VOLUMENTIAL_FULL_ACCURACY_REDUCED=1`, which runs those two at a reduced size
(see {doc}`testing`). In two runs at that size the tier took 55 and 38
minutes; the runners had different CPUs. The full size is for a manual run.

The dependency-heads job answers a question no other job asks: would the
next bump of the Git pins break anything? It runs
`.github/scripts/bump_git_pins.py --no-lock`, which rewrites the pins in the runner's
copy of `pyproject.toml` to the commits `git ls-remote` reports for each
repository's default branch — every pin, `pyfmmlib`'s in the `fmmlib` extra
included, so the job builds `pyfmmlib`'s head — then installs
`.[test,fmmlib]`, makes the checks of `Testing (Linux)` on the `pyfmmlib` it
built, and runs the pull-request suite with the script, the shards and the
timeout of `Testing (Linux)`. The
job summary lists each pin it moved, with a compare link, and the list is in
its diagnostics artifact too. A red run means upstream has moved in a way the
next bump will have to deal with; the pins on `main`, and every other job,
are unaffected. The bump itself is a pull request made with the same script
(see `DEVELOPMENT.md`).

## Adding a documentation dependency

Every new documentation dependency goes into the `doc` extra of
`pyproject.toml`. Both jobs that build this site — `Documentation` in `CI` and
`Build` in `Docs Pages` — install `.[test,doc]`, so anything in the base
dependencies, the `test` extra or the `doc` extra is installed for them; only
an extra that neither selects (`fmmlib`, for instance) is
missing.
The `doc` extra is where a documentation dependency belongs regardless, because
it is what `uv sync --extra test --extra doc` gives a contributor locally.

A dependency left out of the extra fails the `Documentation` job of the pull
request that introduced it, which is the point of the job running there.

## `Docs Pages` — publishing the site

`.github/workflows/docs-pages.yml` builds this site from `main` and deploys it
to GitHub Pages. It runs on every push to `main`, and manually — a
`workflow_dispatch` exists for the first publication, when there may be no new
commit to trigger one. Both jobs are guarded by
`if: github.ref == 'refs/heads/main'`, because a dispatch takes a ref and an
unguarded one would publish a feature branch to the production site.

It has two jobs: `Build`, which runs the same
`sphinx-build -W --keep-going -n -b html` as `CI` and hands the output to
`actions/upload-pages-artifact`, and `Deploy`, which calls
`actions/deploy-pages`. The workflow is read-only by default and the two
grants a deployment needs — `pages: write`, and `id-token: write` for the OIDC
token the deploy action exchanges for one — sit on `Deploy` alone, so the job
that runs the build cannot reach the Pages API. It serialises on a single
`pages` concurrency group with
`cancel-in-progress: false`, so two pushes queue rather than race and a deploy
in flight is never cancelled half-way.

The link check and the coverage reports are deliberately *not* repeated here.
They gate a change in `CI`; a third-party host going down afterwards should not
block the deployment of pages that already passed them.

Pages has been enabled for the repository since 2026-09-13 (**Settings → Pages
→ Build and deployment → Source: `GitHub Actions`**, a setting the maintainer
owns), and the site is <https://xywei.github.io/volumential/>. The workflow
does not enable Pages for itself — `actions/configure-pages` can, with
`enablement: true` and a token beyond `GITHUB_TOKEN`, and turning on a public
site is not a decision a workflow should make. If the setting is ever turned
off again, `Build` still succeeds and `Deploy` fails with *Get Pages site
failed*; nothing else is affected.

With the site live, the version switcher's `json_url` in `doc/source/conf.py`
is the absolute `https://xywei.github.io/volumential/_static/switcher.json`
(so a future tagged build reads the current index rather than its own frozen
copy), `README.md` and the repository homepage point at the site, and
`html_baseurl` names the same URL for the `canonical` links, `sitemap.xml` and
the OpenGraph metadata.

## The review bots

Pull requests are reviewed by the maintainer and by two automated services:

- **OpenAI Codex** reviews when a pull request is marked ready for review.
  Comment `@codex review` on the pull request to request another pass after
  pushing fixes.
- **CodeRabbit** reviews on the same trigger and comments inline.

Treat their findings as review comments, not as a gate: fix the correct ones,
reply on the thread saying what changed, and resolve it. The maintainer merges;
the bots do not.

Because the bots review on *ready for review*, a draft pull request gets no
automated pass. Open it ready when you want one.

## Stacked pull requests

A branch stacked on another open pull request targets that branch, not `main`,
and says so in its body. Merge the stack in order, and **do not delete a base
branch while a child is still open** — deleting a base closes its stacked
children.

Two things do not work on a stacked pull request, and both are worth planning
around:

- **`CI` does not run.** Its `pull_request` trigger is restricted to base
  `main`, so a stacked pull request has no lint, type, test or example job.
  Run them locally, and expect the first check to happen when the stack
  reaches `main`.
- **CodeRabbit does not auto-review**, because auto-reviews are limited to the
  default branch. Ask for one with `@coderabbitai review`. Codex reviews
  stacked pull requests normally.
