#!/usr/bin/env bash
# Run one shard of the default pytest suite on a GitHub-hosted Linux runner:
# the step of "Testing (Linux)" in CI and of "Testing (Linux, dependency
# heads)" in CI Full.  Run it from the repository root, inside the job's
# micromamba environment, after installing ".[test,fmmlib]", pytest-xdist and
# pytest-github-actions-annotate-failures.
#
# usage: run_pytest_shard.sh dmk|wave8|wave9|wave10|solvers|rest
#
# The suite runs in six shards, each on a runner of its own with four
# xdist workers, one per vCPU (three for wave10), because one 4-vCPU / 16 GiB
# runner cannot hold it: every worker keeps what the tests it ran compiled and
# allocated.  With four workers taking the whole suite the runner peaked at
# 13.1 to 14.2 GiB; the DMK and test_wave*.py files together, as one shard, at
# 13.7 GiB.  By 2026-12-22 the test_wave*.py files alone reached the memory
# guard's limit in run after run, so they are three shards.  By 2026-12-26 the
# catch-all rest shard approached the 40m wrapper timeout as new solver suites
# landed, so the solver suites moved into their own solvers shard.
#
#   dmk   the files that match DMK_GLOBS below: the DMK solvers and their
#         kernels.
#   wave8, wave9, wave10
#         the kernel performance suites, by the number in the file name:
#         test_wave2 to 8, test_wave9, and test_wave10 to 19.  wave9 also
#         has test_unequal_*.py and test_bound_calls.py.
#   solvers
#         the files that match SOLVERS_GLOBS below: boundary, cut-cell,
#         layer-potential, RCIP, singular-lifting, fractional, PDE-conforming,
#         extension, mixed-problem, windowed, ExpM2L, and distributed solver
#         suites.
#   rest  every other file in test/, so that a new test file runs here unless
#         it matches a glob above, minus test_architecture_and_loopty.py, which
#         the "Loopty & Architecture Check" job of CI runs on every push
#         (PYTEST_SHARD_ARCH_TESTS=1 keeps it in this shard: CI Full's
#         dependency-heads job sets it, since that job has other pins).
#
# A glob that matches no file is an error, not an empty shard.
#
# Writes linux-pytest.log (the console output), pytest.xml (JUnit) and
# memory.log (see memory_guard.sh) to the working directory.  The exit status
# is pytest's, or 124 when the wrapper timeout fired.

set -euo pipefail

shard=${1:?usage: run_pytest_shard.sh dmk|wave8|wave9|wave10|solvers|rest}
out_dir=$PWD
# Wrapper timeout, in seconds (55m inside CI's 60m job timeout, leaving
# headroom for diagnostics and slower runner CPUs).  SIGINT rather than
# SIGTERM: pytest stops, still writes the JUnit file and prints the summary.
timeout_s=${PYTEST_SHARD_TIMEOUT:-3300}

DMK_GLOBS=(
  'test_box_dmk.py'
  'test_dmk_*.py'
  'test_flatiron_bdmk.py'
  'test_precision_adaptive_dmk.py'
  'test_pydmk_backend.py'
  'test_round2_dmk_fused.py'
  # Balanced out of wave8: dmk finishes in ~10m with ~7 GiB spare RSS, while
  # keeping test_boxcode_precision_rescaling.py separate from
  # test_boxcode_accuracy_precision_perf.py avoids both peak RSS and the 40m cap.
  'test_boxcode_precision_rescaling.py'
  'test_fast_volume_pareto.py'
)
# [2-8], not [1-8]: a 1 would match test_wave10*.py as well.
# test_boxcode_accuracy_precision_perf.py runs here in single-worker mode so
# its ~7 GiB q=16 3D case never shares a 16 GiB runner with a second worker.
WAVE8_GLOBS=(
  'test_wave[2-8]*.py'
  'test_boxcode_accuracy_precision_perf.py'
  'test_fast_native_fmm.py'
)
# test_unequal_*.py run here and not in rest: they compile many 3D engines, and
# this shard has the most memory to spare.  test_bound_calls.py uses the same
# engines; test_adaptive_native_fmm.py and test_classical_kernels_native.py are
# balanced here to keep both wave8 and rest comfortably below RSS and time caps.
WAVE9_GLOBS=(
  'test_wave9*.py'
  'test_unequal_*.py'
  'test_bound_calls.py'
  'test_adaptive_native_fmm.py'
  'test_classical_kernels_native.py'
  # Out of rest, which reached its wrapper timeout once the per-target tables
  # were added; this shard finishes in about 25m.
  'test_unwindowed_*.py'
)
WAVE10_GLOBS=('test_wave1[0-9]*.py')
SOLVERS_GLOBS=(
  'test_compressed_*.py'
  'test_composite_ls_solver.py'
  'test_cutcell_*.py'
  'test_distributed_mpi*.py'
  'test_exp_m2l_*.py'
  'test_fmmlib_pde_conforming.py'
  'test_fractional_*.py'
  'test_function_extension*.py'
  'test_local_ball_layer_potential.py'
  'test_mixed_*.py'
  'test_pde_*.py'
  'test_precision_adaptive_pde.py'
  'test_pytential_interop.py'
  'test_recursive_3d_rcip.py'
  'test_singular_lifting.py'
  'test_source_extension_3d.py'
  'test_windowed_*.py'
)

# PyPI's pyopencl wheel brings its own ICD loader, which reads
# /etc/OpenCL/vendors unless told otherwise; the PoCL the tests run on is the
# conda environment's.
export OCL_ICD_VENDORS="$CONDA_PREFIX/etc/OpenCL/vendors"
export PYTHONFAULTHANDLER=1
# One PoCL and one OpenMP thread per xdist worker, so that the four workers
# do not oversubscribe the four vCPUs.  Much of the suite's time is kernel
# generation and compilation, which is single-threaded, so workers buy more
# than threads.
export POCL_MAX_PTHREAD_COUNT=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export VOLUMENTIAL_LEVEL_RESTRICTION_MAX_PAIR_CHECKS=20000000
export VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES=500000
export VOLUMENTIAL_LEVEL_RESTRICTION_MAX_LEAF_PAIR_TOTAL=50000000000

# Test times differ by up to 1.7x between the CPU models the hosted
# runners draw, so the log and the job summary name it.
# (nproc --all: plain nproc honours OMP_NUM_THREADS, set to 1 above.)
cpu=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)
cpu="${cpu:-unknown}, $(nproc --all) vCPUs"
echo "runner CPU: $cpu"
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  echo "Runner CPU: $cpu" >> "$GITHUB_STEP_SUMMARY"
fi

cd test
targets=()
add_matches() {
  local glob matches
  for glob in "$@"; do
    matches=$(compgen -G "$glob") || {
      echo "::error::no test file matches the $shard shard glob $glob"
      exit 2
    }
    mapfile -t -O "${#targets[@]}" targets <<< "$matches"
  done
}
xdist_workers=4
xdist_dist=load
case "$shard" in
  dmk)
    # Keep test_boxcode_precision_rescaling.py serialized on one worker while
    # running the remaining DMK/Pareto files across 3 workers (<11 GiB peak).
    xdist_workers=3
    xdist_dist=loadfile
    add_matches "${DMK_GLOBS[@]}"
    ;;
  wave8)
    # Single-process execution keeps test_boxcode_accuracy_precision_perf.py
    # (~7 GiB peak on its own) comfortably below the 14.5 GiB memory guard.
    xdist_workers=1
    add_matches "${WAVE8_GLOBS[@]}"
    ;;
  wave9)
    # 3 workers with loadfile scheduling keep each file's @lru_cache fixtures
    # and compiled-kernel warmup on a single worker while staying below the
    # 14.5 GiB memory guard.
    xdist_workers=3
    xdist_dist=loadfile
    add_matches "${WAVE9_GLOBS[@]}"
    ;;
  wave10)
    # wave10 spans 11 heavy Wave-10..14 3D FMM suites; 3 xdist workers keep
    # peak runner RSS well below the 14.5 GiB guard on 16 GiB runners.
    xdist_workers=3
    add_matches "${WAVE10_GLOBS[@]}"
    ;;
  solvers) add_matches "${SOLVERS_GLOBS[@]}" ;;
  rest)
    # 3 workers keep peak runner RSS well below the 14.5 GiB guard on 16 GiB
    # runners while finishing well within the 40m wrapper timeout (~28m).
    xdist_workers=3
    targets=(.)
    # CI runs the architecture file in its own job, against the pinned
    # dependencies.  A caller with other dependencies (CI Full's heads job)
    # sets PYTEST_SHARD_ARCH_TESTS=1 to run it here, once, against those.
    if [ "${PYTEST_SHARD_ARCH_TESTS:-0}" != 1 ]; then
      targets+=(--ignore=test_architecture_and_loopty.py)
    fi
    for glob in "${DMK_GLOBS[@]}" "${WAVE8_GLOBS[@]}" "${WAVE9_GLOBS[@]}" \
      "${WAVE10_GLOBS[@]}" "${SOLVERS_GLOBS[@]}"; do
      targets+=("--ignore-glob=$glob")
    done
    ;;
  *)
    echo "::error::unknown shard '$shard'; expected dmk, wave8, wave9, wave10, solvers or rest"
    exit 2
    ;;
esac

# Kills the largest python process when less than 1.5 GiB is left, so that a
# runaway test costs one crashed xdist worker, reported by name, rather than
# the runner; see the script.
bash "$out_dir/.github/scripts/memory_guard.sh" "$out_dir/memory.log" 1536 1 &
guard_pid=$!

# -v, not -vv: at -vv pytest's assertion reports repr objects without a size
# limit, and a report whose repr fails the same assertion again grows without
# bound, which took the runner down on every run from 2026-12-18 to
# 2026-12-21.  -v still prints the start and the outcome of every test, which
# is what locates a crash in the log.
#
# faulthandler prints the stacks of a test that runs for 900 s.  It walks them
# while the test keeps running, which can crash the worker, so the limit is
# well above the slowest test (240 s, and over 300 s on a slow runner).
xdist_args=()
if [ "$xdist_workers" -gt 1 ]; then
  xdist_args=(-n "$xdist_workers" --dist "$xdist_dist")
fi
set +e
timeout --signal=SIGINT --kill-after=120 "$timeout_s" \
  python -m pytest "${xdist_args[@]}" -v --durations=25 -r wxsfE -o xfail_strict=True \
    -o faulthandler_timeout=900 --junitxml="$out_dir/pytest.xml" \
    "${targets[@]}" 2>&1 | tee "$out_dir/linux-pytest.log"
status=${PIPESTATUS[0]}
set -e

kill "$guard_pid" 2>/dev/null || true
wait "$guard_pid" 2>/dev/null || true

if [ "$status" -eq 124 ]; then
  echo "::error::the $shard shard timed out after ${timeout_s}s"
fi
exit "$status"
