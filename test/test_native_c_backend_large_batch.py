# SPDX-License-Identifier: MIT
"""Regression tests for large-batch 2D/3D Native-C tensor contractions.

Verifies that ``tensor_contract_2d_stage_kernel`` and
``tensor_contract_3d_stage_kernel`` never emit unbounded ``O(b * q^d)`` C99
stack VLAs and execute accurately under the default 8 MiB Linux thread stack
(``ulimit -s 8192``) with both single-threaded and multi-threaded OpenMP.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from volumential._runtime import native_c_backend as ncb


pytestmark = pytest.mark.skipif(
    not ncb.native_c_available(), reason="needs a C99 compiler"
)

_STACK_VLA_RE = re.compile(r"\b(?:double|float)\s+t[12]\s*\[")


@pytest.mark.parametrize("dt_str", ["<f8", "<f4"])
def test_stage_kernels_emit_no_stack_vlas(dt_str: str) -> None:
    """Default 2D/3D stage kernels use heap scratch pointers, never stack VLAs."""
    k2 = ncb._tensor_contract_2d_stage_native_c_kernel(dt_str)
    k3 = ncb._tensor_contract_3d_stage_native_c_kernel(dt_str)

    for label, src in (("2D", k2.c_source), ("3D", k3.c_source)):
        assert _STACK_VLA_RE.search(src) is None, (
            f"{label} stage kernel ({dt_str}) unexpectedly emitted stack VLA:\n{src}"
        )
        assert "*__restrict__ t1" in src, f"{label} missing heap pointer t1"
        assert src.count("#pragma omp parallel for") == 1, (
            f"{label} should fuse stages into one OpenMP parallel loop"
        )
    assert "*__restrict__ t2" in k3.c_source


@pytest.mark.parametrize("omp_threads", [1, 4])
def test_large_batch_2d_and_3d_under_8mb_stack(omp_threads: int) -> None:
    """Large-batch 2D/3D contractions (>11-16 MB scratch) pass under 8 MiB stack."""
    script = """
import resource, numpy as np
from volumential._runtime.native_c_backend import tensor_contract_nd_native_c

# Cap stack at 8 MiB (default Linux limit) when soft limit allows it.
soft, hard = resource.getrlimit(resource.RLIMIT_STACK)
limit = 8 * 1024 * 1024
if hard == resource.RLIM_INFINITY or hard >= limit:
    resource.setrlimit(resource.RLIMIT_STACK, (limit, hard))

rng = np.random.default_rng(2026)

# 3D: b=1000, q=10, fp64 -> t1 + t2 = 16.0 MB (> 8 MiB stack).
x3 = rng.standard_normal((1000, 10, 10, 10), dtype=np.float64)
m3 = [rng.standard_normal((10, 10), dtype=np.float64) for _ in range(3)]
y3 = tensor_contract_nd_native_c(x3, m3)
ref3 = np.einsum("oi,pj,qk,bijk->bopq", m3[0], m3[1], m3[2], x3)
rel3 = float(np.linalg.norm(y3 - ref3) / np.linalg.norm(ref3))
assert rel3 <= 1e-13, f"3D rel err {rel3:.3e} > 1e-13"

# 2D: b=10000, q=12, fp64 -> t1 = 11.52 MB (> 8 MiB stack).
x2 = rng.standard_normal((10000, 12, 12), dtype=np.float64)
m2 = [rng.standard_normal((12, 12), dtype=np.float64) for _ in range(2)]
y2 = tensor_contract_nd_native_c(x2, m2)
ref2 = np.einsum("oi,pj,bij->bop", m2[0], m2[1], x2)
rel2 = float(np.linalg.norm(y2 - ref2) / np.linalg.norm(ref2))
assert rel2 <= 1e-13, f"2D rel err {rel2:.3e} > 1e-13"
"""
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    if sys.platform.startswith("linux"):
        cmd = [
            "/bin/sh",
            "-c",
            'ulimit -s 8192; exec "$1" -c "$2"',
            "sh",
            sys.executable,
            script,
        ]
    else:
        cmd = [sys.executable, "-c", script]
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Large-batch contraction failed with rc={proc.returncode} "
        f"(OMP_NUM_THREADS={omp_threads}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_stage_chunking_rectangular_and_float32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked dispatch handles rectangular shapes, tails, single-box, and fp32."""
    # Force multiple chunks plus an odd tail chunk and single-box edge case.
    monkeypatch.setattr(ncb, "_STAGE_SCRATCH_MAX_BYTES", 32 * 1024)
    rng = np.random.default_rng(99)

    for dt, tol in ((np.float64, 1e-13), (np.float32, 1e-5)):
        x3 = rng.standard_normal((37, 5, 6, 7)).astype(dt)
        m3 = [
            rng.standard_normal((6, 5)).astype(dt),
            rng.standard_normal((4, 6)).astype(dt),
            rng.standard_normal((8, 7)).astype(dt),
        ]
        y3 = ncb.tensor_contract_nd_native_c(x3, m3)
        ref3 = np.einsum("oi,pj,qk,bijk->bopq", m3[0], m3[1], m3[2], x3)
        assert float(np.linalg.norm(y3 - ref3) / np.linalg.norm(ref3)) <= tol

        x2 = rng.standard_normal((103, 9, 11)).astype(dt)
        m2 = [
            rng.standard_normal((10, 9)).astype(dt),
            rng.standard_normal((7, 11)).astype(dt),
        ]
        y2 = ncb.tensor_contract_nd_native_c(x2, m2)
        ref2 = np.einsum("oi,pj,bij->bop", m2[0], m2[1], x2)
        assert float(np.linalg.norm(y2 - ref2) / np.linalg.norm(ref2)) <= tol

    # Single box whose scratch exceeds _STAGE_SCRATCH_MAX_BYTES (chunk_b == 1).
    x_big = rng.standard_normal((1, 16, 16, 16)).astype(np.float64)
    m_big = [rng.standard_normal((16, 16), dtype=np.float64) for _ in range(3)]
    y_big = ncb.tensor_contract_nd_native_c(x_big, m_big)
    ref_big = np.einsum("oi,pj,qk,bijk->bopq", m_big[0], m_big[1], m_big[2], x_big)
    assert float(np.linalg.norm(y_big - ref_big) / np.linalg.norm(ref_big)) <= 1e-13


def test_stage_solver_calls_and_thread_safety() -> None:
    """Stage contractions cache cleanly in SolverCalls and are thread-safe."""
    rng = np.random.default_rng(7)
    calls = ncb.SolverCalls()
    with calls.solving():
        x = calls.hold("x", rng.standard_normal((24, 5, 5, 5)))
        mats = [calls.hold(f"m{i}", rng.standard_normal((5, 5))) for i in range(3)]
        out = calls.empty("out", (24, 5, 5, 5), np.float64)
        ncb.tensor_contract_nd_native_c(x, mats, out=out)
        n_cached = len(calls._calls)
        assert n_cached == 1
        ref1 = np.einsum("oi,pj,qk,bijk->bopq", mats[0], mats[1], mats[2], x)
        assert float(np.linalg.norm(out - ref1) / np.linalg.norm(ref1)) <= 1e-13

        x[:] = rng.standard_normal(x.shape)
        ncb.tensor_contract_nd_native_c(x, mats, out=out)
        assert len(calls._calls) == n_cached
        ref2 = np.einsum("oi,pj,qk,bijk->bopq", mats[0], mats[1], mats[2], x)
        assert float(np.linalg.norm(out - ref2) / np.linalg.norm(ref2)) <= 1e-13

    def _worker(seed: int) -> float:
        r = np.random.default_rng(seed)
        xw = r.standard_normal((64, 6, 6, 6))
        mw = [r.standard_normal((6, 6)) for _ in range(3)]
        yw = ncb.tensor_contract_nd_native_c(xw, mw)
        refw = np.einsum("oi,pj,qk,bijk->bopq", mw[0], mw[1], mw[2], xw)
        return float(np.linalg.norm(yw - refw) / np.linalg.norm(refw))

    with ThreadPoolExecutor(max_workers=4) as ex:
        errs = list(ex.map(_worker, range(8)))
    assert max(errs) <= 1e-13
