# SPDX-License-Identifier: MIT
"""Wave-12c tests: Optimized ``TaylorM2L (loopty-c)``, Batched Multi-RHS
(``solve_batch`` / ``eval_batch``), and Mixed-Precision FGMRES on CPU.

Covers:
1. ISL obligation discharge (``0 REFUTED``, ``buildable == (True, '')``) across
   all single-RHS and batched multi-RHS ``TaylorM2L`` Native-C schedules.
2. Exact (``< 1e-13``) parity of ``solve_batch`` / ``eval_batch`` (``K = 1, 4, 8``)
   versus looped single-RHS ``solve`` across 2D & 3D Laplace and Yukawa
   (``monomial_exp`` & ``svd``, uniform & adaptive 2:1, ``pde_conforming=True``
   & ``False``, ``rhs_axis=0`` & ``-1``) with **0 OpenCL launches** on warm
   calls, plus ``TaylorM2LPDEConformingEngine.eval_direct_batch`` parity.
3. End-to-end 12-digit ``FP64`` (``true_rel_residual < 1e-12``) 3D Volume
   Integral Equation solves via
   :func:`~volumential.solvers.solve_volume_ie_mixed_precision`
   using ``TaylorM2L (backend="loopty-c")`` (``fp32`` and ``fp16_mixed`` inner
   preconditioners + ``fp64`` outer) verifying exact parity (``< 1e-11``
   solution difference) against pure ``fp64`` GMRES with **0 OpenCL launches**.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import Schedule

import pyopencl as cl
import pyopencl.array as cla
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import (
    clear_native_c_cache,
    native_c_available,
)
from volumential.fmm.native_driver import build_native_fmm_plan, to_host
from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
from volumential.fmm.taylor_m2l._batch_native_c import (
    _build_b_e2e_precomp_tiled_sched,
    _build_b_l2p_tiled_sched,
    _build_b_p2m_tiled_sched,
    all_taylor_batch_native_c_schedules,
    clear_taylor_batch_native_c_cache,
)
from volumential.fmm.taylor_m2l._native_c import clear_taylor_native_c_cache
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.solvers import fgmres, solve_volume_ie_mixed_precision
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


pytestmark = pytest.mark.skipif(
    not native_c_available(),
    reason="No working C99 compiler available for backend='loopty-c'",
)
FULL = pytest.mark.full_accuracy


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


_NFT_CACHE: dict[tuple[Any, ...], Any] = {}
_NFT_TMPDIR: list[tempfile.TemporaryDirectory[str]] = []
_PLAN_CACHE: dict[tuple[Any, ...], tuple[Any, np.ndarray, np.ndarray]] = {}


def _get_nft(
    queue: cl.CommandQueue,
    plan: Any,
    *,
    dim: int,
    q_order: int,
    kernel_name: str = "Laplace",
    lam: float = 0.0,
    shared_table_cache: Any = None,
) -> Any:
    """Build or fetch a cached near-field table for Wave-12c tests."""
    tree = plan.traversal.tree
    if kernel_name == "Laplace" and shared_table_cache is not None:
        return shared_table_cache(
            dim,
            "Laplace",
            q_order,
            root_extent=float(tree.root_extent),
            queue=queue,
        )
    if kernel_name == "Yukawa":
        tboxes = np.asarray(
            to_host(queue, plan.traversal.target_boxes), dtype=np.int64
        )
        blevs = np.asarray(to_host(queue, tree.box_levels), dtype=np.int64)
        levels = tuple(sorted({int(lv) for lv in blevs[tboxes]}))
        key: tuple[Any, ...] = (dim, q_order, "Yukawa", float(lam), levels)
    else:
        levels = (0,)
        key = (dim, q_order, "Laplace", levels)
    if key in _NFT_CACHE:
        return _NFT_CACHE[key]
    if not _NFT_TMPDIR:
        _NFT_TMPDIR.append(tempfile.TemporaryDirectory(prefix="vol_wave12c_nft_"))
    db_path = str(
        Path(_NFT_TMPDIR[0].name) / f"nft_{dim}d_{q_order}_{kernel_name}.sqlite"
    )
    tm = NearFieldInteractionTableManager(
        db_path,
        root_extent=float(tree.root_extent),
        dtype=np.float64,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=6,
        radial_quad_order=12,
    )
    if kernel_name == "Yukawa":
        tbl: Any = [
            tm.get_table(
                dim,
                "Yukawa",
                q_order=q_order,
                source_box_level=lv,
                queue=queue,
                build_config=cfg,
                lam=float(lam),
            )[0]
            for lv in levels
        ]
    else:
        tbl, _ = tm.get_table(dim, "Laplace", q_order=q_order, queue=queue)
    _NFT_CACHE[key] = tbl
    return tbl


@pytest.fixture(scope="module", autouse=True)
def _wave12c_module_teardown():
    """Release Native-C, OpenCL, and temporary table caches after module runs."""
    yield
    _PLAN_CACHE.clear()
    _NFT_CACHE.clear()
    while _NFT_TMPDIR:
        _NFT_TMPDIR.pop().cleanup()
    clear_taylor_batch_native_c_cache()
    clear_taylor_native_c_cache()
    clear_native_c_cache(remove_disk=False)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith(
            ("volumential._runtime.", "volumential.fmm.")
        ):
            continue
        for obj in list(vars(mod).values()):
            if type(obj).__name__ == "_lru_cache_wrapper":
                with contextlib.suppress(Exception):
                    obj.cache_clear()
    _cl_ctx_queue.cache_clear()
    gc.collect()
    _malloc_trim()


def _unwrap_pot(queue: cl.CommandQueue, arr: Any) -> np.ndarray:
    """Extract a 1D NumPy array from a single-RHS solve result."""
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        arr = arr[0]
    if isinstance(arr, cla.Array):
        return np.asarray(to_host(queue, arr))
    return np.asarray(arr)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 difference ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    denom = max(float(np.linalg.norm(r)), 1e-30)
    return float(np.linalg.norm(a - r) / denom)


def _assert_zero_opencl_launches(monkeypatch: pytest.MonkeyPatch, fn: Any) -> Any:
    """Run *fn()* and assert zero OpenCL kernel launches or queue markers."""
    counts = {"launch": 0, "marker": 0, "nd": 0, "cl_nd": 0}
    orig_launch = Schedule.launch
    orig_marker = cl.enqueue_marker
    orig_nd = cl.enqueue_nd_range_kernel
    orig_cl_nd = getattr(cl._cl, "enqueue_nd_range_kernel", None)

    def _c_launch(self_sched, *args, **kwargs):
        counts["launch"] += 1
        return orig_launch(self_sched, *args, **kwargs)

    def _c_marker(*args, **kwargs):
        counts["marker"] += 1
        return orig_marker(*args, **kwargs)

    def _c_nd(*args, **kwargs):
        counts["nd"] += 1
        return orig_nd(*args, **kwargs)

    def _c_cl_nd(*args, **kwargs):
        counts["cl_nd"] += 1
        assert orig_cl_nd is not None
        return orig_cl_nd(*args, **kwargs)

    monkeypatch.setattr(Schedule, "launch", _c_launch)
    monkeypatch.setattr(cl, "enqueue_marker", _c_marker)
    monkeypatch.setattr(cl, "enqueue_nd_range_kernel", _c_nd)
    if orig_cl_nd is not None:
        monkeypatch.setattr(cl._cl, "enqueue_nd_range_kernel", _c_cl_nd)
    try:
        out = fn()
    finally:
        monkeypatch.setattr(Schedule, "launch", orig_launch)
        monkeypatch.setattr(cl, "enqueue_marker", orig_marker)
        monkeypatch.setattr(cl, "enqueue_nd_range_kernel", orig_nd)
        if orig_cl_nd is not None:
            monkeypatch.setattr(cl._cl, "enqueue_nd_range_kernel", orig_cl_nd)

    assert all(v == 0 for v in counts.values()), (
        f"Expected 0 OpenCL launches/markers on backend='loopty-c', saw {counts}"
    )
    return out


def _build_mesh_plan(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    level: int,
    adaptive: bool,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a 2D or 3D uniform/adaptive 2:1 volume mesh, plan, pts, weights."""
    key = (id(queue), dim, q_order, level, adaptive)
    if key in _PLAN_CACHE:
        return _PLAN_CACHE[key]
    actx = PyOpenCLArrayContext(queue)
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q_order, level, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        mesh.update_mesh(
            -np.linalg.norm(ctrs, axis=1),
            top_fraction_of_cells=0.25,
            bottom_fraction_of_cells=0.0,
        )
    q_pts_h = mesh.get_q_points()
    w_np = np.asarray(mesh.get_q_weights(), dtype=np.float64)
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, traversal_mode="implicit_morton", queue=queue)
    pts = np.asarray(q_pts_h, dtype=np.float64)
    if pts.shape[0] == dim and pts.shape[1] != dim:
        pts = pts.T
    res = (plan, pts, w_np)
    _PLAN_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# 1. ISL Obligation Gates (0 REFUTED, buildable) for Track 3a & Track 3b
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [np.float64, pytest.param(np.float32, marks=FULL)]
)
def test_wave12c_all_native_c_and_batch_schedules_isl_zero_refuted(
    dtype: Any,
) -> None:
    """Every Wave-12c batched Native-C Schedule has 0 REFUTED.

    Single-RHS ``all_taylor_native_c_schedules`` are exhaustively discharged in
    ``test_wave11d_native_c_m2l.py``; here we exhaustively verify every batched
    Native-C schedule (plus representative fp32 batch checks).
    """
    batch_scheds = all_taylor_batch_native_c_schedules(dtype)
    assert len(batch_scheds) >= 35
    for sched in batch_scheds:
        ok, reason = sched.buildable
        assert ok, f"{sched.term.name} not buildable: {reason}"
        refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
        assert not refuted, f"{sched.term.name} has REFUTED facts: {refuted}"
    if dtype is np.float64:
        dt32 = np.dtype(np.float32)
        for sched in (
            _build_b_p2m_tiled_sched(dt32, 16),
            _build_b_e2e_precomp_tiled_sched(dt32, 8, 16),
            _build_b_l2p_tiled_sched(dt32, 16, True),
        ):
            ok, reason = sched.buildable
            assert ok, f"{sched.term.name} (fp32) not buildable: {reason}"
            refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
            assert not refuted, (
                f"{sched.term.name} (fp32) has REFUTED facts: {refuted}"
            )


# ---------------------------------------------------------------------------
# 2. Batched Multi-RHS (K = 1, 4, 8) Parity & Zero OpenCL Launches
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "adaptive", "kernel_type", "kappa", "m2l_mode", "pde_conforming"),
    [
        (2, False, "laplace", 0.0, "monomial_exp", True),
        (2, True, "yukawa", 1.5, "monomial_exp", False),
        (3, False, "laplace", 0.0, "monomial_exp", True),
        (3, True, "laplace", 0.0, "monomial_exp", True),
        (3, False, "laplace", 0.0, "svd", True),
        (3, False, "yukawa", 1.2, "monomial_exp", False),
    ],
)
def test_taylor_m2l_solve_batch_parity_and_zero_opencl_launches(
    monkeypatch: pytest.MonkeyPatch,
    shared_table_cache: Any,
    dim: int,
    adaptive: bool,
    kernel_type: str,
    kappa: float,
    m2l_mode: str,
    pde_conforming: bool,
) -> None:
    """``solve_batch`` / ``eval_batch`` (K=1,4,8) match looped single-RHS < 1e-13."""
    _ctx, queue = _cl_ctx_queue()
    q_order = 4
    level = 3
    plan, _pts, w_np = _build_mesh_plan(
        queue, dim=dim, q_order=q_order, level=level, adaptive=adaptive
    )
    tbl = (
        _get_nft(
            queue,
            plan,
            dim=dim,
            q_order=q_order,
            kernel_name="Laplace",
            shared_table_cache=shared_table_cache,
        )
        if pde_conforming
        else None
    )
    solver = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        near_field_table=tbl,
        tol=1e-7,
        m2l_mode=m2l_mode,
        precision="fp64",
        kernel_type=kernel_type,
        kappa=kappa,
        pde_conforming=pde_conforming,
        backend="loopty-c",
    )
    rng = np.random.default_rng(1234 + dim * 10 + int(adaptive))
    n_pts = int(plan.traversal.tree.nsources)
    excl_l1 = not pde_conforming

    # Warmup once so all host mirrors and List-3/4 caches are populated
    f_warm = rng.standard_normal((2, n_pts))
    solver.solve_batch(f_warm * w_np[None, :], f_warm, exclude_list1=excl_l1)

    for k_rhs in (1, 4, 8):
        f_batch = rng.standard_normal((k_rhs, n_pts))
        fw_batch = np.ascontiguousarray(f_batch * w_np[None, :], dtype=np.float64)
        td: dict[str, Any] = {}
        u_batch = _assert_zero_opencl_launches(
            monkeypatch,
            lambda fw=fw_batch, fb=f_batch, t=td: solver.solve_batch(
                fw, fb, exclude_list1=excl_l1, timing_data=t
            ),
        )
        assert u_batch.shape == (k_rhs, n_pts)
        assert "multipole_to_local" in td

        u_ref = np.stack(
            [
                _unwrap_pot(
                    queue,
                    solver.solve(fw_batch[i], f_batch[i], exclude_list1=excl_l1),
                )
                for i in range(k_rhs)
            ],
            axis=0,
        )
        assert _rel_l2(u_batch, u_ref) < 1e-13

        if k_rhs == 4:
            # Verify trailing rhs_axis=-1 and eval_batch alias
            u_trailing = _assert_zero_opencl_launches(
                monkeypatch,
                lambda fw=fw_batch, fb=f_batch: solver.eval_batch(
                    np.ascontiguousarray(fw.T),
                    np.ascontiguousarray(fb.T),
                    rhs_axis=-1,
                    exclude_list1=excl_l1,
                ),
            )
            assert u_trailing.shape == (n_pts, k_rhs)
            assert _rel_l2(u_trailing.T, u_ref) < 1e-13


def test_pde_conforming_eval_direct_batch_parity(
    monkeypatch: pytest.MonkeyPatch,
    shared_table_cache: Any,
) -> None:
    """``TaylorM2LPDEConformingEngine.eval_direct_batch`` matches single-RHS."""
    _ctx, queue = _cl_ctx_queue()
    plan, _pts, _w = _build_mesh_plan(
        queue, dim=3, q_order=4, level=3, adaptive=False
    )
    tbl = _get_nft(
        queue,
        plan,
        dim=3,
        q_order=4,
        kernel_name="Laplace",
        shared_table_cache=shared_table_cache,
    )
    solver = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=4,
        near_field_table=tbl,
        tol=1e-7,
        m2l_mode="monomial_exp",
        precision="fp64",
        pde_conforming=True,
        backend="loopty-c",
    )
    eng = solver._pde_conforming_engine
    assert eng is not None
    rng = np.random.default_rng(77)
    n_pts = int(plan.traversal.tree.nsources)
    f_cols = np.ascontiguousarray(rng.standard_normal((n_pts, 4)), dtype=np.float64)

    # Warmup
    eng.eval_direct_batch(f_cols)
    pot_b, u_h = _assert_zero_opencl_launches(
        monkeypatch, lambda: eng.eval_direct_batch(f_cols, defer_decode=False)
    )
    assert u_h is None
    assert pot_b.shape == (n_pts, 4)

    ref_cols = np.column_stack(
        [
            _unwrap_pot(queue, eng.eval_direct(f_cols[:, i], defer_decode=False)[0])
            for i in range(4)
        ]
    )
    assert _rel_l2(pot_b, ref_cols) < 1e-13


# ---------------------------------------------------------------------------
# 3. Track 4: 12-Digit FP64 3D Volume IE via Mixed-Precision FGMRES (loopty-c)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _fgmres_laplace_3d_reference(shared_table_cache: Any) -> dict[str, Any]:
    """Compute the 12-digit FP64 FGMRES reference once for both inner precisions."""
    _ctx, queue = _cl_ctx_queue()
    q_order = 4
    level = 3
    plan, pts, w_np = _build_mesh_plan(
        queue, dim=3, q_order=q_order, level=level, adaptive=False
    )
    tbl = _get_nft(
        queue,
        plan,
        dim=3,
        q_order=q_order,
        kernel_name="Laplace",
        shared_table_cache=shared_table_cache,
    )
    r2 = np.sum(pts * pts, axis=1)
    contrast = np.ascontiguousarray(
        60.0 * (1.0 + 0.5 * np.cos(4.0 * pts[:, 0])) * np.exp(-3.0 * r2),
        dtype=np.float64,
    )
    rhs = np.ascontiguousarray(
        np.exp(-8.0 * r2) * (1.0 + 0.3 * pts[:, 0] - 0.2 * pts[:, 1]),
        dtype=np.float64,
    )
    s64 = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        near_field_table=tbl,
        tol=1e-12,
        m2l_mode="monomial_exp",
        precision="fp64",
        pde_conforming=True,
        backend="loopty-c",
    )
    # Warmup outer FP64 Native-C engine once before asserting 0 OpenCL launches
    s64.solve(rhs * w_np, rhs, canonical_src_weights=True)

    def a64_op(v: np.ndarray) -> np.ndarray:
        return v + contrast * _unwrap_pot(
            queue, s64.solve(v * w_np, v, canonical_src_weights=True)
        )

    ref = fgmres(a64_op, rhs, rtol=1e-12, maxiter=100, verify_true_residual=True)
    assert ref.converged is True
    assert ref.true_rel_residual is not None
    assert ref.true_rel_residual < 1e-12
    assert ref.outer_fp64_matvecs >= 10
    return {
        "queue": queue,
        "q_order": q_order,
        "plan": plan,
        "w_np": w_np,
        "tbl": tbl,
        "contrast": contrast,
        "rhs": rhs,
        "s64": s64,
        "ref": ref,
    }


@pytest.mark.parametrize("inner_precision", ["fp32", "fp16_mixed"])
def test_mixed_precision_fgmres_3d_volume_ie_taylor_loopty_c(
    monkeypatch: pytest.MonkeyPatch,
    _fgmres_laplace_3d_reference: dict[str, Any],
    inner_precision: str,
) -> None:
    """12-digit FP64 3D Volume IE via FGMRES + TaylorM2L (0 OpenCL launches)."""
    data = _fgmres_laplace_3d_reference
    queue = data["queue"]
    q_order = data["q_order"]
    plan = data["plan"]
    w_np = data["w_np"]
    tbl = data["tbl"]
    contrast = data["contrast"]
    rhs = data["rhs"]
    s64 = data["s64"]
    ref = data["ref"]

    inner_tol = 1e-5 if inner_precision == "fp32" else 1e-2
    s_lo = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        near_field_table=tbl,
        tol=inner_tol,
        m2l_mode="monomial_exp",
        precision=inner_precision,
        dtype=np.float32,
        pde_conforming=True,
        backend="loopty-c",
    )
    # Warmup inner Native-C engine once before asserting 0 OpenCL launches
    rhs32 = rhs.astype(np.float32)
    w32 = w_np.astype(np.float32)
    s_lo.solve(rhs32 * w32, rhs32, canonical_src_weights=True)

    res = _assert_zero_opencl_launches(
        monkeypatch,
        lambda: solve_volume_ie_mixed_precision(
            queue,
            plan,
            "laplace",
            rhs,
            contrast,
            backend="loopty-c",
            method="fgmres",
            inner_precision=inner_precision,
            rtol=1e-12,
            outer_eps=1e-12,
            q_order=q_order,
            q_weights=w_np,
            near_field_table=tbl,
            m2l_mode="monomial_exp",
            outer_solver=s64,
            inner_solvers={inner_precision: s_lo},
            verify_true_residual=True,
        ),
    )
    assert isinstance(res.x, np.ndarray)
    assert res.x.dtype == np.float64
    assert res.converged is True
    assert res.true_rel_residual is not None
    assert res.true_rel_residual < 1e-12
    assert res.outer_fp64_matvecs < ref.outer_fp64_matvecs
    assert res.speedup_breakdown.get("cpu_backend") == "loopty-c"
    assert _rel_l2(res.x, ref.x) < 1e-11


def test_mixed_precision_fgmres_3d_yukawa_taylor_loopty_c() -> None:
    """12-digit FP64 3D Yukawa Volume IE via ``taylor_m2l`` + ``loopty-c``."""
    _ctx, queue = _cl_ctx_queue()
    q_order = 4
    level = 3
    lam = 1.5
    plan, pts, w_np = _build_mesh_plan(
        queue, dim=3, q_order=q_order, level=level, adaptive=False
    )
    tbl = _get_nft(
        queue, plan, dim=3, q_order=q_order, kernel_name="Yukawa", lam=lam
    )
    r2 = np.sum(pts * pts, axis=1)
    contrast = np.ascontiguousarray(45.0 * np.exp(-3.0 * r2), dtype=np.float64)
    rhs = np.ascontiguousarray(
        np.exp(-8.0 * r2) * (1.0 + 0.25 * pts[:, 0]), dtype=np.float64
    )

    res = solve_volume_ie_mixed_precision(
        queue,
        plan,
        "yukawa",
        rhs,
        contrast,
        lam=lam,
        backend="taylor_m2l",
        cpu_backend="loopty-c",
        method="fgmres",
        inner_precision="fp32",
        rtol=1e-12,
        outer_eps=1e-12,
        q_order=q_order,
        q_weights=w_np,
        near_field_table=tbl,
        m2l_mode="monomial_exp",
        verify_true_residual=True,
    )
    assert res.converged is True
    assert res.true_rel_residual is not None
    assert res.true_rel_residual < 1e-12
    assert res.outer_fp64_matvecs <= 6
    assert res.speedup_breakdown.get("cpu_backend") == "loopty-c"


def test_wave12c_coderabbit_edge_cases(shared_table_cache: Any) -> None:
    """Verify FP16 per-RHS scale, per-RHS canonical check, and solver guards."""
    _ctx, queue = _cl_ctx_queue()
    q_order = 4
    level = 2
    plan, pts, w_np = _build_mesh_plan(
        queue, dim=3, q_order=q_order, level=level, adaptive=False
    )
    tbl = _get_nft(
        queue,
        plan,
        dim=3,
        q_order=q_order,
        kernel_name="Laplace",
        shared_table_cache=shared_table_cache,
    )
    n_pts = int(plan.traversal.tree.nsources)
    r2 = np.sum(pts * pts, axis=1)
    f0 = np.exp(-4.0 * r2).astype(np.float64)

    # 1. FP16 per-(box, RHS) scale: 1.0 and 1e-10 amplitudes stay independent
    s_fp16 = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        near_field_table=tbl,
        tol=1e-2,
        m2l_mode="monomial_exp",
        precision="fp16_mixed",
        dtype=np.float32,
        pde_conforming=True,
        backend="loopty-c",
    )
    sf_pair = np.stack([f0, 1e-10 * f0]).astype(np.float32)
    sw_pair = (sf_pair * w_np.astype(np.float32)[None, :]).astype(np.float32)
    out_pair = s_fp16.solve_batch(sw_pair, sf_pair, rhs_axis=0)
    ref_small = _unwrap_pot(queue, s_fp16.solve(sw_pair[1], sf_pair[1]))
    assert _rel_l2(out_pair[1], ref_small) < 1e-4

    # 2. Per-RHS canonical-weight check catches non-canonical RHS 1
    s64 = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=q_order,
        near_field_table=tbl,
        tol=1e-9,
        m2l_mode="monomial_exp",
        precision="fp64",
        pde_conforming=True,
        backend="loopty-c",
    )
    sf_mix = np.stack([f0, f0])
    sw_mix = np.stack([f0 * w_np, np.zeros_like(f0)])
    out_mix = s64.solve_batch(sw_mix, sf_mix, rhs_axis=0)
    ref_1 = _unwrap_pot(queue, s64.solve(sw_mix[1], sf_mix[1]))
    assert _rel_l2(out_mix[1], ref_1) < 1e-13

    # 3. Missing near_field_table guard, use_native_c=True, device contrast,
    #    and complex density with real Laplace kernel
    contrast = np.ascontiguousarray(15.0 * np.exp(-3.0 * r2), dtype=np.float64)
    rhs_r = np.ascontiguousarray(np.exp(-6.0 * r2), dtype=np.float64)
    with pytest.raises(ValueError, match="near_field_table"):
        solve_volume_ie_mixed_precision(
            queue,
            plan,
            "laplace",
            rhs_r,
            contrast,
            backend="taylor_m2l",
            use_native_c=True,
            q_order=q_order,
            q_weights=w_np,
            near_field_table=None,
        )

    contrast_dev = cla.to_device(queue, contrast)
    rhs_dev = cla.to_device(queue, rhs_r)
    res_dev = solve_volume_ie_mixed_precision(
        queue,
        plan,
        "laplace",
        rhs_dev,
        contrast_dev,
        backend="taylor_m2l",
        use_native_c=True,
        inner_precision="fp32",
        rtol=1e-10,
        outer_eps=1e-10,
        q_order=q_order,
        q_weights=w_np,
        near_field_table=tbl,
        verify_true_residual=True,
    )
    assert res_dev.converged is True
    assert res_dev.true_rel_residual is not None
    assert res_dev.true_rel_residual < 1e-10
    assert res_dev.vram_bytes.get("fp64_bytes", 0) > 0

    rhs_c = (rhs_r + 0.5j * np.exp(-5.0 * r2)).astype(np.complex128)
    res_c = solve_volume_ie_mixed_precision(
        queue,
        plan,
        "laplace",
        rhs_c,
        contrast,
        backend="loopty-c",
        inner_precision="fp32",
        rtol=1e-10,
        outer_eps=1e-10,
        q_order=q_order,
        q_weights=w_np,
        near_field_table=tbl,
        verify_true_residual=True,
    )
    assert res_c.converged is True
    assert np.iscomplexobj(res_c.x)
    assert res_c.true_rel_residual is not None
    assert res_c.true_rel_residual < 1e-10
    assert float(np.linalg.norm(np.imag(res_c.x))) > 1e-3
    assert n_pts == rhs_c.size
