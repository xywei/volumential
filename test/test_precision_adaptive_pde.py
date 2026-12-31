# SPDX-License-Identifier: MIT
"""Wave-8f tests: Precision-adaptive ``sumpy_pde`` and zero-barrier streamed routing.

Verifies:
1. ``PDEConformingConfig`` validation for ``precision``, ``precision_tol``,
   ``return_work_dtype``, and ``list1_stream_gemm_threshold_bytes``.
2. Zero accidental ``double`` promotion in emitted OpenCL C, ``0 REFUTED``
   Loopty obligations, and ``0`` high-severity GPU cost-model warnings across
   ``float32`` / ``complex64`` / binary16-unpack ``pde_conforming`` kernels.
3. Wave-7b zero-barrier streamed 3D ``q=12, 14`` dense List-1 routing
   (``pde_stream_case_list1_tiled`` by default; ``pde_stream_case_list1_gemm``
   only when ``force_gemm=True`` or table bytes exceed the L2 threshold).
4. End-to-end 2D & 3D ``sumpy_pde`` accuracy, VRAM/table reduction, scale
   invariance (``1e5 * rho`` & ``1e-5 * rho``), ``mixed`` stage split, and
   ``auto`` precision dispatch across Laplace (``q=4, 6, 8``) and 3D
   Helmholtz (``complex64``).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, decided_facts, emit_code
from loopty.perf.cost_model import analyze_schedule

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sknl

from volumential._runtime.schedule import specialize_schedule
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.kernels import (
    _STREAM_GEMM_L2_THRESHOLD_BYTES,
    _choose_gpu_stream_tile_b,
    _should_use_streamed_gemm,
    build_pde_list1_stream_plan,
    pde_compressed_list1_gpu_tiled_schedule,
    pde_list1_svd_project_schedule,
    pde_list1_svd_reconstruct_schedule,
    pde_octant_butterfly_scatter_schedule,
    pde_parity_matvec_schedule,
    pde_stream_case_list1_gemm_schedule,
    pde_stream_case_list1_tiled_schedule,
    pde_unpack_fp16_col_scaled,
    pde_unpack_fp16_col_scaled_schedule,
    run_streamed_list1,
)
from volumential.fmm.sumpy import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


def _reclaim_host_memory() -> None:
    """Force GC and return freed glibc arenas to the OS on Linux."""
    gc.collect()
    if sys.platform == "linux":
        with contextlib.suppress(Exception):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(scope="module")
def _pde_prec_cl_queue(fp64_queue):
    """Shared fp64 OpenCL context and command queue for precision-adaptive tests."""
    return fp64_queue.context, fp64_queue


@pytest.fixture(scope="module")
def _pde_prec_geom(_pde_prec_cl_queue):
    """Single-slot cache of 2D/3D meshes and FMM traversals (bounds peak RSS)."""
    ctx, queue = _pde_prec_cl_queue
    cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, object]] = {}

    def _get(dim: int, q_order: int, nlevels: int):
        key = (int(dim), int(q_order), int(nlevels))
        if key not in cache:
            # Evict previous geometry before allocating a new one so 3D trees do
            # not accumulate simultaneously in xdist workers.
            if cache:
                cache.clear()
                _reclaim_host_memory()
            mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
            mesh = mesh_cls(q_order, nlevels, a=-0.5, b=0.5, queue=queue)
            q_pts, q_w, _tree, trav = build_geometry_info(
                ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
            )
            pts = np.stack([q_pts[d].get(queue=queue) for d in range(dim)], axis=0)
            q_weights = q_w.get(queue=queue)
            cache[key] = (pts, q_weights, trav)
        return cache[key]

    yield _get
    cache.clear()
    _reclaim_host_memory()


@pytest.fixture(scope="module")
def _pde_prec_tables(tmp_path_factory, _pde_prec_cl_queue):
    """Single-slot in-memory table cache backed by on-disk SQLite files."""
    _ctx, queue = _pde_prec_cl_queue
    root_dir = tmp_path_factory.mktemp("wave8f_pde_prec_tables")
    cache: dict[tuple[str, int, int], tuple[object, np.dtype, dict, object]] = {}

    def _get(knl_name: str, dim: int, q_order: int):
        key = (knl_name, int(dim), int(q_order))
        if key in cache:
            return cache[key]
        # Keep at most one near-field table resident in RAM (SQLite stays on
        # disk for fast reload if needed) to cap 3D q=8 / Helmholtz peak RSS.
        if cache:
            cache.clear()
            _reclaim_host_memory()
        if knl_name == "laplace":
            knl = sknl.LaplaceKernel(dim)
            dtype = np.dtype(np.float64)
            kextra: dict[str, object] = {}
            with NearFieldInteractionTableManager(
                str(root_dir / f"lap{dim}d_q{q_order}.sqlite"),
                root_extent=1.0,
                dtype=dtype,
                queue=queue,
                progress_bar=False,
            ) as tm:
                tbl, _ = tm.get_table(
                    dim,
                    "Laplace",
                    q_order=q_order,
                    sumpy_knl=knl,
                    source_box_level=1,
                    queue=queue,
                    builder="identity",
                )
        else:
            knl = sknl.HelmholtzKernel(dim, helmholtz_k_name="k")
            dtype = np.dtype(np.complex128)
            kextra = {"k": 1.2}
            bcfg = DuffyBuildConfig(
                radial_rule="tanh-sinh-fast",
                regular_quad_order=2,
                radial_quad_order=3,
            )
            with NearFieldInteractionTableManager(
                str(root_dir / f"helm{dim}d_q{q_order}.sqlite"),
                root_extent=1.0,
                dtype=dtype,
                queue=queue,
                progress_bar=False,
            ) as tm:
                tbl, _ = tm.get_table(
                    dim,
                    "Helmholtz",
                    q_order=q_order,
                    sumpy_knl=knl,
                    source_box_level=1,
                    queue=queue,
                    build_config=bcfg,
                    **kextra,
                )
        cache[key] = (knl, dtype, kextra, tbl)
        return cache[key]

    yield _get
    cache.clear()
    _reclaim_host_memory()


def _run_sumpy_pde(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    trav: object,
    knl: object,
    dtype: np.dtype,
    kextra: dict,
    tbl: object,
    q_order: int,
    rho_np: np.ndarray,
    q_weights: np.ndarray,
    cfg: PDEConformingConfig,
    *,
    fmm_order: int = 6,
):
    """Execute ``drive_volume_fmm`` with *cfg* and return ``(meta, pot_host)``.

    Immediately releases engine buffers and device memory pools so sequential
    precision modes (``fp64`` / ``fp32`` / ``fp16`` / ``mixed``) never retain
    multiple 3D near-field engines in memory simultaneously.
    """
    ti = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl],
    )
    w = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        dtype,
        lambda *_: int(fmm_order),
        {repr(knl): tbl},
        int(q_order),
        kernel_extra_kwargs=kextra,
        pde_conforming=cfg,
    )
    eng = w._pde_conforming_engine
    assert eng is not None and eng.ensure_ready()
    src_w = cla.to_device(
        queue, np.ascontiguousarray(rho_np * q_weights, dtype=dtype)
    )
    mode_c = cla.to_device(queue, np.ascontiguousarray(rho_np, dtype=dtype))
    pot = drive_volume_fmm(trav, w, src_w, mode_c)[0].get(queue=queue)
    assert eng._mem_pool.held_blocks == 0
    meta = SimpleNamespace(
        table_bytes=eng.table_bytes,
        precision_report=eng.precision_report,
    )
    eng._mem_pool.free_held()
    queue.finish()
    del eng, w, ti, src_w, mode_c
    _reclaim_host_memory()
    return meta, pot


# {{{ 1. Config validation


def test_precision_and_stream_gemm_config_validation() -> None:
    """Validate Wave-8f precision and streamed-GEMM config options."""
    default_cfg = PDEConformingConfig()
    assert default_cfg.precision == "fp64"
    assert default_cfg.precision_tol is None
    assert default_cfg.return_work_dtype is False
    assert default_cfg.list1_stream_gemm_threshold_bytes == 16 * 1024 * 1024

    for mode in ("fp64", "fp32", "fp16", "mixed", "auto"):
        cfg = PDEConformingConfig(precision=mode)
        assert cfg.precision == mode

    assert PDEConformingConfig(precision_tol=1e-5).precision_tol == 1e-5
    assert PDEConformingConfig(return_work_dtype=True).return_work_dtype is True
    assert (
        PDEConformingConfig(
            list1_stream_gemm_threshold_bytes=1
        ).list1_stream_gemm_threshold_bytes
        == 1
    )

    with pytest.raises(ValueError, match="precision"):
        PDEConformingConfig(precision="bf16")  # type: ignore[arg-type]

    for bad_tol in (True, "1e-5"):
        with pytest.raises(TypeError, match="precision_tol"):
            PDEConformingConfig(precision_tol=bad_tol)  # type: ignore[arg-type]
    for bad_tol in (0.0, -1e-5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="precision_tol"):
            PDEConformingConfig(precision_tol=bad_tol)

    with pytest.raises(TypeError, match="return_work_dtype"):
        PDEConformingConfig(return_work_dtype=1)  # type: ignore[arg-type]

    for bad_threshold in (True, 1.5):
        with pytest.raises(TypeError, match="list1_stream_gemm_threshold_bytes"):
            PDEConformingConfig(
                list1_stream_gemm_threshold_bytes=bad_threshold  # type: ignore[arg-type]
            )
    assert (
        PDEConformingConfig(
            list1_stream_gemm_threshold_bytes=0
        ).list1_stream_gemm_threshold_bytes
        == 0
    )
    with pytest.raises(ValueError, match="list1_stream_gemm_threshold_bytes"):
        PDEConformingConfig(list1_stream_gemm_threshold_bytes=-1)


# }}}


# {{{ 2. Static verification: zero-double OpenCL C, 0 REFUTED, 0 high GPU warnings


def test_fp32_complex64_opencl_c_zero_double_and_zero_high_warnings() -> None:
    """Confirm FP32/Complex64 PDE kernels emit zero ``double`` & high warnings."""
    oracle = IslOracle()
    for fact in decided_facts(pde_unpack_fp16_col_scaled.term):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            verdict = oracle.decide(fact.term)
            assert verdict.ok, f"{fact} -> {verdict}"

    double_tok = re.compile(r"\bdouble\b")
    for dt in (np.dtype(np.float32), np.dtype(np.complex64)):
        schedules = [
            (
                "list1_gpu_tiled",
                pde_compressed_list1_gpu_tiled_schedule(8, 64, val_dtype=dt),
                {"n_tiles": 512, "n_src": 208, "n_tgt": 196, "n_h": 196},
                True,
            ),
            (
                "stream_case_tiled",
                pde_stream_case_list1_tiled_schedule(8, 64, val_dtype=dt),
                {"n_tiles": 512, "n_src": 208, "n_tgt": 196, "n_h": 196},
                True,
            ),
            (
                "stream_case_gemm",
                pde_stream_case_list1_gemm_schedule(
                    2, 16, 2, 16, 8, val_dtype=dt
                ),
                {"n_gm": 32, "n_gn": 8, "n_src": 208, "n_tgt": 196, "n_h": 196},
                True,
            ),
            (
                "svd_project",
                pde_list1_svd_project_schedule("gpu", 8, 64, val_dtype=dt),
                {"n_tiles": 512, "n_src": 208, "rank": 32},
                True,
            ),
            (
                "svd_reconstruct",
                pde_list1_svd_reconstruct_schedule("gpu", 8, 64, val_dtype=dt),
                {"n_tiles": 512, "rank": 32, "n_tgt": 196},
                True,
            ),
            (
                "parity_matvec",
                specialize_schedule(
                    pde_parity_matvec_schedule("gpu", 64, 1),
                    ("T_val", dt),
                    ("T_out", dt),
                    ("accumulate", False),
                ),
                {"n_boxes": 512, "n_in": 208, "n_out": 196},
                True,
            ),
            (
                "octant_butterfly",
                specialize_schedule(
                    pde_octant_butterfly_scatter_schedule("gpu", 64, 1),
                    ("T_val", dt),
                    ("T_out", dt),
                    ("accumulate", False),
                ),
                {"n_boxes": 512, "n_q": 216},
                False,
            ),
        ]
        for label, sched, hints, check_hi in schedules:
            src = emit_code(sched)
            assert double_tok.search(src) is None, (
                f"Unexpected 'double' in {label} ({dt}):\n{src[:500]}"
            )
            if check_hi:
                rep = analyze_schedule(
                    sched, device="generic_gpu", shape_hints=hints
                )
                hi = [w for w in rep.warnings if w.severity == "high"]
                assert not hi, f"{label} ({dt}) high warnings: {hi}"

    unpack_sched = pde_unpack_fp16_col_scaled_schedule("gpu", 64, 1)
    unpack_src = emit_code(unpack_sched)
    assert double_tok.search(unpack_src) is None
    rep_u = analyze_schedule(
        unpack_sched,
        device="generic_gpu",
        shape_hints={"n_src": 448, "n_tgt": 841},
    )
    assert not [w for w in rep_u.warnings if w.severity == "high"]


# }}}


# {{{ 3. Wave-7b zero-barrier streamed 3D q=12, 14 dense routing


def test_streamed_3d_q12_q14_routes_to_zero_barrier_tiled(
    _pde_prec_cl_queue,
) -> None:
    """Streamed 3D q=12, 14 dense cases route to zero-barrier tiled by default."""
    _ctx, queue = _pde_prec_cl_queue
    fake_discrete_gpu = SimpleNamespace(
        device=SimpleNamespace(
            max_work_group_size=1024,
            local_mem_size=49152,
        )
    )

    # 3D q=12 (448 x 841) and q=14 (672 x 1296) dense cases fit inside the
    # 16 MiB L2 threshold in both FP64 and FP32 -> zero-barrier tiled!
    for n_src, n_tgt in ((448, 841), (672, 1296)):
        for dt in (np.dtype(np.float64), np.dtype(np.float32)):
            assert not _should_use_streamed_gemm(
                n_src,
                n_tgt,
                dt,
                gemm_threshold_bytes=_STREAM_GEMM_L2_THRESHOLD_BYTES,
                force_gemm=False,
            )
            tb = _choose_gpu_stream_tile_b(
                fake_discrete_gpu,
                n_tgt,
                dt,
                n_src=n_src,
                gemm_threshold_bytes=_STREAM_GEMM_L2_THRESHOLD_BYTES,
            )
            # Zero-barrier tiled picks 16 (<=128 B acc, no spill) vs GEMM 32.
            assert tb == 16

            # Opt-in force_gemm or tiny threshold still activates GEMM.
            assert _should_use_streamed_gemm(
                n_src,
                n_tgt,
                dt,
                gemm_threshold_bytes=_STREAM_GEMM_L2_THRESHOLD_BYTES,
                force_gemm=True,
            )
            assert _should_use_streamed_gemm(
                n_src,
                n_tgt,
                dt,
                gemm_threshold_bytes=1,
                force_gemm=False,
            )

    # Numerical parity between default zero-barrier streamed path and opt-in GEMM
    rng = np.random.default_rng(42)
    n_boxes, n_src, n_tgt, n_cases = 24, 64, 48, 3
    starts = np.arange(0, n_boxes * n_cases + 1, n_cases, dtype=np.int32)
    sboxes = rng.integers(0, n_boxes, size=n_boxes * n_cases, dtype=np.int32)
    cids = np.tile(np.arange(n_cases, dtype=np.int32), n_boxes)
    for dt in (np.float64, np.float32):
        scales = rng.uniform(0.5, 1.5, size=n_boxes * n_cases).astype(dt)
        src_l2 = rng.standard_normal((n_boxes, n_src)).astype(dt)
        t_cases = rng.standard_normal((n_cases, n_src, n_tgt)).astype(dt)
        plan = build_pde_list1_stream_plan(
            queue, starts, sboxes, cids, scales, tile_b=8
        )
        src_dev = cla.to_device(queue, src_l2)
        u_tiled = cla.empty(
            queue, (n_boxes + plan.pad_rows, n_tgt), dtype=dt
        )
        u_gemm = cla.empty(
            queue, (n_boxes + plan.pad_rows, n_tgt), dtype=dt
        )
        ev1 = run_streamed_list1(
            queue, src_dev, t_cases, plan, u_tiled, force_gemm=False
        )
        ev2 = run_streamed_list1(
            queue, src_dev, t_cases, plan, u_gemm, force_gemm=True
        )
        ev1.wait()
        ev2.wait()
        a = u_tiled[:n_boxes].get(queue=queue)
        b = u_gemm[:n_boxes].get(queue=queue)
        tol = 1e-13 if dt is np.float64 else 1e-5
        assert np.linalg.norm(a - b) / np.linalg.norm(a) < tol


# }}}


# {{{ 4. End-to-end precision-adaptive sumpy_pde parity, VRAM, & scale invariance


def test_precision_adaptive_2d_laplace(
    _pde_prec_cl_queue, _pde_prec_geom, _pde_prec_tables
) -> None:
    """2D Laplace q=6: fp64/fp32/fp16 (scale-invariant)/mixed accuracy & VRAM."""
    ctx, queue = _pde_prec_cl_queue
    q = 6
    pts, q_w, trav = _pde_prec_geom(2, q, 3)
    knl, dtype, kextra, tbl = _pde_prec_tables("laplace", 2, q)
    r2 = np.sum((pts - np.array([[0.05], [-0.03]])) ** 2, axis=0)
    rho = np.ascontiguousarray(
        np.exp(-15.0 * r2) * (1.0 + 0.3 * pts[0]), dtype=dtype
    )

    eng_def, ref_def = _run_sumpy_pde(
        ctx, queue, trav, knl, dtype, kextra, tbl, q, rho, q_w, PDEConformingConfig()
    )
    eng64, pot64 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp64"),
    )
    assert np.array_equal(pot64, ref_def)
    assert eng64.precision_report is not None
    assert eng64.precision_report.resolved == "fp64"
    tb64 = eng_def.table_bytes

    # FP32: < 1e-5 rel L2, ~0.5x table bytes, return_work_dtype=True -> float32
    eng32, pot32 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp32"),
    )
    rel32 = float(np.linalg.norm(pot32 - ref_def) / np.linalg.norm(ref_def))
    assert rel32 < 1e-5, f"2D fp32 rel_l2={rel32:.3e}"
    assert pot32.dtype == np.dtype(np.float64)
    assert eng32.table_bytes <= int(0.55 * tb64)
    assert eng32.precision_report is not None
    assert eng32.precision_report.resolved == "fp32"

    _, pot32_wd = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp32", return_work_dtype=True),
    )
    assert pot32_wd.dtype == np.dtype(np.float32)
    assert float(np.linalg.norm(pot32_wd - ref_def) / np.linalg.norm(ref_def)) < 1e-5

    # FP16: < 5e-3 rel L2, ~0.25x table bytes, exact scale invariance at 1e5 & 1e-5
    for sc in (1.0, 1e5, 1e-5):
        eng16, pot16 = _run_sumpy_pde(
            ctx,
            queue,
            trav,
            knl,
            dtype,
            kextra,
            tbl,
            q,
            rho * sc,
            q_w,
            PDEConformingConfig(precision="fp16"),
        )
        assert np.all(np.isfinite(pot16))
        rel16 = float(
            np.linalg.norm(pot16 / sc - ref_def) / np.linalg.norm(ref_def)
        )
        assert rel16 < 5e-3, f"2D fp16 (scale={sc:.0e}) rel_l2={rel16:.3e}"
        if sc == 1.0:
            assert eng16.table_bytes <= int(0.32 * tb64)
            assert eng16.precision_report is not None
            assert eng16.precision_report.resolved == "fp16"

    # Mixed: tighter than pure fp32, exact FP64 List-1 + FP32 far-field P2M/L2P
    eng_m, pot_m = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="mixed"),
    )
    rel_m = float(np.linalg.norm(pot_m - ref_def) / np.linalg.norm(ref_def))
    assert rel_m < 1e-6, f"2D mixed rel_l2={rel_m:.3e}"
    assert eng_m.precision_report is not None
    assert eng_m.precision_report.resolved == "mixed"
    assert eng_m.precision_report.stage_dtypes["list1"] == "float64"
    assert eng_m.precision_report.stage_dtypes["p2m"] == "float32"
    assert eng_m.precision_report.stage_dtypes["l2p"] == "float32"


@pytest.mark.parametrize("q_order", [6, 8])
def test_precision_adaptive_3d_laplace(
    _pde_prec_cl_queue, _pde_prec_geom, _pde_prec_tables, q_order: int
) -> None:
    """3D Laplace q=6, 8 (with Wave-8a SVD): fp64/fp32/fp16/mixed parity & VRAM."""
    ctx, queue = _pde_prec_cl_queue
    pts, q_w, trav = _pde_prec_geom(3, q_order, 2)
    knl, dtype, kextra, tbl = _pde_prec_tables("laplace", 3, q_order)
    r2 = np.sum((pts - np.array([[0.05], [-0.03], [0.02]])) ** 2, axis=0)
    rho = np.ascontiguousarray(
        np.exp(-20.0 * r2) * (1.0 + 0.25 * pts[0]), dtype=dtype
    )

    eng64, ref64 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q_order,
        rho,
        q_w,
        PDEConformingConfig(precision="fp64"),
    )
    tb64 = eng64.table_bytes

    eng32, pot32 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q_order,
        rho,
        q_w,
        PDEConformingConfig(precision="fp32"),
    )
    rel32 = float(np.linalg.norm(pot32 - ref64) / np.linalg.norm(ref64))
    assert rel32 < 1e-5, f"3D q={q_order} fp32 rel_l2={rel32:.3e}"
    assert eng32.table_bytes <= int(0.55 * tb64)

    _, pot32_wd = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q_order,
        rho,
        q_w,
        PDEConformingConfig(precision="fp32", return_work_dtype=True),
    )
    assert pot32_wd.dtype == np.dtype(np.float32)
    assert float(np.linalg.norm(pot32_wd - ref64) / np.linalg.norm(ref64)) < 1e-5

    scales = (1.0, 1e5, 1e-5) if q_order == 6 else (1.0,)
    for sc in scales:
        eng16, pot16 = _run_sumpy_pde(
            ctx,
            queue,
            trav,
            knl,
            dtype,
            kextra,
            tbl,
            q_order,
            rho * sc,
            q_w,
            PDEConformingConfig(precision="fp16"),
        )
        assert np.all(np.isfinite(pot16))
        rel16 = float(
            np.linalg.norm(pot16 / sc - ref64) / np.linalg.norm(ref64)
        )
        assert rel16 < 5e-3, f"3D q={q_order} fp16 (sc={sc:.0e}) rel_l2={rel16:.3e}"
        if sc == 1.0:
            # At q=6 all cases are binary16 (~0.25x); at q=8 SVD factors are fp32
            # while dense cases (self) are binary16 (< 0.45x of fp64 SVD+dense).
            assert eng16.table_bytes < int(0.50 * tb64)

    eng_m, pot_m = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q_order,
        rho,
        q_w,
        PDEConformingConfig(precision="mixed"),
    )
    rel_m = float(np.linalg.norm(pot_m - ref64) / np.linalg.norm(ref64))
    assert rel_m < 1e-6, f"3D q={q_order} mixed rel_l2={rel_m:.3e}"
    assert eng_m.precision_report is not None
    assert eng_m.precision_report.resolved == "mixed"


def test_precision_adaptive_3d_helmholtz_complex64(
    _pde_prec_cl_queue, _pde_prec_geom, _pde_prec_tables
) -> None:
    """3D Helmholtz q=6: complex64 fp32 (< 1e-5, 0.5x table), fp16, mixed."""
    ctx, queue = _pde_prec_cl_queue
    q = 6
    pts, q_w, trav = _pde_prec_geom(3, q, 2)
    knl, dtype, kextra, tbl = _pde_prec_tables("helmholtz", 3, q)
    r2 = np.sum((pts - np.array([[0.05], [-0.03], [0.02]])) ** 2, axis=0)
    rho = np.ascontiguousarray(
        np.exp(-20.0 * r2) * (1.0 + 0.25j * np.cos(3.0 * pts[0])),
        dtype=dtype,
    )

    eng64, ref64 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp64"),
    )
    tb64 = eng64.table_bytes

    eng32, pot32 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp32"),
    )
    rel32 = float(np.linalg.norm(pot32 - ref64) / np.linalg.norm(ref64))
    assert rel32 < 1e-5, f"3D Helmholtz fp32 rel_l2={rel32:.3e}"
    assert eng32.table_bytes <= int(0.55 * tb64)
    assert eng32.precision_report is not None
    assert eng32.precision_report.stage_dtypes["list1"] == "complex64"

    _, pot32_wd = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp32", return_work_dtype=True),
    )
    assert pot32_wd.dtype == np.dtype(np.complex64)
    assert float(np.linalg.norm(pot32_wd - ref64) / np.linalg.norm(ref64)) < 1e-5

    _, pot16 = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="fp16"),
    )
    assert np.all(np.isfinite(pot16))
    assert float(np.linalg.norm(pot16 - ref64) / np.linalg.norm(ref64)) < 5e-3

    eng_m, pot_m = _run_sumpy_pde(
        ctx,
        queue,
        trav,
        knl,
        dtype,
        kextra,
        tbl,
        q,
        rho,
        q_w,
        PDEConformingConfig(precision="mixed"),
    )
    assert float(np.linalg.norm(pot_m - ref64) / np.linalg.norm(ref64)) < 1e-6
    assert eng_m.precision_report is not None
    assert eng_m.precision_report.stage_dtypes["list1"] == "complex128"
    assert eng_m.precision_report.stage_dtypes["p2m"] == "complex64"


def test_precision_auto_dispatch_and_report_telemetry(
    _pde_prec_cl_queue, _pde_prec_geom, _pde_prec_tables
) -> None:
    """Verify ``precision='auto'`` resolves from ``precision_tol`` or ``q_order``."""
    from volumential._runtime.precision import device_has_native_fp16

    ctx, queue = _pde_prec_cl_queue
    auto_coarse = (
        "fp16" if device_has_native_fp16(queue.device, backend="opencl") else "fp32"
    )
    for q, tol, expected in (
        (6, 1e-9, "fp64"),
        (6, 1e-5, "fp32"),
        (6, 1e-2, auto_coarse),
        (4, None, "fp32"),
        (6, None, "fp64"),
    ):
        pts, q_w, trav = _pde_prec_geom(2, q, 2)
        knl, dtype, kextra, tbl = _pde_prec_tables("laplace", 2, q)
        rho = np.ascontiguousarray(
            np.exp(-10.0 * np.sum(pts**2, axis=0)), dtype=dtype
        )
        eng, pot = _run_sumpy_pde(
            ctx,
            queue,
            trav,
            knl,
            dtype,
            kextra,
            tbl,
            q,
            rho,
            q_w,
            PDEConformingConfig(precision="auto", precision_tol=tol),
        )
        assert np.all(np.isfinite(pot))
        assert eng.precision_report is not None
        assert eng.precision_report.requested == "auto"
        assert eng.precision_report.resolved == expected


# }}}
