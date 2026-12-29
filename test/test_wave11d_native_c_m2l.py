# SPDX-License-Identifier: MIT
"""Wave-11d tests: Native-C AVX-512 OpenMP backend (``backend='loopty-c'``) for
``TaylorM2L`` (1D / 2D / 3D) and ``ExpM2L`` (3D).

Covers:
1. ISL obligation discharge (``0 REFUTED``, ``buildable == (True, '')``) across
   all ``TaylorM2L``, ``ExpM2L``, and ``pde_conforming`` Native-C schedules.
2. Backend config normalization (``backend='loopty-c'``, ``use_native_c=True``)
   and clean :class:`NativeCUnavailableError` when no C compiler is available.
3. End-to-end parity against ``backend='opencl'`` across:
   - 1D uniform & 2:1 adaptive ``TaylorM2L`` (Yukawa ``monomial_exp``,
     Laplace/Helmholtz ``svd``),
   - 2D uniform & 2:1 adaptive ``TaylorM2L`` (Laplace ``monomial_exp`` &
     ``pde_conforming=True`` across ``fp64`` / ``fp32`` / ``fp16_mixed``,
     Yukawa, Helmholtz complex, Biharmonic),
   - 3D uniform & 2:1 adaptive ``TaylorM2L`` (Laplace ``monomial_exp`` &
     ``svd`` + ``pde_conforming=True`` across ``fp64`` / ``fp32`` /
     ``fp16_mixed``, Yukawa, Helmholtz complex, Biharmonic),
   - 3D uniform & 2:1 adaptive ``ExpM2L`` (Laplace ``fp64`` / ``fp32`` /
     ``fp16_mixed`` direct & CGR99 merge-shift, Yukawa, +
     ``pde_conforming=True``).
4. Zero OpenCL/PoCL queue launch proof on warm ``backend='loopty-c'`` solves
   (both uniform and 2:1 adaptive with ``pde_conforming=True``) plus
   :func:`drive_native_fmm` parity.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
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
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime import native_c_backend as ncb
from volumential._runtime.native_c_backend import (
    NativeCUnavailableError,
    clear_native_c_cache,
    native_c_available,
)
from volumential.fmm._exp_m2l_native_c import clear_exp_native_c_cache
from volumential.fmm.exp_m2l import ExpM2LConfig, make_exp_m2l_solver
from volumential.fmm.native_driver import (
    build_native_fmm_plan,
    drive_native_fmm,
    to_host,
)
from volumential.fmm.pde_conforming import kernels as pde_kernels
from volumential.fmm.taylor_m2l import (
    TaylorM2LConfig,
    build_1d_dyadic_plan,
    make_taylor_m2l_solver,
)
from volumential.fmm.taylor_m2l._native_c import (
    _sched_from_spec,
    _spec_e2e_precomp,
    _spec_l2p,
    _spec_p2m,
    all_taylor_native_c_schedules,
    clear_taylor_native_c_cache,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree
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


def _trim_all_caches() -> None:
    """Release Native-C, OpenCL, and Loopy caches to keep xdist worker RSS low."""
    clear_taylor_native_c_cache()
    clear_exp_native_c_cache()
    clear_native_c_cache(remove_disk=False)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith(
            (
                "volumential._runtime.",
                "volumential.fmm.pde_conforming.",
                "volumential.fmm.taylor_m2l.",
                "volumential.fmm.exp_m2l",
                "volumential.fmm._exp_m2l_native_c",
            )
        ):
            continue
        for obj in vars(mod).values():
            if inspect.getattr_static(obj, "cache_clear", None) is not None:
                cache_clear = getattr(obj, "cache_clear", None)
                if callable(cache_clear):
                    with contextlib.suppress(Exception):
                        cache_clear()
    with contextlib.suppress(Exception):
        from loopty.backends.opencl import clear_compiled_cache

        clear_compiled_cache()
    with contextlib.suppress(Exception):
        from loopy.tools import clear_in_mem_caches

        clear_in_mem_caches()
    _cl_ctx_queue.cache_clear()
    gc.collect()
    _malloc_trim()


_NFT_CACHE: dict[tuple[Any, ...], Any] = {}
_NFT_TMPDIR_HOLDER: list[tempfile.TemporaryDirectory[str]] = []
_PROBLEM_CACHE: dict[tuple[Any, ...], tuple[Any, np.ndarray, np.ndarray]] = {}


def _get_near_field_table(
    queue: cl.CommandQueue,
    plan: Any,
    *,
    dim: int,
    q_order: int,
    kern: Any,
    ekw: dict[str, Any],
    shared_table_cache: Any = None,
) -> Any:
    """Build or fetch a cached near-field table suitable for PDE-conforming tests."""
    tree = plan.traversal.tree
    is_yukawa = isinstance(kern, sk.YukawaKernel)
    if not is_yukawa and shared_table_cache is not None:
        return shared_table_cache(
            dim,
            "Laplace",
            q_order,
            root_extent=float(tree.root_extent),
            queue=queue,
        )
    if is_yukawa:
        tboxes = np.asarray(
            to_host(queue, plan.traversal.target_boxes), dtype=np.int64
        )
        blevs = np.asarray(to_host(queue, tree.box_levels), dtype=np.int64)
        levels = tuple(sorted({int(lv) for lv in blevs[tboxes]}))
        lam = float(ekw["lam"])
        key: tuple[Any, ...] = (dim, q_order, "Yukawa", lam, levels)
    else:
        levels = (0,)
        lam = 0.0
        key = (dim, q_order, "Laplace", levels)

    if key in _NFT_CACHE:
        return _NFT_CACHE[key]

    if not _NFT_TMPDIR_HOLDER:
        _NFT_TMPDIR_HOLDER.append(
            tempfile.TemporaryDirectory(prefix="vol_wave11d_nft_")
        )
    db_path = str(Path(_NFT_TMPDIR_HOLDER[0].name) / f"nft_{dim}d_{q_order}.sqlite")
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
    if is_yukawa:
        tbl: Any = [
            tm.get_table(
                dim,
                "Yukawa",
                q_order=q_order,
                source_box_level=lv,
                queue=queue,
                build_config=cfg,
                lam=lam,
            )[0]
            for lv in levels
        ]
    else:
        tbl, _ = tm.get_table(dim, "Laplace", q_order=q_order, queue=queue)
    _NFT_CACHE[key] = tbl
    return tbl


@pytest.fixture(scope="module", autouse=True)
def _wave11d_module_teardown():
    """Keep pytest-xdist worker RSS bounded after Wave-11d tests finish."""
    yield
    _PROBLEM_CACHE.clear()
    _NFT_CACHE.clear()
    while _NFT_TMPDIR_HOLDER:
        _NFT_TMPDIR_HOLDER.pop().cleanup()
    _trim_all_caches()


def _assert_zero_refuted(sched: Schedule) -> None:
    """Assert *sched* is buildable and has 0 REFUTED ISL facts."""
    ok, reason = sched.buildable
    assert ok, f"schedule not buildable: {reason}"
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert not refuted, f"unexpected REFUTED facts: {refuted}"


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 difference ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    denom = max(float(np.linalg.norm(r)), 1e-30)
    return float(np.linalg.norm(a - r) / denom)


def _to_numpy(queue: cl.CommandQueue, arr: Any) -> np.ndarray:
    """Convert a device or host result array to a NumPy array."""
    if isinstance(arr, cla.Array):
        return np.asarray(to_host(queue, arr))
    return np.asarray(arr)


def _assert_zero_opencl_launches(
    monkeypatch: pytest.MonkeyPatch,
    fn: Any,
) -> Any:
    """Run *fn()* and assert zero OpenCL kernel launches or queue markers occur."""
    launches = 0
    markers = 0
    nd_launches = 0
    cl_nd_launches = 0

    orig_launch = Schedule.launch
    orig_marker = cl.enqueue_marker
    orig_nd = cl.enqueue_nd_range_kernel
    orig_cl_nd = getattr(cl._cl, "enqueue_nd_range_kernel", None)

    def _count_launch(self_sched, *args, **kwargs):
        nonlocal launches
        launches += 1
        return orig_launch(self_sched, *args, **kwargs)

    def _count_marker(*args, **kwargs):
        nonlocal markers
        markers += 1
        return orig_marker(*args, **kwargs)

    def _count_nd(*args, **kwargs):
        nonlocal nd_launches
        nd_launches += 1
        return orig_nd(*args, **kwargs)

    def _count_cl_nd(*args, **kwargs):
        nonlocal cl_nd_launches
        cl_nd_launches += 1
        assert orig_cl_nd is not None
        return orig_cl_nd(*args, **kwargs)

    monkeypatch.setattr(Schedule, "launch", _count_launch)
    monkeypatch.setattr(cl, "enqueue_marker", _count_marker)
    monkeypatch.setattr(cl, "enqueue_nd_range_kernel", _count_nd)
    if orig_cl_nd is not None:
        monkeypatch.setattr(cl._cl, "enqueue_nd_range_kernel", _count_cl_nd)
    try:
        out = fn()
    finally:
        monkeypatch.setattr(Schedule, "launch", orig_launch)
        monkeypatch.setattr(cl, "enqueue_marker", orig_marker)
        monkeypatch.setattr(cl, "enqueue_nd_range_kernel", orig_nd)
        if orig_cl_nd is not None:
            monkeypatch.setattr(cl._cl, "enqueue_nd_range_kernel", orig_cl_nd)

    assert launches == 0, f"expected 0 Schedule.launch calls, saw {launches}"
    assert markers == 0, f"expected 0 cl.enqueue_marker calls, saw {markers}"
    assert nd_launches == 0, (
        f"expected 0 cl.enqueue_nd_range_kernel calls, saw {nd_launches}"
    )
    assert cl_nd_launches == 0, (
        f"expected 0 _cl.enqueue_nd_range_kernel calls, saw {cl_nd_launches}"
    )
    return out


def _build_volume_problem(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    level: int,
    adaptive: bool,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Build a 2D or 3D uniform/adaptive 2:1 volume mesh, plan, and density."""
    key = (id(queue), dim, q_order, level, adaptive)
    if key in _PROBLEM_CACHE:
        return _PROBLEM_CACHE[key]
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
    if dim == 2:
        f_user = np.ascontiguousarray(
            np.exp(-4.0 * ((pts[:, 0] - 0.1) ** 2 + (pts[:, 1] + 0.08) ** 2))
            * (1.0 + 0.25 * pts[:, 0] - 0.15 * pts[:, 1]),
            dtype=np.float64,
        )
    else:
        r2 = (
            (pts[:, 0] - 0.12) ** 2
            + (pts[:, 1] + 0.08) ** 2
            + (pts[:, 2] - 0.05) ** 2
        )
        f_user = np.ascontiguousarray(
            np.exp(-8.0 * r2)
            * (1.0 + 0.3 * pts[:, 0] - 0.2 * pts[:, 1] + 0.15 * pts[:, 2]),
            dtype=np.float64,
        )
    fw_user = np.ascontiguousarray(f_user * w_np, dtype=np.float64)
    res = (plan, fw_user, f_user)
    _PROBLEM_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# 1. ISL Obligation Discharge & Backend Config Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dt", [np.float64, pytest.param(np.float32, marks=FULL)]
)
def test_wave11d_schedules_isl_discharged(dt: Any) -> None:
    """Verify 0 REFUTED ISL facts for TaylorM2L and PDE Native-C schedules.

    Exhaustive ``ExpM2L`` ISL proofs live in ``test_exp_m2l_avx512_opt.py``;
    here we verify all ``TaylorM2L`` and ``pde_conforming`` Native-C schedules.
    """
    taylor_scheds = all_taylor_native_c_schedules(dt)
    assert len(taylor_scheds) >= 30
    for sched in taylor_scheds:
        _assert_zero_refuted(sched)

    for pde_dt in (np.float64, np.float32) if dt is np.float64 else (dt,):
        for knl in (
            pde_kernels.pde_extract_modes,
            pde_kernels.pde_extract_modes_box_scale,
        ):
            k = knl.specialize(T_val=pde_dt)
            _assert_zero_refuted(
                Schedule(k, target="c").parallel(k.out.b).with_host_isa()
            )

        k_stream = pde_kernels.pde_stream_case_list1.specialize(T_val=pde_dt)
        _assert_zero_refuted(
            Schedule(k_stream, target="c")
            .expand_reduction(k_stream.u_H)
            .parallel(k_stream.b)
            .simd(k_stream.h)
            .with_host_isa()
        )
        for knl_svd in (
            pde_kernels.pde_list1_svd_project,
            pde_kernels.pde_list1_svd_reconstruct,
        ):
            k_svd = knl_svd.specialize(T_val=pde_dt, tile_b=4)
            _assert_zero_refuted(
                Schedule(k_svd, target="c").parallel(k_svd.g).with_host_isa()
            )
    if dt is np.float64:
        dt32 = np.dtype(np.float32)
        for spec in (
            _spec_p2m(dt32),
            _spec_e2e_precomp(dt32),
            _spec_l2p(dt32, True),
        ):
            _assert_zero_refuted(_sched_from_spec(spec))


def test_wave11d_zero_opencl_helper_positive_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _assert_zero_opencl_launches catches generated OpenCL launches."""
    ctx, queue = _cl_ctx_queue()
    prg = cl.Program(
        ctx,
        "__kernel void noop_wave11d(__global double *a)"
        " { a[get_global_id(0)] = 1.0; }",
    ).build()
    knl = cl.Kernel(prg, "noop_wave11d")
    buf = cla.zeros(queue, (4,), dtype=np.float64)
    # Warm up program compilation/invoker, then verify helper rejects the launch
    knl(queue, (4,), None, buf.data).wait()
    with pytest.raises(AssertionError, match="enqueue_nd_range_kernel"):
        _assert_zero_opencl_launches(
            monkeypatch,
            lambda: knl(queue, (4,), None, buf.data).wait(),
        )


def test_wave11d_backend_config_and_unavailable_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify backend config normalization and clean unavailability errors."""
    assert TaylorM2LConfig().effective_backend == "opencl"
    assert TaylorM2LConfig(backend="loopty-c").effective_backend == "loopty-c"
    assert TaylorM2LConfig(use_native_c=True).effective_backend == "loopty-c"

    assert ExpM2LConfig().effective_backend == "opencl"
    assert ExpM2LConfig(backend="loopty-c").effective_backend == "loopty-c"
    assert ExpM2LConfig(use_native_c=True).effective_backend == "loopty-c"

    monkeypatch.setattr(ncb, "find_c_compiler", lambda _explicit=None: None)
    assert not native_c_available()
    with pytest.raises(NativeCUnavailableError):
        TaylorM2LConfig(backend="loopty-c")
    with pytest.raises(NativeCUnavailableError):
        TaylorM2LConfig(use_native_c=True)
    with pytest.raises(NativeCUnavailableError):
        ExpM2LConfig(backend="loopty-c")
    with pytest.raises(NativeCUnavailableError):
        ExpM2LConfig(use_native_c=True)


# ---------------------------------------------------------------------------
# 2. 1D TaylorM2L Native-C Parity (Uniform & Adaptive 2:1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_wave11d_taylor_1d_parity_uniform_and_adaptive(
    adaptive: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 1D uniform & adaptive 2:1 TaylorM2L Native-C vs OpenCL parity."""
    _, queue = _cl_ctx_queue()
    q_order = 5
    refine_pred = (lambda ctr, _ext, _lv: abs(ctr) < 0.35) if adaptive else None
    plan, pts, w_np = build_1d_dyadic_plan(
        queue,
        quad_order=q_order,
        level=4,
        a=-1.0,
        b=1.0,
        refine_predicate=refine_pred,
        max_refine_steps=2,
    )
    x = np.asarray(pts, dtype=np.float64).reshape(-1)
    f_user = np.ascontiguousarray(
        np.exp(-3.0 * (x - 0.1) ** 2) * (1.0 + 0.4 * np.sin(2.5 * x)),
        dtype=np.float64,
    )
    fw_user = np.ascontiguousarray(f_user * w_np, dtype=np.float64)

    cases = [
        ("yukawa", {"lam": 2.0}, "monomial_exp", "fp64", 1e-9, 1e-13),
        ("yukawa", {"lam": 2.0}, "monomial_exp", "fp32", 1e-5, 1e-5),
        ("laplace", {}, "svd", "fp64", 1e-9, 1e-13),
        ("helmholtz", {"k": 3.5}, "svd", "fp64", 1e-9, 1e-13),
        ("biharmonic", {}, "svd", "fp64", 1e-9, 1e-13),
    ]
    for kt, ekw, mode, prec, tol, parity_tol in cases:
        in_dt = np.float32 if prec == "fp32" else np.float64
        s_cl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=None,
            kernel_type=kt,
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            list4_upsampling=1.0,
            backend="opencl",
        )
        s_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=None,
            kernel_type=kt,
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            list4_upsampling=1.0,
            backend="loopty-c",
        )
        fw_in = fw_user.astype(in_dt)
        f_in = f_user.astype(in_dt)
        pot_cl = _to_numpy(queue, s_cl.solve(fw_in, f_in, exclude_list1=True))
        pot_nc = _to_numpy(queue, s_nc.solve(fw_in, f_in, exclude_list1=True))
        err = _rel_l2(pot_nc, pot_cl)
        assert err < parity_tol, (
            f"1D adapt={adaptive} {kt} {mode}/{prec}: err={err:.3e}"
        )

        if prec == "fp64" and mode == "monomial_exp":
            pot_warm = _assert_zero_opencl_launches(
                monkeypatch,
                lambda _s=s_nc, _fw=fw_in, _f=f_in: _s.solve(
                    _fw, _f, exclude_list1=True
                ),
            )
            assert _rel_l2(pot_warm, pot_nc) < 1e-14


# ---------------------------------------------------------------------------
# 3. 2D TaylorM2L Native-C Parity (Uniform, Adaptive 2:1, & PDE-Conforming)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_wave11d_taylor_2d_parity_uniform_adaptive_and_pde_conforming(
    adaptive: bool,
    monkeypatch: pytest.MonkeyPatch,
    shared_table_cache: Any,
) -> None:
    """Verify 2D uniform & adaptive 2:1 TaylorM2L parity and 0 OpenCL launches."""
    _, queue = _cl_ctx_queue()
    q_order = 4
    plan, fw_user, f_user = _build_volume_problem(
        queue, dim=2, q_order=q_order, level=3, adaptive=adaptive
    )

    # Full-volume pde_conforming=True across precision ladder
    pde_cases = [
        (sk.LaplaceKernel(2), {}, "monomial_exp", "fp64", 1e-9, 1e-13),
        (sk.LaplaceKernel(2), {}, "monomial_exp", "fp32", 1e-5, 1e-5),
        (sk.LaplaceKernel(2), {}, "monomial_exp", "fp16_mixed", 1e-2, 1e-2),
        (sk.YukawaKernel(2), {"lam": 1.8}, "monomial_exp", "fp64", 1e-9, 1e-13),
    ]
    for kern, ekw, mode, prec, tol, parity_tol in pde_cases:
        in_dt = np.float64 if prec == "fp64" else np.float32
        tbl = _get_near_field_table(
            queue,
            plan,
            dim=2,
            q_order=q_order,
            kern=kern,
            ekw=ekw,
            shared_table_cache=shared_table_cache,
        )
        s_cl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="opencl",
        )
        s_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="loopty-c",
        )
        assert s_cl._pde_conforming_active()
        assert s_cl._pde_conforming_engine is not None
        assert s_nc._pde_conforming_active()
        assert s_nc._pde_conforming_engine is not None
        fw_in = fw_user.astype(in_dt)
        f_in = f_user.astype(in_dt)
        pot_cl = _to_numpy(queue, s_cl.solve(fw_in, f_in))
        pot_nc = _to_numpy(queue, s_nc.solve(fw_in, f_in))
        err = _rel_l2(pot_nc, pot_cl)
        assert err < parity_tol, (
            f"2D pde_conforming adapt={adaptive} {kern} {prec}: err={err:.3e}"
        )

        # Verify 0 OpenCL launches on warm solves for both FP64 and FP16-mixed
        if isinstance(kern, sk.LaplaceKernel) and prec in ("fp64", "fp16_mixed"):
            pot_warm = _assert_zero_opencl_launches(
                monkeypatch,
                lambda _s=s_nc, _fw=fw_in, _f=f_in: _s.solve(_fw, _f),
            )
            assert _rel_l2(pot_warm, pot_nc) < 1e-14

    if not adaptive:
        # Regression: streamed non-orbit 2D Laplace (stream threshold 0)
        tbl_2d = _get_near_field_table(
            queue,
            plan,
            dim=2,
            q_order=q_order,
            kern=sk.LaplaceKernel(2),
            ekw={},
            shared_table_cache=shared_table_cache,
        )
        stream_pde_cfg = {
            "orbit_resident_tables": False,
            "list1_svd_tol": None,
            "list1_stream_threshold_bytes": 0,
        }
        s_st_cl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=sk.LaplaceKernel(2),
            near_field_table=tbl_2d,
            tol=1e-9,
            pde_conforming=stream_pde_cfg,
            backend="opencl",
        )
        s_st_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=sk.LaplaceKernel(2),
            near_field_table=tbl_2d,
            tol=1e-9,
            pde_conforming=stream_pde_cfg,
            backend="loopty-c",
        )
        assert s_st_nc._pde_conforming_active()
        pot_st_cl = _to_numpy(queue, s_st_cl.solve(fw_user, f_user))
        pot_st_nc = _to_numpy(queue, s_st_nc.solve(fw_user, f_user))
        assert _rel_l2(pot_st_nc, pot_st_cl) < 1e-13
        pot_st_warm = _assert_zero_opencl_launches(
            monkeypatch, lambda: s_st_nc.solve(fw_user, f_user)
        )
        assert _rel_l2(pot_st_warm, pot_st_nc) < 1e-14

        # Regression: outer backend='opencl' + pde_conforming={'backend': 'loopty-c'}
        s_mix = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=sk.LaplaceKernel(2),
            near_field_table=tbl_2d,
            tol=1e-9,
            pde_conforming={"backend": "loopty-c"},
            backend="opencl",
        )
        pot_mix_l1 = s_mix.solve(fw_user, f_user, list1_only=True)
        assert isinstance(pot_mix_l1, cla.Array)
        pot_mix_full = _to_numpy(queue, s_mix.solve(fw_user, f_user))
        assert _rel_l2(pot_mix_full, pot_st_cl) < 1e-13

        # Regression: table-fallback List 1 records positive host timing
        s_tbl_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=sk.LaplaceKernel(2),
            near_field_table=tbl_2d,
            tol=1e-9,
            pde_conforming=False,
            backend="loopty-c",
        )
        t_data: dict[str, Any] = {}
        _ = s_tbl_nc.solve(fw_user, f_user, timing_data=t_data)
        assert float(t_data["eval_direct"]) > 0.0

    # Far-field SVD (Helmholtz complex + Biharmonic)
    for kern, ekw in (
        (sk.HelmholtzKernel(2), {"k": 3.5}),
        (sk.BiharmonicKernel(2), {}),
    ):
        s_cl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            tol=1e-9,
            m2l_mode="svd",
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            backend="opencl",
        )
        s_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            tol=1e-9,
            m2l_mode="svd",
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            backend="loopty-c",
        )
        pot_cl = _to_numpy(queue, s_cl.solve(fw_user, f_user, exclude_list1=True))
        pot_nc = _to_numpy(queue, s_nc.solve(fw_user, f_user, exclude_list1=True))
        err = _rel_l2(pot_nc, pot_cl)
        assert err < 1e-13, f"2D svd adapt={adaptive} {kern}: err={err:.3e}"


# ---------------------------------------------------------------------------
# 4. 3D TaylorM2L Native-C Parity (Uniform, Adaptive 2:1, & 0 OpenCL Launches)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_wave11d_taylor_3d_parity_uniform_adaptive_and_zero_opencl_launches(
    adaptive: bool,
    monkeypatch: pytest.MonkeyPatch,
    shared_table_cache: Any,
) -> None:
    """Verify 3D uniform & adaptive 2:1 TaylorM2L parity, drive_native_fmm,
    and 0 OpenCL launches on warm solves.
    """
    _, queue = _cl_ctx_queue()
    q_order = 4
    level = 2 if adaptive else 3
    plan, fw_user, f_user = _build_volume_problem(
        queue, dim=3, q_order=q_order, level=level, adaptive=adaptive
    )

    # Full-volume pde_conforming=True across Laplace (mono/svd/prec) & Yukawa
    pde_cases = [
        (sk.LaplaceKernel(3), {}, "monomial_exp", "fp64", 1e-6, 1e-13),
        (sk.LaplaceKernel(3), {}, "monomial_exp", "fp32", 1e-5, 1e-5),
        (sk.LaplaceKernel(3), {}, "monomial_exp", "fp16_mixed", 1e-2, 1e-2),
        (sk.LaplaceKernel(3), {}, "svd", "fp64", 1e-6, 1e-13),
        (sk.YukawaKernel(3), {"lam": 1.5}, "monomial_exp", "fp64", 1e-6, 1e-13),
    ]
    for kern, ekw, mode, prec, tol, parity_tol in pde_cases:
        in_dt = np.float64 if prec == "fp64" else np.float32
        tbl = _get_near_field_table(
            queue,
            plan,
            dim=3,
            q_order=q_order,
            kern=kern,
            ekw=ekw,
            shared_table_cache=shared_table_cache,
        )
        s_cl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="opencl",
        )
        s_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="loopty-c",
        )
        assert s_cl._pde_conforming_active()
        assert s_cl._pde_conforming_engine is not None
        assert s_nc._pde_conforming_active()
        assert s_nc._pde_conforming_engine is not None
        fw_in = fw_user.astype(in_dt)
        f_in = f_user.astype(in_dt)
        pot_cl = _to_numpy(queue, s_cl.solve(fw_in, f_in))
        pot_nc = _to_numpy(queue, s_nc.solve(fw_in, f_in))
        err = _rel_l2(pot_nc, pot_cl)
        assert err < parity_tol, (
            f"3D Taylor adapt={adaptive} {kern} {mode}/{prec}: err={err:.3e}"
        )

        # Warm solve must execute 0 OpenCL launches or markers
        if prec == "fp64" and isinstance(kern, sk.LaplaceKernel):
            pot_warm = _assert_zero_opencl_launches(
                monkeypatch,
                lambda _s=s_nc, _fw=fw_in, _f=f_in: _s.solve(_fw, _f),
            )
            assert _rel_l2(pot_warm, pot_nc) < 1e-14

            # Also verify drive_native_fmm path on monomial_exp
            if mode == "monomial_exp":
                pot_drv = _to_numpy(queue, drive_native_fmm(plan, s_nc, fw_in, f_in))
                assert _rel_l2(pot_drv, pot_nc) < 1e-13

    # Far-field multi-kernel: Helmholtz complex (svd) & Biharmonic (mono + svd)
    for kern, ekw, mode in (
        (sk.HelmholtzKernel(3), {"k": 2.5}, "svd"),
        (sk.BiharmonicKernel(3), {}, "monomial_exp"),
        (sk.BiharmonicKernel(3), {}, "svd"),
    ):
        s_cl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            tol=1e-6,
            precision="fp64",
            m2l_mode=mode,
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            backend="opencl",
        )
        s_nc = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            tol=1e-6,
            precision="fp64",
            m2l_mode=mode,
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            backend="loopty-c",
        )
        pot_cl = _to_numpy(queue, s_cl.solve(fw_user, f_user, exclude_list1=True))
        pot_nc = _to_numpy(queue, s_nc.solve(fw_user, f_user, exclude_list1=True))
        err = _rel_l2(pot_nc, pot_cl)
        assert err < 1e-13, (
            f"3D Taylor {kern} ({mode}) adapt={adaptive}: err={err:.3e}"
        )


# ---------------------------------------------------------------------------
# 5. 3D ExpM2L Native-C Parity (Uniform, Adaptive 2:1, & 0 OpenCL Launches)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_wave11d_exp_m2l_3d_parity_uniform_adaptive_and_zero_opencl_launches(
    adaptive: bool,
    monkeypatch: pytest.MonkeyPatch,
    shared_table_cache: Any,
) -> None:
    """Verify 3D uniform & adaptive 2:1 ExpM2L parity across precision tiers,
    direct vs merge-shift, Yukawa, drive_native_fmm, and 0 OpenCL launches.
    """
    _, queue = _cl_ctx_queue()
    q_order = 4
    level = 2 if adaptive else 3
    plan, fw_user, f_user = _build_volume_problem(
        queue, dim=3, q_order=q_order, level=level, adaptive=adaptive
    )

    cases = [
        (sk.LaplaceKernel(3), {}, "fp64", 1e-6, True, 1e-13),
        (sk.LaplaceKernel(3), {}, "fp64", 1e-6, False, 1e-13),
        (sk.LaplaceKernel(3), {}, "fp32", 1e-5, True, 1e-5),
        (sk.LaplaceKernel(3), {}, "fp16_mixed", 1e-2, True, 1e-2),
        (sk.YukawaKernel(3), {"lam": 1.5}, "fp64", 1e-6, True, 1e-13),
    ]
    for kern, ekw, prec, tol, merge_shift, parity_tol in cases:
        in_dt = np.float64 if prec == "fp64" else np.float32
        tbl = _get_near_field_table(
            queue,
            plan,
            dim=3,
            q_order=q_order,
            kern=kern,
            ekw=ekw,
            shared_table_cache=shared_table_cache,
        )
        s_cl = make_exp_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=tol,
            precision=prec,
            use_merge_shift=merge_shift,
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="opencl",
        )
        s_nc = make_exp_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=tol,
            precision=prec,
            use_merge_shift=merge_shift,
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="loopty-c",
        )
        assert s_cl._pde_conforming_active()
        assert s_cl._pde_conforming_engine is not None
        assert s_nc._pde_conforming_active()
        assert s_nc._pde_conforming_engine is not None
        fw_in = fw_user.astype(in_dt)
        f_in = f_user.astype(in_dt)
        pot_cl = _to_numpy(queue, s_cl.solve(fw_in, f_in))
        pot_nc = _to_numpy(queue, s_nc.solve(fw_in, f_in))
        err = _rel_l2(pot_nc, pot_cl)
        assert err < parity_tol, (
            f"3D ExpM2L adapt={adaptive} {kern} {prec} merge={merge_shift}: "
            f"err={err:.3e}"
        )

        if prec == "fp64" and isinstance(kern, sk.LaplaceKernel) and merge_shift:
            pot_warm = _assert_zero_opencl_launches(
                monkeypatch,
                lambda _s=s_nc, _fw=fw_in, _f=f_in: _s.solve(_fw, _f),
            )
            assert _rel_l2(pot_warm, pot_nc) < 1e-14

            pot_drv = _to_numpy(queue, drive_native_fmm(plan, s_nc, fw_in, f_in))
            assert _rel_l2(pot_drv, pot_nc) < 1e-13

            if not adaptive:
                # Regression: outer OpenCL + PDE-conforming Native-C List 1
                s_mix = make_exp_m2l_solver(
                    queue,
                    plan,
                    quad_order=q_order,
                    kernel=kern,
                    near_field_table=tbl,
                    tol=tol,
                    precision=prec,
                    use_merge_shift=merge_shift,
                    pde_conforming={"backend": "loopty-c"},
                    backend="opencl",
                )
                pot_mix_l1 = s_mix.solve(fw_in, f_in, list1_only=True)
                assert isinstance(pot_mix_l1, cla.Array)
                pot_mix_full = _to_numpy(queue, s_mix.solve(fw_in, f_in))
                assert _rel_l2(pot_mix_full, pot_cl) < 1e-13

                # Regression: table-fallback List 1 records positive host timing
                s_tbl_nc = make_exp_m2l_solver(
                    queue,
                    plan,
                    quad_order=q_order,
                    kernel=kern,
                    near_field_table=tbl,
                    tol=tol,
                    precision=prec,
                    use_merge_shift=merge_shift,
                    pde_conforming=False,
                    backend="loopty-c",
                )
                t_data: dict[str, Any] = {}
                _ = s_tbl_nc.solve(fw_in, f_in, timing_data=t_data)
                assert float(t_data["eval_direct"]) > 0.0
