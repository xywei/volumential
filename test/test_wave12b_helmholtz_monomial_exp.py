# SPDX-License-Identifier: MIT
"""Wave-12b tests: Propagating + Evanescent Weyl ``monomial_exp`` M2L for
2D (4-cone) and 3D (6-cone) low-to-moderate-frequency Helmholtz (:math:`k > 0`).

Covers:
1. Weyl propagating + evanescent quadrature accuracy ``< tol`` across ALL
   canonical List-2 offsets (40 in 2D, 316 in 3D) for
   ``tol in (1e-2, 1e-5, 1e-6, 1e-9)`` and ``kb in [1e-4, 6.0]``, plus clean
   fallback to ``m2l_mode="svd"`` when ``kb > 6.0``.
2. Formal Loopty proofs (``IslOracle()``, ``lanky.check.check_path`` with
   ``0 REFUTED``) and GPU ``assert_perf_budget`` (``0`` strided R/W, ``0``
   warnings, ``0 WARP_TAIL_WASTE``) plus Native-C schedule buildability.
3. End-to-end 2D Helmholtz (``k = 0.5, 2.0, 4.0, 8.0``) and 3D Helmholtz
   (``k = 1.0, 2.0, 4.0``) verification across uniform & adaptive 2:1 trees
   and ``pde_conforming=True`` in both OpenCL and ``backend="loopty-c"``
   (with ``0`` OpenCL launches on warm Native-C solves) against exact direct
   :math:`O(N^2)` / ``svd`` references.
4. Massive M2L table compression vs ``m2l_mode="svd"`` on 3D Helmholtz
   (``>= 10x`` smaller tables at ``k=4``).
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import math
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.check import check_path
from lanky.ledger import Status
from loopty import IslOracle, Schedule, decided_facts
from loopty.perf.tools import assert_perf_budget

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import (
    clear_native_c_cache,
    native_c_available,
)
from volumential.fmm.native_driver import (
    build_native_fmm_plan,
    to_host,
)
from volumential.fmm.taylor_m2l import (
    HELMHOLTZ_MONOMIAL_EXP_MAX_KB,
    _helmholtz_exp as he,
    build_helmholtz_prop_quadrature,
    build_monomial_exp_operators,
    build_taylor_quadrature,
    canonical_list2_cone_tables,
    eval_kernel_direct,
    helmholtz_supports_monomial_exp,
    make_taylor_m2l_solver,
    parse_taylor_kernel,
)
from volumential.fmm.taylor_m2l._native_c import clear_taylor_native_c_cache
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


_HELM_EXP_DIR = Path(he.__file__).resolve().parent


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@pytest.fixture(scope="module", autouse=True)
def _wave12b_module_teardown():
    """Keep pytest-xdist worker RSS bounded after Wave-12b tests finish."""
    yield
    clear_taylor_native_c_cache()
    he.clear_helmholtz_prop_caches()
    clear_native_c_cache(remove_disk=False)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("volumential.fmm.taylor_m2l."):
            continue
        for obj in vars(mod).values():
            if inspect.getattr_static(obj, "cache_clear", None) is not None:
                cc = getattr(obj, "cache_clear", None)
                if callable(cc):
                    with contextlib.suppress(Exception):
                        cc()
    _cl_ctx_queue.cache_clear()
    gc.collect()
    _malloc_trim()


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 error ``||actual - ref||_2 / ||ref||_2``."""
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
    """Run *fn()* and assert zero OpenCL kernel launches or markers occur."""
    launches = 0
    markers = 0
    nd_launches = 0

    orig_launch = Schedule.launch
    orig_marker = cl.enqueue_marker
    orig_nd = cl.enqueue_nd_range_kernel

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

    monkeypatch.setattr(Schedule, "launch", _count_launch)
    monkeypatch.setattr(cl, "enqueue_marker", _count_marker)
    monkeypatch.setattr(cl, "enqueue_nd_range_kernel", _count_nd)
    try:
        out = fn()
    finally:
        monkeypatch.setattr(Schedule, "launch", orig_launch)
        monkeypatch.setattr(cl, "enqueue_marker", orig_marker)
        monkeypatch.setattr(cl, "enqueue_nd_range_kernel", orig_nd)

    assert launches == 0, f"expected 0 Schedule.launch calls, saw {launches}"
    assert markers == 0, f"expected 0 cl.enqueue_marker calls, saw {markers}"
    assert nd_launches == 0, (
        f"expected 0 cl.enqueue_nd_range_kernel calls, saw {nd_launches}"
    )
    return out


def _build_helmholtz_problem(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    level: int,
    adaptive: bool,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D/3D uniform or adaptive 2:1 mesh, native plan, and density."""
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
        r2 = (pts[:, 0] - 0.12) ** 2 + (pts[:, 1] + 0.08) ** 2
        f_user = np.ascontiguousarray(
            np.exp(-4.0 * r2) * (1.0 + 0.25 * pts[:, 0] - 0.15j * pts[:, 1]),
            dtype=np.complex128,
        )
    else:
        r2 = (
            (pts[:, 0] - 0.12) ** 2
            + (pts[:, 1] + 0.08) ** 2
            + (pts[:, 2] - 0.05) ** 2
        )
        f_user = np.ascontiguousarray(
            np.exp(-6.0 * r2)
            * (1.0 + 0.2 * pts[:, 0] - 0.15j * pts[:, 1] + 0.1 * pts[:, 2]),
            dtype=np.complex128,
        )
    fw_user = np.ascontiguousarray(f_user * w_np, dtype=np.complex128)
    return plan, fw_user, f_user, pts


def _direct_far_field_helmholtz(
    queue: cl.CommandQueue,
    plan: Any,
    pts: np.ndarray,
    fw_user: np.ndarray,
    k_val: float,
    dim: int,
    sample_box_limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact :math:`O(N^2)` far-field (List-2 + List-3 + List-4) at leaf
    targets by subtracting List-1 near-field pairs from the full all-pairs sum.
    """
    tree = plan.traversal.tree
    parsed = parse_taylor_kernel(
        sk.HelmholtzKernel(dim), kernel_extra_kwargs={"k": k_val}, dim=dim
    )
    usr_s = np.asarray(to_host(queue, tree.user_source_ids), dtype=np.int64)
    s_starts = np.asarray(to_host(queue, tree.box_source_starts), dtype=np.int64)
    s_counts = np.asarray(
        to_host(queue, tree.box_source_counts_nonchild), dtype=np.int64
    )
    t_starts = np.asarray(to_host(queue, tree.box_target_starts), dtype=np.int64)
    t_counts = np.asarray(
        to_host(queue, tree.box_target_counts_nonchild), dtype=np.int64
    )
    tboxes = np.asarray(to_host(queue, plan.traversal.target_boxes), dtype=np.int64)
    if sample_box_limit is not None and tboxes.size > sample_box_limit:
        stride = max(1, tboxes.size // sample_box_limit)
        tboxes = tboxes[::stride][:sample_box_limit]

    # Build List-1 neighbor exclusion sets per target box
    nb_starts = np.asarray(
        to_host(queue, plan.traversal.neighbor_source_boxes_starts), dtype=np.int64
    )
    nb_lists = np.asarray(
        to_host(queue, plan.traversal.neighbor_source_boxes_lists), dtype=np.int64
    )
    tbox_full = np.asarray(
        to_host(queue, plan.traversal.target_boxes), dtype=np.int64
    )
    tbox_pos = {int(b): idx for idx, b in enumerate(tbox_full)}

    # Note: sources == targets in mesh trees, so target tree ordering matches source
    all_src_idx = np.arange(pts.shape[0], dtype=np.int64)
    eval_tids: list[np.ndarray] = []
    ref_vals: list[np.ndarray] = []
    for tb in tboxes:
        ti = usr_s[t_starts[tb] : t_starts[tb] + t_counts[tb]]
        if ti.size == 0:
            continue
        pos = tbox_pos[int(tb)]
        nbs = nb_lists[nb_starts[pos] : nb_starts[pos + 1]]
        excl = np.zeros(pts.shape[0], dtype=bool)
        for nb in nbs:
            si = usr_s[s_starts[nb] : s_starts[nb] + s_counts[nb]]
            excl[si] = True
        far_s = all_src_idx[~excl]
        diff = pts[ti, None, :] - pts[None, far_s, :]
        vals = eval_kernel_direct(parsed, diff) @ fw_user[far_s]
        eval_tids.append(ti)
        ref_vals.append(vals)

    return np.concatenate(eval_tids), np.concatenate(ref_vals)


# ---------------------------------------------------------------------------
# 1. Weyl Propagating + Evanescent Quadrature Across All Canonical List-2 Offsets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("tol", [1e-2, 1e-5, 1e-6, 1e-9])
def test_weyl_quadrature_all_canonical_list2_offsets(dim: int, tol: float) -> None:
    """Verify Weyl quadrature error ``< tol`` across ALL 40 (2D) / 316 (3D)
    canonical List-2 offsets for ``kb in [1e-4, 6.0]``.
    """
    cone_offs, _, _ = canonical_list2_cone_tables(dim)
    expected_total = 40 if dim == 2 else 316
    assert sum(int(arr.shape[0]) for arr in cone_offs) == expected_total

    # Perturb every canonical List-2 offset by worst-case sub-box corner shift
    # (u, v in [-0.5, 0.5]^d -> v - u in [-1, 1]^d) so ALL offsets and box
    # interiors are simultaneously tested!
    rng = np.random.default_rng(120 + dim)
    g_scale = 1.0 / (2.0 * math.pi) if dim == 2 else 1.0 / (4.0 * math.pi)

    for kb in (1e-4, 0.5, 2.0, 4.0, 6.0):
        assert helmholtz_supports_monomial_exp(dim, kb)
        parsed = parse_taylor_kernel(
            sk.HelmholtzKernel(dim), kernel_extra_kwargs={"k": kb}, dim=dim
        )
        ev_rule = build_taylor_quadrature(tol, kind="helmholtz", kappa_b=kb, dim=dim)
        pr_rule = build_helmholtz_prop_quadrature(tol, kb, dim=dim)

        max_rel = 0.0
        for cone_id in range(2 * dim):
            ax = cone_id // 2
            offs_loc = cone_offs[cone_id]
            # Test exact centers AND random interior perturbations in [-0.95, 0.95]
            pert = rng.uniform(-0.95, 0.95, size=offs_loc.shape)
            pts_loc = np.vstack([offs_loc.astype(np.float64), offs_loc + pert])
            # Distance r is invariant under cone rotation/sign flip
            exact = eval_kernel_direct(parsed, pts_loc)

            # Evanescent contribution (half-circle Re sum)
            s_m = ev_rule.s_mode_by_axis[ax]
            ku_e = ev_rule.k_u_by_axis[ax]
            kv_e = ev_rule.k_v_by_axis[ax]
            w_e = ev_rule.weight_mode_by_axis[ax]
            if dim == 2:
                u_c, d_c = pts_loc[:, 0], pts_loc[:, 1]
                ph_e = ku_e[:, None] * u_c[None, :]
            else:
                u_c, v_c, d_c = pts_loc[:, 0], pts_loc[:, 1], pts_loc[:, 2]
                ph_e = ku_e[:, None] * u_c[None, :] + kv_e[:, None] * v_c[None, :]
            val_ev = g_scale * np.sum(
                w_e[:, None] * np.exp(-s_m[:, None] * d_c[None, :]) * np.cos(ph_e),
                axis=0,
            )

            # Propagating contribution (full-circle complex sum)
            kz_m = pr_rule.kz_mode_by_axis[ax]
            ku_p = pr_rule.k_u_by_axis[ax]
            kv_p = pr_rule.k_v_by_axis[ax]
            rom_p = pr_rule.ring_of_mode_by_axis[ax]
            mc_p = pr_rule.ring_counts_by_axis[ax]
            w_p = pr_rule.rad_weights[rom_p] / mc_p[rom_p].astype(np.float64)
            if dim == 2:
                ph_p = kz_m[:, None] * d_c[None, :] + ku_p[:, None] * u_c[None, :]
            else:
                ph_p = (
                    kz_m[:, None] * d_c[None, :]
                    + ku_p[:, None] * u_c[None, :]
                    + kv_p[:, None] * v_c[None, :]
                )
            val_pr = (1j * g_scale) * np.sum(
                w_p[:, None] * np.exp(1j * ph_p), axis=0
            )

            approx = val_ev + val_pr
            rel = float(
                np.max(np.abs(approx - exact))
                / max(float(np.max(np.abs(exact))), 1e-30)
            )
            max_rel = max(max_rel, rel)

        # Ensure quadrature beats tol cleanly across all cones and offsets
        assert max_rel < tol, (
            f"{dim}D Weyl quad tol={tol:.0e} kb={kb}: max_rel={max_rel:.3e}"
        )


def test_helmholtz_monomial_exp_threshold_and_svd_fallback() -> None:
    """Verify ``kb <= 6.0`` resolves ``monomial_exp`` and ``kb > 6.0`` cleanly
    falls back to ``svd`` in ``m2l_mode='auto'`` (and raises in explicit mode).
    """
    max_kb = HELMHOLTZ_MONOMIAL_EXP_MAX_KB
    assert helmholtz_supports_monomial_exp(2, 1e-4)
    assert helmholtz_supports_monomial_exp(2, max_kb)
    assert helmholtz_supports_monomial_exp(3, max_kb)
    assert not helmholtz_supports_monomial_exp(2, max_kb + 0.5)
    assert not helmholtz_supports_monomial_exp(3, max_kb + 0.5)
    assert not helmholtz_supports_monomial_exp(1, 1.0)

    _, queue = _cl_ctx_queue()
    plan, _, _, _ = _build_helmholtz_problem(
        queue, dim=2, q_order=3, level=3, adaptive=False
    )
    # root_extent = 2.0 -> level 2 extent = 0.5 -> k=4 gives kb=2.0 <= 6.0
    s_auto_lo = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=3,
        kernel=sk.HelmholtzKernel(2),
        kernel_extra_kwargs={"k": 4.0},
        tol=1e-6,
        m2l_mode="auto",
    )
    assert s_auto_lo.m2l_mode == "monomial_exp"

    # k=16.0 gives kb = 16.0 * 0.5 = 8.0 > 6.0 -> auto cleanly falls back to svd!
    s_auto_hi = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=3,
        kernel=sk.HelmholtzKernel(2),
        kernel_extra_kwargs={"k": 16.0},
        tol=1e-6,
        m2l_mode="auto",
    )
    assert s_auto_hi.m2l_mode == "svd"

    with pytest.raises(ValueError, match="kb <="):
        make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=3,
            kernel=sk.HelmholtzKernel(2),
            kernel_extra_kwargs={"k": 16.0},
            tol=1e-6,
            m2l_mode="monomial_exp",
        )


# ---------------------------------------------------------------------------
# 2. Formal Loopty Proofs (IslOracle, lanky check) & GPU assert_perf_budget
# ---------------------------------------------------------------------------


def test_helmholtz_exp_formal_verification_and_perf_budget() -> None:
    """Prove ``0 REFUTED`` under IslOracle/lanky, ``0`` warnings & ``0
    WARP_TAIL_WASTE`` under GPU ``assert_perf_budget``, and Native-C buildability.
    """
    all_kernels = [
        getattr(he, name) for name in he.__all__ if name.endswith("_kernel")
    ]
    assert len(all_kernels) == 8
    oracle = IslOracle()
    for knl in all_kernels:
        term_facts = decided_facts(knl.term)
        assert term_facts, f"expected facts for {knl.term.name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{knl.term.name} undecided: {fact}"

    helm_files = sorted(_HELM_EXP_DIR.glob("*.py"))
    assert helm_files, f"no files found in {_HELM_EXP_DIR}"
    for helm_file in helm_files:
        report = check_path(helm_file)
        refuted = list(report.by_status(Status.REFUTED))
        assert not refuted, f"lanky refuted facts in {helm_file.name}: {refuted[:5]}"

    spec_f64: dict[str, Any] = {
        "T_val": np.float64,
        "T_mat": np.float64,
        "T_out": np.float64,
    }
    gpu_schedules = [
        ("prop_t2e_rad", he.helmholtz_prop_t2e_radial_schedule("gpu", 32, 1)),
        ("prop_t2e_az", he.helmholtz_prop_t2e_azimuthal_rec_schedule("gpu", 64, 1)),
        ("prop_e2e_sep", he.helmholtz_prop_e2e_sep_csr_schedule("gpu", 64, 1)),
        ("prop_e2t_az", he.helmholtz_prop_e2t_azimuthal_rec_schedule("gpu", 32, 1)),
        ("prop_e2t_rad", he.helmholtz_prop_e2t_radial_schedule("gpu", 32, 1)),
    ]
    for name, sched in gpu_schedules:
        rep = assert_perf_budget(
            sched.specialize(**spec_f64),
            device="generic_gpu",
            max_local_bytes=0,
            max_barriers=0,
            max_strided_reads=0,
            max_strided_writes=0,
            allow_warnings=False,
        )
        assert not rep.warnings, f"{name} GPU warnings: {rep.warnings}"

    for dt in (np.float64, np.float32):
        for name, sched in he.all_helmholtz_prop_native_c_schedules(dt):
            ok, reason = sched.buildable
            assert ok, f"{name} ({dt}) not buildable: {reason}"
            ref = [f for f in sched.facts() if f.status is Status.REFUTED]
            assert not ref, f"{name} ({dt}) REFUTED: {ref}"


# ---------------------------------------------------------------------------
# 3. 2D & 3D Uniform, Adaptive 2:1, & pde_conforming=True (OpenCL + Native-C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True])
def test_helmholtz_2d_monomial_exp_uniform_and_adaptive(
    adaptive: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 2D Helmholtz ``monomial_exp`` for ``k in {0.5, 2.0, 4.0, 8.0}``
    (uniform + adaptive 2:1) against exact direct :math:`O(N^2)` in both OpenCL
    and ``backend='loopty-c'`` (with ``0`` OpenCL launches on warm Native-C).
    """
    _, queue = _cl_ctx_queue()
    q_order = 4
    plan, fw_user, f_user, pts = _build_helmholtz_problem(
        queue, dim=2, q_order=q_order, level=3, adaptive=adaptive
    )
    kern = sk.HelmholtzKernel(2)
    has_nc = native_c_available()

    k_list = (0.5, 2.0, 4.0, 8.0) if not adaptive else (0.5, 4.0, 8.0)
    for k_val in k_list:
        tol = 1e-6 if k_val <= 4.0 else 1e-9
        prec = "fp64"
        tids, ref_vals = _direct_far_field_helmholtz(
            queue, plan, pts, fw_user, k_val, dim=2
        )

        s_ocl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            kernel_extra_kwargs={"k": k_val},
            tol=tol,
            precision=prec,
            m2l_mode="monomial_exp",
            list4_upsampling=1.0,
            backend="opencl",
        )
        assert s_ocl.m2l_mode == "monomial_exp"
        pot_ocl = _to_numpy(
            queue, s_ocl.solve(fw_user, f_user, exclude_list1=True)
        )
        err_ocl = _rel_l2(pot_ocl[tids], ref_vals)
        assert err_ocl < tol, (
            f"2D OpenCL adapt={adaptive} k={k_val}: err={err_ocl:.3e} >= {tol}"
        )

        if has_nc:
            s_nc = make_taylor_m2l_solver(
                queue,
                plan,
                quad_order=q_order,
                kernel=kern,
                kernel_extra_kwargs={"k": k_val},
                tol=tol,
                precision=prec,
                m2l_mode="monomial_exp",
                list4_upsampling=1.0,
                backend="loopty-c",
            )
            assert s_nc.m2l_mode == "monomial_exp"
            pot_nc = _to_numpy(
                queue, s_nc.solve(fw_user, f_user, exclude_list1=True)
            )
            err_nc = _rel_l2(pot_nc[tids], ref_vals)
            err_par = _rel_l2(pot_nc, pot_ocl)
            assert err_nc < tol, (
                f"2D Native-C adapt={adaptive} k={k_val}: err={err_nc:.3e}"
            )
            assert err_par < 1e-12, (
                f"2D OCL vs Native-C parity k={k_val}: err={err_par:.3e}"
            )

            if k_val == 4.0:
                pot_warm = _assert_zero_opencl_launches(
                    monkeypatch,
                    lambda _s=s_nc: _s.solve(fw_user, f_user, exclude_list1=True),
                )
                assert _rel_l2(np.asarray(pot_warm), pot_nc) < 1e-14


@pytest.mark.parametrize("adaptive", [False, True])
def test_helmholtz_3d_monomial_exp_uniform_and_adaptive(
    adaptive: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 3D Helmholtz ``monomial_exp`` for ``k in {1.0, 2.0, 4.0}``
    (uniform + adaptive 2:1) against exact direct :math:`O(N^2)` in both OpenCL
    and ``backend='loopty-c'`` (with ``0`` OpenCL launches on warm Native-C).
    """
    _, queue = _cl_ctx_queue()
    q_order = 3
    plan, fw_user, f_user, pts = _build_helmholtz_problem(
        queue, dim=3, q_order=q_order, level=3, adaptive=adaptive
    )
    kern = sk.HelmholtzKernel(3)
    has_nc = native_c_available()

    k_list = (1.0, 2.0, 4.0) if not adaptive else (1.0, 4.0)
    for k_val in k_list:
        tol = 1e-6
        tids, ref_vals = _direct_far_field_helmholtz(
            queue, plan, pts, fw_user, k_val, dim=3, sample_box_limit=16
        )

        s_ocl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            kernel_extra_kwargs={"k": k_val},
            tol=tol,
            precision="fp64",
            m2l_mode="monomial_exp",
            list4_upsampling=1.0,
            backend="opencl",
        )
        assert s_ocl.m2l_mode == "monomial_exp"
        pot_ocl = _to_numpy(
            queue, s_ocl.solve(fw_user, f_user, exclude_list1=True)
        )
        err_ocl = _rel_l2(pot_ocl[tids], ref_vals)
        assert err_ocl < tol, (
            f"3D OpenCL adapt={adaptive} k={k_val}: err={err_ocl:.3e} >= {tol}"
        )

        if has_nc:
            s_nc = make_taylor_m2l_solver(
                queue,
                plan,
                quad_order=q_order,
                kernel=kern,
                kernel_extra_kwargs={"k": k_val},
                tol=tol,
                precision="fp64",
                m2l_mode="monomial_exp",
                list4_upsampling=1.0,
                backend="loopty-c",
            )
            pot_nc = _to_numpy(
                queue, s_nc.solve(fw_user, f_user, exclude_list1=True)
            )
            err_nc = _rel_l2(pot_nc[tids], ref_vals)
            err_par = _rel_l2(pot_nc, pot_ocl)
            assert err_nc < tol, (
                f"3D Native-C adapt={adaptive} k={k_val}: err={err_nc:.3e}"
            )
            assert err_par < 1e-12, (
                f"3D OCL vs Native-C parity k={k_val}: err={err_par:.3e}"
            )

            if k_val == 4.0:
                pot_warm = _assert_zero_opencl_launches(
                    monkeypatch,
                    lambda _s=s_nc: _s.solve(fw_user, f_user, exclude_list1=True),
                )
                assert _rel_l2(np.asarray(pot_warm), pot_nc) < 1e-14


@pytest.mark.parametrize("dim,k_val", [(2, 4.0), (3, 2.0)])
def test_helmholtz_monomial_exp_pde_conforming_fallback_opencl_and_native_c(
    dim: int, k_val: float
) -> None:
    """Verify full-volume ``pde_conforming=True`` fallback with Helmholtz
    ``monomial_exp`` against ``m2l_mode='svd'`` in OpenCL and ``loopty-c``.

    Complex Helmholtz is intentionally declined by
    :meth:`TaylorM2LPDEConformingEngine.check_compatibility` (falling back to
    direct near-field table coupling); this test asserts that fallback
    explicitly while verifying end-to-end ``monomial_exp`` accuracy and
    OpenCL/Native-C parity.
    """
    _, queue = _cl_ctx_queue()
    q_order = 4 if dim == 2 else 3
    plan, fw_user, f_user, _ = _build_helmholtz_problem(
        queue, dim=dim, q_order=q_order, level=3, adaptive=False
    )
    kern = sk.HelmholtzKernel(dim)
    ekw = {"k": k_val}
    tree = plan.traversal.tree
    leaf_lv = int(tree.nlevels) - 1

    with tempfile.TemporaryDirectory(prefix="vol_wave12b_nft_") as tmpd:
        db_path = str(Path(tmpd) / f"helm_{dim}d.sqlite")
        tm = NearFieldInteractionTableManager(
            db_path,
            root_extent=float(tree.root_extent),
            dtype=np.complex128,
            queue=queue,
        )
        cfg = DuffyBuildConfig(
            radial_rule="tanh-sinh-fast",
            regular_quad_order=6,
            radial_quad_order=12,
        )
        tbl, _ = tm.get_table(
            dim,
            "Helmholtz",
            q_order=q_order,
            source_box_level=leaf_lv,
            queue=queue,
            sumpy_knl=kern,
            build_config=cfg,
            k=k_val,
        )

        s_ref = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=1e-6,
            precision="fp64",
            m2l_mode="svd",
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="opencl",
        )
        s_ocl = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=q_order,
            kernel=kern,
            near_field_table=tbl,
            tol=1e-6,
            precision="fp64",
            m2l_mode="monomial_exp",
            kernel_extra_kwargs=ekw,
            pde_conforming=True,
            backend="opencl",
        )
        assert s_ocl.m2l_mode == "monomial_exp"
        assert not s_ocl._pde_conforming_active()
        pot_ref = _to_numpy(queue, s_ref.solve(fw_user, f_user))
        pot_ocl = _to_numpy(queue, s_ocl.solve(fw_user, f_user))
        err_ocl = _rel_l2(pot_ocl, pot_ref)
        assert err_ocl < 1e-6, f"{dim}D pde_conforming OpenCL err={err_ocl:.3e}"

        if native_c_available():
            s_nc = make_taylor_m2l_solver(
                queue,
                plan,
                quad_order=q_order,
                kernel=kern,
                near_field_table=tbl,
                tol=1e-6,
                precision="fp64",
                m2l_mode="monomial_exp",
                kernel_extra_kwargs=ekw,
                pde_conforming=True,
                backend="loopty-c",
            )
            assert s_nc.m2l_mode == "monomial_exp"
            assert not s_nc._pde_conforming_active()
            pot_nc = _to_numpy(queue, s_nc.solve(fw_user, f_user))
            err_nc = _rel_l2(pot_nc, pot_ref)
            err_par = _rel_l2(pot_nc, pot_ocl)
            assert err_nc < 1e-6, f"{dim}D pde_conforming Native-C err={err_nc:.3e}"
            assert err_par < 1e-12, (
                f"{dim}D pde_conforming OCL vs C parity err={err_par:.3e}"
            )


# ---------------------------------------------------------------------------
# 4. Massive M2L Table Compression vs m2l_mode="svd"
# ---------------------------------------------------------------------------


def test_helmholtz_3d_table_compression_vs_svd() -> None:
    """Verify ``>= 10x`` M2L table compression vs ``m2l_mode='svd'`` on 3D
    Helmholtz ``k=4`` across ``tol in (1e-5, 1e-6, 1e-9)``.
    """
    _, queue = _cl_ctx_queue()
    plan, _, _, _ = _build_helmholtz_problem(
        queue, dim=3, q_order=2, level=3, adaptive=False
    )
    kern = sk.HelmholtzKernel(3)
    ekw = {"k": 4.0}

    for tol, prec, min_ratio in [
        (1e-5, "fp32", 10.0),
        (1e-6, "fp64", 10.0),
        (1e-9, "fp64", 10.0),
    ]:
        s_svd = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=2,
            kernel=kern,
            kernel_extra_kwargs=ekw,
            tol=tol,
            precision=prec,
            m2l_mode="svd",
        )
        s_mono = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=2,
            kernel=kern,
            kernel_extra_kwargs=ekw,
            tol=tol,
            precision=prec,
            m2l_mode="monomial_exp",
        )
        m_svd = s_svd.memory_metrics()
        m_mono = s_mono.memory_metrics()
        assert "prop_mode_counts_by_axis" in m_mono
        ratio = float(m_svd["table_bytes_total"]) / max(
            float(m_mono["table_bytes_total"]), 1.0
        )
        assert ratio >= min_ratio, (
            f"3D Helmholtz k=4 tol={tol:.0e} {prec}: expected >= {min_ratio}x "
            f"compression, got {ratio:.2f}x "
            f"(SVD={m_svd['table_bytes_total'] / 1024:.1f} KB, "
            f"MONO={m_mono['table_bytes_total'] / 1024:.1f} KB)"
        )

    # Verify operator caching helper directly as well
    ops = build_monomial_exp_operators(
        14, kind="helmholtz", tol=1e-6, box_extent=0.5, kappa=4.0, dim=3
    )
    assert ops.helmholtz_prop_rule is not None
    assert ops.table_bytes_f64 > 0


def test_wave12b_coderabbit_precision_and_tiny_kb_regressions() -> None:
    """Regression tests for CodeRabbit review findings:

    1. ``HelmholtzPropQuadratureRule.table_bytes_f64`` includes stored FP64
       ``cos_phi_by_axis`` and ``sin_phi_by_axis`` arrays.
    2. High-precision wavenumbers (e.g. ``kb=4.123456789``) are not truncated
       by cache-key rounding at ``tol=1e-9``.
    3. Tiny positive wavenumbers (e.g. ``k=1e-14``, ``kb=5e-15``) remain
       positive through ``build_taylor_quadrature`` and
       ``build_monomial_exp_operators`` without raising ``kb <= 0``.
    """
    # 1. Exact FP64 table_bytes_f64 accounting includes cos_phi and sin_phi
    for dim in (2, 3):
        prule = build_helmholtz_prop_quadrature(1e-6, 2.0, dim=dim)
        expected_bytes = (
            prule.xi.nbytes + prule.kz.nbytes + prule.rad_weights.nbytes
        )
        for ax in range(dim):
            expected_bytes += (
                prule.phi_mode_by_axis[ax].nbytes
                + prule.cos_phi_by_axis[ax].nbytes
                + prule.sin_phi_by_axis[ax].nbytes
                + prule.kz_mode_by_axis[ax].nbytes
                + prule.k_u_by_axis[ax].nbytes
                + prule.k_v_by_axis[ax].nbytes
            )
        assert prule.table_bytes_f64 == expected_bytes

    # 2. Full FP64 wavenumber precision preserved at tol=1e-9
    kb_prec = 4.123456789
    for dim in (2, 3):
        erule = build_taylor_quadrature(
            1e-9, kind="helmholtz", kappa_b=kb_prec, dim=dim
        )
        prule = build_helmholtz_prop_quadrature(1e-9, kb_prec, dim=dim)
        assert prule.kb == kb_prec
        parsed = parse_taylor_kernel(
            sk.HelmholtzKernel(dim),
            kernel_extra_kwargs={"k": kb_prec},
            dim=dim,
        )
        cone_offs, _, _ = canonical_list2_cone_tables(dim)
        pts_loc = cone_offs[0].astype(np.float64)
        exact = eval_kernel_direct(parsed, pts_loc)
        g_scale = 1.0 / (2.0 * math.pi) if dim == 2 else 1.0 / (4.0 * math.pi)
        s_m = erule.s_mode_by_axis[0]
        ku_e = erule.k_u_by_axis[0]
        kv_e = erule.k_v_by_axis[0]
        w_e = erule.weight_mode_by_axis[0]
        kz_m = prule.kz_mode_by_axis[0]
        ku_p = prule.k_u_by_axis[0]
        kv_p = prule.k_v_by_axis[0]
        rom_p = prule.ring_of_mode_by_axis[0]
        mc_p = prule.ring_counts_by_axis[0]
        w_p = prule.rad_weights[rom_p] / mc_p[rom_p].astype(np.float64)
        if dim == 2:
            u_c, d_c = pts_loc[:, 0], pts_loc[:, 1]
            ph_e = ku_e[:, None] * u_c[None, :]
            ph_p = kz_m[:, None] * d_c[None, :] + ku_p[:, None] * u_c[None, :]
        else:
            u_c, v_c, d_c = pts_loc[:, 0], pts_loc[:, 1], pts_loc[:, 2]
            ph_e = ku_e[:, None] * u_c[None, :] + kv_e[:, None] * v_c[None, :]
            ph_p = (
                kz_m[:, None] * d_c[None, :]
                + ku_p[:, None] * u_c[None, :]
                + kv_p[:, None] * v_c[None, :]
            )
        val_ev = g_scale * np.sum(
            w_e[:, None] * np.exp(-s_m[:, None] * d_c[None, :]) * np.cos(ph_e),
            axis=0,
        )
        val_pr = (1j * g_scale) * np.sum(w_p[:, None] * np.exp(1j * ph_p), axis=0)
        err = float(
            np.max(np.abs((val_ev + val_pr) - exact))
            / max(float(np.max(np.abs(exact))), 1e-30)
        )
        assert err < 1e-9, (
            f"{dim}D high-precision kb={kb_prec} tol=1e-9 err={err:.3e}"
        )

    # 3. Tiny positive wavenumber k=1e-14 (kb=5e-15) stays valid in auto mode
    _, queue = _cl_ctx_queue()
    for dim in (2, 3):
        plan, fw_user, f_user, _ = _build_helmholtz_problem(
            queue, dim=dim, q_order=2, level=2, adaptive=False
        )
        solver = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=2,
            kernel=sk.HelmholtzKernel(dim),
            kernel_extra_kwargs={"k": 1e-14},
            tol=1e-5,
            precision="fp64",
            m2l_mode="auto",
            backend="opencl",
        )
        assert solver.m2l_mode == "monomial_exp"
        pot = _to_numpy(queue, solver.solve(fw_user, f_user, exclude_list1=True))
        assert np.all(np.isfinite(pot))
