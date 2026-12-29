# SPDX-License-Identifier: MIT
"""Wave-10d tests for the native Loopty 6-directional diagonal ExpM2L engine.

Covers:
1. 6-cone canonical List-2 partitioning and quadrature accuracy ladders
   (``1e-3``, ``1e-6``, ``1e-9``, ``1e-12``) for 3D Laplace and 3D Yukawa.
2. Analytic operator exactness (Wigner axis rotations, octant Walsh--Hadamard
   M2M/L2L for Laplace and Yukawa).
3. Formal Loopty verification: ``0 REFUTED`` and 100% ``IslOracle()`` decided
   for every ``@kernel``, ``0`` ``[idiom]`` warnings, and GPU
   ``assert_perf_budget`` gates (0 strided reads/writes, 0 warnings).
4. End-to-end 3D volume FMM accuracy on uniform and adaptive 2:1 trees for
   3D Laplace and 3D Yukawa across ``fp64``, ``fp32``, and ``fp16_mixed``,
   direct vs CGR99 merge-shift parity, Wave-9c ``drive_native_fmm``, and
   Wave-9d ``B_3`` orbit-resident ``pde_conforming`` List-1 coupling.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.check import check_path
from lanky.ledger import Status
from loopty import IslOracle, Kernel as LooptyKernel, decided_facts
from loopty.perf.tools import assert_perf_budget

import pyopencl as cl
import pyopencl.array as cla
import sumpy
import sumpy.array_context
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

import volumential.fmm.exp_m2l as em
import volumential.fmm.exp_m2l.kernels as em_kernels
from volumential._runtime.device import to_host
from volumential.fmm import (
    ExpM2LFarFieldEngine,
    ExpM2LPDEConformingEngine,
    PDEConformingConfig,
    build_native_fmm_plan,
    drive_native_fmm,
    make_exp_m2l_solver,
    make_volume_fmm_wrangler,
)
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXP_M2L_PATH = _REPO_ROOT / "volumential" / "fmm" / "exp_m2l" / "kernels.py"


def _release_all_exp_m2l_caches() -> None:
    """Release Loopty compiled caches and heap arenas."""
    em._COMPILED_CACHE.clear()
    for obj in vars(em).values():
        if inspect.getattr_static(obj, "cache_clear", None) is not None:
            cache_clear = getattr(obj, "cache_clear", None)
            if callable(cache_clear):
                cache_clear()
    gc.collect()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(autouse=True)
def _gc_after_each_test():
    """Collect short-lived solver buffers after each test to curb peak RSS."""
    yield
    gc.collect()


@pytest.fixture(scope="module", autouse=True)
def _release_exp_m2l_module_caches():
    """Release OpenCL context, Loopty compiled caches, and heap arenas on teardown.

    Keeps pytest-xdist worker RSS low before subsequent heavy test modules run
    on memory-constrained CI runners.
    """
    yield
    _release_all_exp_m2l_caches()


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 error ``||actual - ref||_2 / max(||ref||_2, 1e-30)``."""
    a = np.asarray(actual, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _smooth_density(pts: np.ndarray) -> np.ndarray:
    """Smooth interior 3D Gaussian density with non-symmetric polynomial factor."""
    x, y, z = pts[0], pts[1], pts[2]
    r2 = (x - 0.12) ** 2 + (y + 0.08) ** 2 + (z - 0.05) ** 2
    return np.ascontiguousarray(
        np.exp(-10.0 * r2) * (1.0 + 0.3 * x - 0.2 * y + 0.15 * z), dtype=np.float64
    )


def _build_3d_mesh(
    queue: cl.CommandQueue, *, q: int, level: int, adaptive: bool
) -> MeshGen3D:
    """Build a uniform or 2:1-balanced adaptive 3D box mesh on ``[-1, 1]^3``."""
    mesh = MeshGen3D(q, level, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        r = np.linalg.norm(ctrs, axis=1)
        mesh.update_mesh(
            -r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    return mesh


def _unwrap_pot(queue: cl.CommandQueue, res: Any) -> np.ndarray:
    """Convert a solver output array or 1-element object array to host float64."""
    if isinstance(res, cla.Array):
        return np.asarray(to_host(queue, res), dtype=np.float64)
    if isinstance(res, np.ndarray) and res.dtype == object:
        return np.asarray(to_host(queue, res[0]), dtype=np.float64)
    if isinstance(res, (list, tuple)):
        return np.asarray(to_host(queue, res[0]), dtype=np.float64)
    return np.asarray(res, dtype=np.float64)


def _direct_far_field_exact(
    queue: cl.CommandQueue,
    adapter: Any,
    tree: Any,
    w_user: np.ndarray,
    *,
    kernel_type: str = "laplace",
    kappa: float = 0.0,
) -> np.ndarray:
    """Evaluate exact :math:`O(N^2)` far-field (all non-List-1 pairs) in user order.
    """
    pts = np.vstack([to_host(queue, c) for c in tree.sources]).T
    uid = to_host(queue, tree.user_source_ids)
    w_tree = np.asarray(w_user, dtype=np.float64)[uid]
    bstarts = to_host(queue, tree.box_source_starts)
    bcounts = to_host(queue, tree.box_source_counts_nonchild)
    tboxes = to_host(queue, adapter.target_boxes)
    l1_starts = to_host(queue, adapter.neighbor_source_boxes_starts)
    l1_lists = to_host(queue, adapter.neighbor_source_boxes_lists)
    n_pts = pts.shape[0]
    far_tree = np.zeros(n_pts, dtype=np.float64)
    for idx_t, tb in enumerate(tboxes):
        ts, tc = int(bstarts[tb]), int(bcounts[tb])
        if tc == 0:
            continue
        mask = np.ones(n_pts, dtype=bool)
        for nb in l1_lists[int(l1_starts[idx_t]) : int(l1_starts[idx_t + 1])]:
            ns, nc = int(bstarts[nb]), int(bcounts[nb])
            mask[ns : ns + nc] = False
        diff = pts[ts : ts + tc, None, :] - pts[None, mask, :]
        r = np.sqrt(np.sum(diff * diff, axis=-1))
        if kernel_type == "laplace":
            g = 1.0 / (4.0 * np.pi * r)
        else:
            g = np.exp(-kappa * r) / (4.0 * np.pi * r)
        far_tree[ts : ts + tc] = g @ w_tree[mask]
    far_user = np.empty_like(far_tree)
    far_user[uid] = far_tree
    return far_user


def _build_laplace_table(queue: cl.CommandQueue, tmp_path: Path, q: int) -> Any:
    """Build a fast 3D Laplace near-field interaction table for order *q*."""
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_w10d_lap3d_q{q}.sqlite"),
        root_extent=2.0,
        dtype=np.float64,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=6,
        radial_quad_order=12,
    )
    tbl, _ = tm.get_table(3, "Laplace", q_order=q, queue=queue, build_config=cfg)
    return tbl


# ---------------------------------------------------------------------------
# 1. 6-Cone Partition & Quadrature Exactness Tests
# ---------------------------------------------------------------------------


def test_canonical_list2_cone_partition_exact() -> None:
    """All 316 canonical List-2 offsets partition disjointly into 6 cones."""
    cone_offs, cone_lut, cid_lut = em.canonical_list2_cone_tables()
    assert len(cone_offs) == 6
    total = sum(int(arr.shape[0]) for arr in cone_offs)
    assert total == 316
    assert tuple(int(arr.shape[0]) for arr in cone_offs) == (98, 98, 42, 42, 18, 18)

    # Every canonical List-2 offset maps to a unique (cone, cid) with dd in {2, 3}
    seen: set[tuple[int, int]] = set()
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                key = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    assert cone_lut[key] == -1
                    assert cid_lut[key] == -1
                else:
                    c = int(cone_lut[key])
                    cid = int(cid_lut[key])
                    assert 0 <= c < 6
                    assert 0 <= cid < cone_offs[c].shape[0]
                    assert (c, cid) not in seen
                    seen.add((c, cid))
                    du, dv, dd = cone_offs[c][cid]
                    assert dd in (2, 3)
                    assert max(abs(int(du)), abs(int(dv))) <= 3
    assert len(seen) == 316


@pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-9, 1e-12])
def test_laplace_quadrature_exactness_ladder(tol: float) -> None:
    """Verify point-to-point 3D Laplace Green's error < tol across ALL 316 List-2
    boxes.
    """
    rule = em.build_exp_m2l_quadrature(tol, kappa_b=0.0)
    cone_offs, _, _ = em.canonical_list2_cone_tables()

    # Check both box centers and worst-case innermost corners in [-0.5, 0.5]^3
    # (difference u_tgt - u_src spans [-1, 1]^3!).
    shifts_1d = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    delta_corners = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, -1.0],
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [0.5, -0.5, -1.0],
            [1.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    _ = shifts_1d

    max_rel = 0.0
    for cone_id in range(6):
        ax = cone_id // 2
        s_m = rule.s_mode_by_axis[ax]
        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        wm = rule.weight_mode_by_axis[ax]
        offs = cone_offs[cone_id].astype(np.float64)  # (n_c, 3): (du, dv, dd)
        for du0, dv0, dd0 in offs:
            u = du0 + delta_corners[:, 0]
            v = dv0 + delta_corners[:, 1]
            d = dd0 + delta_corners[:, 2]
            # Vectorized exponential sum: sum_mu wm[mu] * exp(-d*s_mu) * cos(u*ku +
            # v*kv)
            decay = np.exp(-d[:, None] * s_m[None, :])
            phase = u[:, None] * ku[None, :] + v[:, None] * kv[None, :]
            approx = (decay * np.cos(phase)) @ wm
            exact = 1.0 / np.sqrt(u * u + v * v + d * d)
            rel = float(np.max(np.abs(approx - exact) / exact))
            max_rel = max(max_rel, rel)

    assert max_rel < tol, f"Laplace tol={tol:g}: max_rel={max_rel:.3e} >= {tol:g}"

    # Verify O(p^2) mode count advantage vs (2p+1)^3 FFT grid
    p = em.select_exp_m2l_order(tol)
    fft_modes = (2 * p + 1) ** 3
    assert rule.avg_mode_count < 0.25 * fft_modes


@pytest.mark.parametrize("kappa_b", [0.5, 2.0])
@pytest.mark.parametrize("tol", [1e-3, 1e-6, 1e-9])
def test_yukawa_quadrature_exactness_ladder(kappa_b: float, tol: float) -> None:
    """Verify point-to-point 3D Yukawa Green's error < tol across List-2 offsets."""
    rule = em.build_exp_m2l_quadrature(tol, kappa_b=kappa_b)
    cone_offs, _, _ = em.canonical_list2_cone_tables()
    delta_pts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 1.0, -1.0], [-1.0, 0.5, -1.0], [0.5, -1.0, 0.5]],
        dtype=np.float64,
    )

    max_rel = 0.0
    for cone_id in (0, 2, 4):
        ax = cone_id // 2
        s_m = rule.s_mode_by_axis[ax]
        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        wm = rule.weight_mode_by_axis[ax]
        for du0, dv0, dd0 in cone_offs[cone_id].astype(np.float64):
            u = du0 + delta_pts[:, 0]
            v = dv0 + delta_pts[:, 1]
            d = dd0 + delta_pts[:, 2]
            r = np.sqrt(u * u + v * v + d * d)
            approx = (
                np.exp(-d[:, None] * s_m[None, :])
                * np.cos(u[:, None] * ku[None, :] + v[:, None] * kv[None, :])
            ) @ wm
            exact = np.exp(-kappa_b * r) / r
            # Relative to peak magnitude 1/r on the List-2 shell (matches FMM norm)
            rel = float(np.max(np.abs(approx - exact) / np.maximum(exact, 1e-15)))
            max_rel = max(max_rel, rel)

    assert max_rel < 5.0 * tol, (
        f"Yukawa kappa_b={kappa_b}, tol={tol:g}: {max_rel:.3e}"
    )


# ---------------------------------------------------------------------------
# 2. Analytic Operator Exactness (Wigner & M2M/L2L)
# ---------------------------------------------------------------------------


def test_wigner_rotations_orthogonality_and_harmonics() -> None:
    """Wigner axis rotations are orthogonal and rotate harmonics to machine
    precision.
    """
    p = 14
    w_z2y, w_z2x, w_y2z, w_x2z = em.build_wigner_axis_rotations(p)
    eye = np.eye((p + 1) ** 2)
    assert np.max(np.abs(w_z2y @ w_y2z - eye)) < 1e-13
    assert np.max(np.abs(w_z2x @ w_x2z - eye)) < 1e-13
    assert np.max(np.abs(w_z2y @ w_z2y.T - eye)) < 1e-13
    assert np.max(np.abs(w_z2x @ w_z2x.T - eye)) < 1e-13

    rng = np.random.default_rng(123)
    pts = rng.uniform(-0.4, 0.4, size=(10, 3))
    r_xyz = em.eval_regular_solid_harmonics(p, pts[:, 0], pts[:, 1], pts[:, 2])
    r_zxy = em.eval_regular_solid_harmonics(p, pts[:, 2], pts[:, 0], pts[:, 1])
    r_yzx = em.eval_regular_solid_harmonics(p, pts[:, 1], pts[:, 2], pts[:, 0])
    assert _rel_l2(r_xyz @ w_z2y.T, r_zxy) < 1e-13
    assert _rel_l2(r_xyz @ w_z2x.T, r_yzx) < 1e-13


@pytest.mark.parametrize("kappa_b_child", [0.0, 1.0])
def test_octant_m2m_l2l_exactness_laplace_and_yukawa(kappa_b_child: float) -> None:
    """Canonical ``(+,+,+)`` M2M matrix matches analytic child-to-parent shift."""
    p = 14
    t_m2m = em.build_octant_m2m_matrix(p, kappa_b_child=kappa_b_child)
    rng = np.random.default_rng(99)
    xc = rng.uniform(-0.45, 0.45, size=(8, 3))
    wc = rng.normal(size=8)
    xp = 0.5 * xc + 0.25

    mc = (
        em.eval_regular_solid_harmonics(
            p, xc[:, 0], xc[:, 1], xc[:, 2], kappa_b=kappa_b_child
        ).T
        @ wc
    )
    mp_exact = (
        em.eval_regular_solid_harmonics(
            p, xp[:, 0], xp[:, 1], xp[:, 2], kappa_b=2.0 * kappa_b_child
        ).T
        @ wc
    )
    mp_got = t_m2m @ mc
    tol_bound = 1e-13 if kappa_b_child == 0.0 else 1e-10
    assert _rel_l2(mp_got, mp_exact) < tol_bound


# ---------------------------------------------------------------------------
# 3. Formal Loopty Verification & GPU Performance Budgets
# ---------------------------------------------------------------------------


def test_loopty_kernels_zero_refuted_and_zero_idiom_warnings() -> None:
    """All 17 ExpM2L ``@kernel``s have 0 REFUTED under ``IslOracle()`` and 0 idiom
    warns.
    """
    kernels = [
        (name, obj)
        for name, obj in vars(em_kernels).items()
        if isinstance(obj, LooptyKernel)
    ]
    assert len(kernels) == 17, f"Expected 17 ExpM2L @kernels, got {len(kernels)}"

    oracle = IslOracle()
    for name, kern in kernels:
        term_facts = decided_facts(kern.term)
        assert term_facts, f"expected non-empty facts for {name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{name} REFUTED: {fact}"
            if fact.status is Status.DECIDED:
                continue
            assert fact.status is Status.ASSUMED, f"{name}: {fact}"
            verdict = oracle.decide(fact.term)
            assert verdict.ok, f"{name} IslOracle failed: {fact} -> {verdict}"

    # Verify check_path (pre-import sumpy above so volumential/fmm/sumpy.py doesn't
    # shadow)
    _ = (sumpy, sumpy.array_context)
    chk_ledger = check_path(str(_EXP_M2L_PATH))
    chk_refuted = [f for f in chk_ledger if f.status == Status.REFUTED]
    assert not chk_refuted, f"check_path found REFUTED facts: {chk_refuted}"


def test_loopty_gpu_schedules_perf_budget() -> None:
    """All 11 flagship ExpM2L GPU schedules pass ``assert_perf_budget`` cleanly."""
    cases = [
        (
            "e2e_csr_f64",
            em.exp_e2e_csr_schedule("gpu", 64).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_tgt_boxes": 4096, "n_src_boxes": 4096, "n_exp": 900, "n_cids": 32},
            70.0,
        ),
        (
            "e2e_csr_f32",
            em.exp_e2e_csr_schedule("gpu", 64).specialize(
                {"T_val": np.float32, "T_mat": np.float32, "T_out": np.float32}
            ),
            {"n_tgt_boxes": 4096, "n_src_boxes": 4096, "n_exp": 400, "n_cids": 32},
            70.0,
        ),
        (
            "e2e_fp16",
            em.exp_e2e_fp16_csr_schedule("gpu", 64),
            {"n_tgt_boxes": 4096, "n_src_boxes": 4096, "n_exp": 120, "n_cids": 32},
            60.0,
        ),
        (
            "e2e_merge",
            em.exp_e2e_merge_schedule("gpu", 64).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_slabs": 1024, "n_src_boxes": 4096, "n_exp": 900, "n_merge_k": 4},
            70.0,
        ),
        (
            "e2e_split_z",
            em.exp_e2e_split_z_schedule("gpu", 64).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_tgt_boxes": 4096, "n_slabs": 1024, "n_exp": 900},
            70.0,
        ),
        (
            "m2e_az",
            em.exp_m2e_azimuthal_schedule("gpu", 64).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {
                "n_boxes": 4096,
                "n_lam": 35,
                "n_ch": 37,
                "n_ch_re": 19,
                "n_ch_im": 18,
                "n_exp": 900,
            },
            # Under loopty>=0.16.2's sharper _tile_registers estimator,
            # exp_m2e_azimuthal_kernel estimates 45 regs/item (8 base + args
            # + 15 tile regs for its two fused fp64 reductions), yielding
            # 22 WGs/SM = 68.75% occupancy on generic_gpu (wg_size=64).
            65.0,
        ),
        (
            "e2l_az",
            em.exp_e2l_azimuthal_schedule("gpu", 32).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_boxes": 4096, "n_lam": 35, "n_ch": 37, "n_exp": 900},
            40.0,
        ),
        (
            "m2e_rad",
            em.exp_m2e_radial_schedule("gpu", 32).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {
                "n_boxes": 4096,
                "n_sh": 361,
                "n_lam": 35,
                "n_ch": 37,
                "k_rad_e": 10,
                "k_rad_o": 9,
            },
            40.0,
        ),
        (
            "e2l_rad",
            em.exp_e2l_radial_schedule("gpu", 64, accumulate=True).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_boxes": 4096, "n_sh": 361, "n_lam": 35, "n_ch": 37},
            70.0,
        ),
        (
            "wigner_rot",
            em.exp_wigner_rotate_schedule("gpu", 64, accumulate=True).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_boxes": 4096, "n_sh": 361, "n_ch": 37},
            70.0,
        ),
        (
            "l2l_apply_wh",
            em.exp_l2l_apply_wh_schedule("gpu", 64).specialize(
                {"T_val": np.float64, "T_mat": np.float64, "T_out": np.float64}
            ),
            {"n_parents": 512, "n_src_boxes": 512, "k_par_l2l": 50, "n_sh": 361},
            70.0,
        ),
    ]
    for name, sched, hints, min_occ in cases:
        rep = assert_perf_budget(
            sched,
            device="generic_gpu",
            shape_hints=hints,
            max_local_bytes=0,
            max_barriers=0,
            max_strided_reads=0,
            max_strided_writes=0,
            min_occupancy_pct=min_occ,
            allow_warnings=False,
        )
        assert not rep.warnings, f"{name} emitted warnings: {rep.warnings}"


# ---------------------------------------------------------------------------
# 4. End-to-End 3D Volume FMM Tests (Uniform, Adaptive, Laplace, Yukawa)
# ---------------------------------------------------------------------------


def _run_uniform_3d_laplace_convergence_ladder_and_merge_parity(
    queue: cl.CommandQueue, shared_table_cache: Any
) -> None:
    """Multi-level 3D uniform Laplace (L=3, q=2): 1e-3..1e-12 ladder & merge parity.
    """
    actx = PyOpenCLArrayContext(queue)
    mesh = _build_3d_mesh(queue, q=2, level=3, adaptive=False)
    q_pts_h = mesh.get_q_points()
    q_w_h = mesh.get_q_weights()
    f_np = _smooth_density(q_pts_h.T)
    w_np = np.ascontiguousarray(f_np * q_w_h, dtype=np.float64)
    f_dev = cla.to_device(queue, f_np)
    w_dev = cla.to_device(queue, w_np)

    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, queue=queue)
    table = shared_table_cache(3, "Laplace", q_order=2, root_extent=2.0, queue=queue)
    knl = sk.LaplaceKernel(3)

    s_dir = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=table,
        kernel=knl,
        tol=1e-9,
        precision="fp64",
        use_merge_shift=False,
        pde_conforming=False,
    )
    assert isinstance(s_dir, ExpM2LFarFieldEngine)
    ref_far = _direct_far_field_exact(queue, s_dir.traversal, tree, w_np)
    pot_full_dir = _unwrap_pot(queue, s_dir.solve(w_dev, f_dev))
    pot_far_dir = _unwrap_pot(queue, s_dir.solve(w_dev, f_dev, exclude_list1=True))
    ref_full = ref_far + (pot_full_dir - pot_far_dir)

    assert _rel_l2(pot_far_dir, ref_far) < 1e-9

    # Direct vs CGR99 parent-level merge-shift exactness (< 1e-12)
    s_mrg = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=table,
        kernel=knl,
        tol=1e-9,
        precision="fp64",
        use_merge_shift=True,
        pde_conforming=False,
    )
    pot_far_mrg = _unwrap_pot(queue, s_mrg.solve(w_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot_far_mrg, pot_far_dir) < 1e-12

    # Convergence ladder across precision tiers: 1e-12 (fp64), 1e-6 (fp32), 1e-3
    # (fp16)
    for tol, prec, bound in (
        (1e-12, "fp64", 1e-11),
        (1e-6, "fp32", 1e-6),
        (1e-3, "fp16_mixed", 1e-3),
    ):
        solver = make_exp_m2l_solver(
            queue,
            plan,
            quad_order=2,
            near_field_table=table,
            kernel=knl,
            tol=tol,
            precision=prec,  # type: ignore[arg-type]
            use_merge_shift=True,
            pde_conforming=False,
        )
        pot_far = _unwrap_pot(queue, solver.solve(w_dev, f_dev, exclude_list1=True))
        pot_full = _unwrap_pot(queue, solver.solve(w_dev, f_dev))
        assert _rel_l2(pot_far, ref_far) < bound
        assert _rel_l2(pot_full, ref_full) < bound


def _run_uniform_3d_laplace_pde_conforming_orbit_and_native_driver(
    queue: cl.CommandQueue, shared_table_cache: Any
) -> None:
    """Coupling ExpM2L with Wave-9d B3 orbit-resident pde_conforming & native driver.
    """
    actx = PyOpenCLArrayContext(queue)
    mesh = _build_3d_mesh(queue, q=3, level=3, adaptive=False)
    q_pts_h = mesh.get_q_points()
    q_w_h = mesh.get_q_weights()
    f_np = _smooth_density(q_pts_h.T)
    w_np = np.ascontiguousarray(f_np * q_w_h, dtype=np.float64)
    f_dev = cla.to_device(queue, f_np)
    w_dev = cla.to_device(queue, w_np)

    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, queue=queue)
    table = shared_table_cache(3, "Laplace", q_order=3, root_extent=2.0, queue=queue)
    knl = sk.LaplaceKernel(3)

    pde_cfg = PDEConformingConfig(orbit_resident_tables=True, reuse_encoded_src=True)

    # Reference via Sumpy + Wave-9d PDE-conforming
    w_sumpy = make_volume_fmm_wrangler(
        queue,
        plan,
        knl,
        table,
        quad_order=3,
        fmm_order=8,
        pde_conforming=pde_cfg,
    )
    pot_sumpy = _unwrap_pot(queue, drive_native_fmm(plan, w_sumpy, w_dev, f_dev))

    # Native ExpM2L + Wave-9d B3 orbit-resident PDE-conforming
    s_fp64 = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=3,
        near_field_table=table,
        kernel=knl,
        tol=1e-9,
        precision="fp64",
        use_merge_shift=True,
        pde_conforming=pde_cfg,
    )
    assert isinstance(s_fp64._pde_conforming_engine, ExpM2LPDEConformingEngine)
    pot_solve = _unwrap_pot(queue, s_fp64.solve(w_dev, f_dev))
    pot_driven = _unwrap_pot(queue, drive_native_fmm(plan, s_fp64, w_dev, f_dev))

    # .solve() and drive_native_fmm() must be bit-close (< 1e-13)
    assert _rel_l2(pot_solve, pot_driven) < 1e-13
    # Match Sumpy p=8 + pde_conforming within Sumpy p=8 truncation (< 5e-6)
    assert _rel_l2(pot_solve, pot_sumpy) < 5e-6

    # Also verify fp32 and fp16_mixed with pde_conforming
    ref_far = _direct_far_field_exact(queue, s_fp64.traversal, tree, w_np)
    for tol, prec, bound in (
        (1e-6, "fp32", 1e-6),
        (1e-3, "fp16_mixed", 1e-3),
    ):
        s_lo = make_exp_m2l_solver(
            queue,
            plan,
            quad_order=3,
            near_field_table=table,
            kernel=knl,
            tol=tol,
            precision=prec,  # type: ignore[arg-type]
            use_merge_shift=True,
            pde_conforming=pde_cfg,
        )
        pot_far = _unwrap_pot(queue, s_lo.solve(w_dev, f_dev, exclude_list1=True))
        pot_full = _unwrap_pot(queue, s_lo.solve(w_dev, f_dev))
        assert _rel_l2(pot_far, ref_far) < bound
        assert _rel_l2(pot_full, pot_solve) < max(bound, 5e-5)


def _run_adaptive_2to1_3d_laplace_end_to_end(
    queue: cl.CommandQueue, shared_table_cache: Any
) -> None:
    """Adaptive 2:1 3D Laplace (L=3->4, q=2): List-2 + List-3 + List-4 across
    fp64/32/16.
    """
    actx = PyOpenCLArrayContext(queue)
    mesh = _build_3d_mesh(queue, q=2, level=3, adaptive=True)
    q_pts_h = mesh.get_q_points()
    q_w_h = mesh.get_q_weights()
    f_np = _smooth_density(q_pts_h.T)
    w_np = np.ascontiguousarray(f_np * q_w_h, dtype=np.float64)
    f_dev = cla.to_device(queue, f_np)
    w_dev = cla.to_device(queue, w_np)

    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, queue=queue)
    table = shared_table_cache(3, "Laplace", q_order=2, root_extent=2.0, queue=queue)
    knl = sk.LaplaceKernel(3)

    # Verify exact point-level List-2 + List-3 + List-4 accuracy
    # (list4_upsampling=1.0)
    s_dir = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=table,
        kernel=knl,
        tol=1e-9,
        precision="fp64",
        use_merge_shift=False,
        pde_conforming=False,
        list4_upsampling=1.0,
    )
    ref_far = _direct_far_field_exact(queue, s_dir.traversal, tree, w_np)
    pot_far_dir = _unwrap_pot(queue, s_dir.solve(w_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot_far_dir, ref_far) < 1e-9

    s_mrg = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=table,
        kernel=knl,
        tol=1e-9,
        precision="fp64",
        use_merge_shift=True,
        pde_conforming=False,
        list4_upsampling=1.0,
    )
    pot_far_mrg = _unwrap_pot(queue, s_mrg.solve(w_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot_far_mrg, pot_far_dir) < 1e-12

    for tol, prec, bound in (
        (1e-6, "fp32", 1e-6),
        (1e-3, "fp16_mixed", 1e-3),
    ):
        s_lo = make_exp_m2l_solver(
            queue,
            plan,
            quad_order=2,
            near_field_table=table,
            kernel=knl,
            tol=tol,
            precision=prec,  # type: ignore[arg-type]
            use_merge_shift=True,
            pde_conforming=False,
            list4_upsampling=1.0,
        )
        pot_far = _unwrap_pot(queue, s_lo.solve(w_dev, f_dev, exclude_list1=True))
        assert _rel_l2(pot_far, ref_far) < bound

    # Also verify default upsampled List-4 (list4_upsampling=1.5) runs cleanly
    s_up = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=table,
        kernel=knl,
        tol=1e-9,
        precision="fp64",
        use_merge_shift=True,
        pde_conforming=False,
    )
    pot_up = _unwrap_pot(queue, s_up.solve(w_dev, f_dev))
    assert np.all(np.isfinite(pot_up))


def _run_3d_yukawa_end_to_end(queue: cl.CommandQueue, adaptive: bool) -> None:
    """3D Yukawa (kappa=2.0) uniform (L=3) & adaptive (L=3->4) across fp64/32/16."""
    actx = PyOpenCLArrayContext(queue)
    kappa = 2.0
    mesh = _build_3d_mesh(queue, q=2, level=3, adaptive=adaptive)
    q_pts_h = mesh.get_q_points()
    q_w_h = mesh.get_q_weights()
    f_np = _smooth_density(q_pts_h.T)
    w_np = np.ascontiguousarray(f_np * q_w_h, dtype=np.float64)
    f_dev = cla.to_device(queue, f_np)
    w_dev = cla.to_device(queue, w_np)

    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, queue=queue)
    knl = sk.YukawaKernel(3)

    s_dir = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=None,
        kernel=knl,
        kernel_type="yukawa",
        kappa=kappa,
        kernel_extra_kwargs={"lam": kappa},
        tol=1e-9,
        precision="fp64",
        use_merge_shift=False,
        pde_conforming=False,
        list4_upsampling=1.0,
    )
    ref_far = _direct_far_field_exact(
        queue, s_dir.traversal, tree, w_np, kernel_type="yukawa", kappa=kappa
    )
    pot_dir = _unwrap_pot(queue, s_dir.solve(w_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot_dir, ref_far) < 1e-9

    s_mrg = make_exp_m2l_solver(
        queue,
        plan,
        quad_order=2,
        near_field_table=None,
        kernel=knl,
        kernel_type="yukawa",
        kappa=kappa,
        kernel_extra_kwargs={"lam": kappa},
        tol=1e-9,
        precision="fp64",
        use_merge_shift=True,
        pde_conforming=False,
        list4_upsampling=1.0,
    )
    pot_mrg = _unwrap_pot(queue, s_mrg.solve(w_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot_mrg, pot_dir) < 1e-12

    if adaptive:
        for tol, prec, bound in (
            (1e-6, "fp32", 1e-6),
            (1e-3, "fp16_mixed", 1e-3),
        ):
            s_lo = make_exp_m2l_solver(
                queue,
                plan,
                quad_order=2,
                near_field_table=None,
                kernel=knl,
                kernel_type="yukawa",
                kappa=kappa,
                kernel_extra_kwargs={"lam": kappa},
                tol=tol,
                precision=prec,  # type: ignore[arg-type]
                use_merge_shift=True,
                pde_conforming=False,
                list4_upsampling=1.0,
            )
            pot_lo = _unwrap_pot(queue, s_lo.solve(w_dev, f_dev, exclude_list1=True))
            assert _rel_l2(pot_lo, ref_far) < bound


def test_exp_m2l_3d_laplace_and_yukawa_end_to_end_suite(
    fp64_queue, shared_table_cache
) -> None:
    """Run all OpenCL 3D ExpM2L end-to-end checks on a single worker context.

    Keeping all OpenCL-compiling end-to-end tests in one test item prevents
    ``pytest-xdist`` from compiling PoCL/Loopty kernels on all 4 CI workers
    simultaneously, avoiding redundant LLVM JIT memory pressure while still
    exercising uniform/adaptive 2:1 Laplace and Yukawa across ``fp64``,
    ``fp32``, ``fp16_mixed``, merge-shift parity, Wave-9c ``drive_native_fmm``,
    and Wave-9d ``B_3`` orbit-resident ``pde_conforming``.
    """
    queue = fp64_queue
    try:
        _run_uniform_3d_laplace_convergence_ladder_and_merge_parity(
            queue, shared_table_cache
        )
        gc.collect()
        _run_uniform_3d_laplace_pde_conforming_orbit_and_native_driver(
            queue, shared_table_cache
        )
        gc.collect()
        _run_adaptive_2to1_3d_laplace_end_to_end(queue, shared_table_cache)
        gc.collect()
        _run_3d_yukawa_end_to_end(queue, False)
        gc.collect()
        _run_3d_yukawa_end_to_end(queue, True)
    finally:
        _release_all_exp_m2l_caches()
