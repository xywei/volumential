# SPDX-License-Identifier: MIT
"""Wave-11c tests: Dimension-Generic (1D / 2D / 3D) Symbolic Cartesian Taylor M2L.

Covers:
1. Canonical :math:`2d`-cone List-2 disjoint partitions:
   1D 2-cone (``4 -> 2, 2``), 2D 4-cone (``40 -> 14, 14, 6, 6``), and
   3D 6-cone (``316 -> 98, 98, 42, 42, 18, 18``).
2. Dimension-generic PDE-compressed Cartesian Taylor basis sizes,
   :math:`B_d` Walsh--Hadamard :math:`2^d`-orthant butterfly M2M/L2L, exact
   2D Cartesian axis-swap involution (:math:`+y \\leftrightarrow +x`), and
   1D/2D SVD compression + telemetry.
3. End-to-end 1D 2-cone FMM on uniform and 2:1-balanced adaptive dyadic trees
   across Yukawa (``monomial_exp`` & ``svd``), Helmholtz, Laplace, Biharmonic,
   and smooth non-PDE kernel :math:`1/(1 + x^2)` (``< 1e-12`` vs direct
   :math:`O(N^2)` sum).
4. End-to-end 2D 4-cone volume FMM on uniform and 2:1-balanced adaptive trees
   across 2D Laplace (``fp16_mixed`` / ``fp32`` / ``fp64``, ``monomial_exp`` &
   ``svd``), 2D Yukawa, 2D Helmholtz (``k=4``), 2D Biharmonic
   (:math:`r^2 \\ln r`), 2D Stokeslet, and :math:`B_2` ``pde_conforming=True``
   parity against ``sumpy``.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sympy as sp

import pyopencl as cl
import pyopencl.array as cla
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential.fmm.driver import make_volume_fmm_wrangler
from volumential.fmm.native_driver import (
    build_native_fmm_plan,
    drive_native_fmm,
    to_host,
)
from volumential.fmm.pde_conforming import PDEConformingConfig
from volumential.fmm.taylor_m2l import (
    SymbolicKernel1D,
    TaylorM2LConfig,
    TaylorM2LFarFieldEngine,
    build_1d_dyadic_plan,
    build_monomial_exp_operators,
    build_svd_operators,
    build_taylor_axis_swaps,
    build_taylor_basis,
    build_taylor_m2l_matrices,
    build_taylor_octant_m2m,
    build_taylor_quadrature,
    canonical_list2_cone_tables,
    compute_m2l_memory_metrics,
    cone_names_for_dim,
    eval_kernel_direct,
    eval_taylor_basis,
    make_taylor_m2l_solver,
    parse_taylor_kernel,
    walsh_hadamard,
)
from volumential.mesh.meshgen import MeshGen2D
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@lru_cache(maxsize=1)
def _cl_ctx_queue() -> tuple[cl.Context, cl.CommandQueue]:
    """Create a module-shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


@pytest.fixture(scope="module", autouse=True)
def _wave11c_module_teardown():
    """Release OpenCL/Loopty compiled caches and glibc arenas after module tests."""
    yield
    with contextlib.suppress(Exception):
        from loopty.backends.opencl import clear_compiled_cache

        clear_compiled_cache()
    _cl_ctx_queue.cache_clear()
    gc.collect()
    _malloc_trim()


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


# ---------------------------------------------------------------------------
# 1. Pure Unit Tests: 2d-Cone Partition, B_d Basis, WH Butterfly, Swaps & SVD
# ---------------------------------------------------------------------------


def test_dim_generic_cones_basis_walsh_hadamard_and_swaps() -> None:
    """Verify 1D/2D/3D 2d-cone partitions, PDE bases, WH butterflies, and swaps."""
    rng = np.random.default_rng(1103)

    # 1. Canonical 2d-cone List-2 partitions
    c1, l1, cid1 = canonical_list2_cone_tables(1)
    c2, l2, cid2 = canonical_list2_cone_tables(2)
    c3, l3, cid3 = canonical_list2_cone_tables(3)
    assert cone_names_for_dim(1) == ("+x", "-x")
    assert cone_names_for_dim(2) == ("+y", "-y", "+x", "-x")
    assert cone_names_for_dim(3) == ("+z", "-z", "+y", "-y", "+x", "-x")
    assert tuple(int(c.shape[0]) for c in c1) == (2, 2)
    assert tuple(int(c.shape[0]) for c in c2) == (14, 14, 6, 6)
    assert tuple(int(c.shape[0]) for c in c3) == (98, 98, 42, 42, 18, 18)
    assert int(np.count_nonzero(l1 >= 0)) == int(np.count_nonzero(cid1 >= 0)) == 4
    assert int(np.count_nonzero(l2 >= 0)) == int(np.count_nonzero(cid2 >= 0)) == 40
    assert int(np.count_nonzero(l3 >= 0)) == int(np.count_nonzero(cid3 >= 0)) == 316

    # 2. B_d Walsh-Hadamard 2^d-orthant orthogonality
    for d in (1, 2, 3):
        n_orth = 1 << d
        wh = walsh_hadamard(d)
        assert wh.shape == (n_orth, n_orth)
        assert np.allclose(wh.T @ wh, float(n_orth) * np.eye(n_orth), atol=1e-14)

    # 3. PDE-compressed basis dimensions in 1D, 2D, and 3D
    for p in (4, 8, 12):
        assert build_taylor_basis(p, pde_order=2, dim=1).n_modes == 2
        assert build_taylor_basis(p, pde_order=4, dim=1).n_modes == 4
        assert build_taylor_basis(p, pde_order=0, dim=1).n_modes == p + 1
        assert build_taylor_basis(p, pde_order=2, dim=2).n_modes == 2 * p + 1
        assert build_taylor_basis(p, pde_order=4, dim=2).n_modes == 4 * p - 2
        assert build_taylor_basis(p, pde_order=0, dim=2).n_modes == (
            (p + 2) * (p + 1) // 2
        )
        assert build_taylor_basis(p, pde_order=2, dim=3).n_modes == (p + 1) ** 2

    # 4. Exact 2D Cartesian axis-swap involution (+y <-> +x) and M2L covariance
    for pde_order, kern in ((2, sk.LaplaceKernel(2)), (4, sk.BiharmonicKernel(2))):
        p = 10
        pk = parse_taylor_kernel(kern)
        bas = build_taylor_basis(p, pde_order=pde_order, dim=2)
        w_y2x, w_x2y = build_taylor_axis_swaps(p, pde_order=pde_order, dim=2)
        assert np.linalg.norm(w_y2x @ w_x2y - np.eye(bas.n_modes)) < 1e-13
        t_axes = build_taylor_m2l_matrices(
            pk, bas, np.array([[0.0, 2.0], [2.0, 0.0]]), box_extent=0.5
        )
        assert _rel_l2(w_y2x.T @ t_axes[0] @ w_y2x, t_axes[1]) < 1e-13
    assert build_taylor_axis_swaps(8, pde_order=2, dim=1) == ()

    # 5. Exact 2^d-orthant M2M shift in 1D and 2D
    for d in (1, 2):
        u_c = rng.uniform(-0.35, 0.35, size=(10, d))
        w_c = rng.standard_normal(10)
        u_p = 0.5 * u_c + 0.25
        y_far = np.array([[2.7]]) if d == 1 else np.array([[2.3, -2.9]])
        cases = (
            [
                parse_taylor_kernel(kernel_type="yukawa", kappa=2.0, dim=1),
                parse_taylor_kernel(kernel_type="helmholtz", helmholtz_k=3.0, dim=1),
                parse_taylor_kernel(kernel_type="biharmonic", dim=1),
            ]
            if d == 1
            else [
                parse_taylor_kernel(sk.LaplaceKernel(2)),
                parse_taylor_kernel(
                    sk.YukawaKernel(2), kernel_extra_kwargs={"lam": 2.0}
                ),
                parse_taylor_kernel(
                    sk.HelmholtzKernel(2), kernel_extra_kwargs={"k": 3.0}
                ),
                parse_taylor_kernel(sk.BiharmonicKernel(2)),
            ]
        )
        for pk in cases:
            p_m2m = 14
            b_par, b_ch = 1.0, 0.5
            bas_p = build_taylor_basis(
                p_m2m,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_par),
                dim=d,
            )
            bas_c = build_taylor_basis(
                p_m2m,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_ch),
                dim=d,
            )
            t_m2m = build_taylor_octant_m2m(
                p_m2m,
                pde_order=pk.pde_order,
                sigma_child=pk.sigma_at_extent(b_ch),
                dim=d,
            )
            m_c = eval_taylor_basis(bas_c, *(u_c[:, ax] for ax in range(d))).T @ w_c
            m_p_dir = (
                eval_taylor_basis(bas_p, *(u_p[:, ax] for ax in range(d))).T @ w_c
            )
            t_far = build_taylor_m2l_matrices(pk, bas_p, y_far, box_extent=b_par)[0][
                0
            ]
            v_sh = np.dot(t_far, t_m2m @ m_c)
            v_dr = np.dot(t_far, m_p_dir)
            assert abs(v_sh - v_dr) / max(abs(v_dr), 1e-30) < 1e-10

    # 6. 2D quadrature ladders, SVD compression, and memory telemetry
    q2_2 = build_taylor_quadrature(1e-2, kind="laplace", dim=2)
    q2_5 = build_taylor_quadrature(1e-5, kind="laplace", dim=2)
    q2_9 = build_taylor_quadrature(1e-9, kind="laplace", dim=2)
    assert q2_2.n_lam < q2_5.n_lam < q2_9.n_lam
    mono_2d = build_monomial_exp_operators(
        18, kind="laplace", tol=1e-9, box_extent=0.5, dim=2
    )
    met_2d = compute_m2l_memory_metrics(
        m2l_mode="monomial_exp",
        order=18,
        n_modes=mono_2d.basis.n_modes,
        avg_cousins=27.0,
        monomial_ops=mono_2d,
    )
    assert met_2d["dim"] == 2
    assert met_2d["table_compression_vs_sumpy_fft"] > 10.0

    x_sym = sp.Symbol("x", real=True)
    for pk, order, tol in (
        (parse_taylor_kernel(sk.LaplaceKernel(2)), 14, 1e-8),
        (
            parse_taylor_kernel(sk.HelmholtzKernel(2), kernel_extra_kwargs={"k": 4}),
            16,
            1e-8,
        ),
        (parse_taylor_kernel(sk.BiharmonicKernel(2)), 14, 1e-8),
        (
            parse_taylor_kernel(
                sk.StokesletComponentKernel(2, 0, 1),
                kernel_extra_kwargs={"mu": 1.2},
            ),
            12,
            1e-6,
        ),
        (
            parse_taylor_kernel(SymbolicKernel1D(1 / (1 + x_sym**2), x_sym), dim=1),
            20,
            1e-12,
        ),
    ):
        svd_ops = build_svd_operators(order, pk, tol=tol, box_extent=0.5)
        for cp in svd_ops.cone_pair_ops:
            assert cp.max_rel_err < tol


# ---------------------------------------------------------------------------
# 2. End-to-End 1D 2-Cone FMM (Uniform & Adaptive 2:1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive", [False, True], ids=["uniform", "adaptive_2to1"])
def test_wave11c_1d_two_cone_all_kernels(adaptive: bool) -> None:
    """Verify 1D 2-cone FMM to < 1e-12 vs direct O(N^2) sum across 5 kernels."""
    _, queue = _cl_ctx_queue()
    pred = (lambda ctr, _ext, lv: lv < 5 and abs(ctr) < 0.35) if adaptive else None
    plan1, pts1, w1 = build_1d_dyadic_plan(
        queue, quad_order=6, level=4, a=-1.0, b=1.0, refine_predicate=pred
    )
    if adaptive:
        l3_t, _ = plan1.traversal_plan.query_list3_pairs()
        l4_t, _ = plan1.traversal_plan.query_list4_pairs()
        assert l3_t.size > 0 and l4_t.size > 0

    f1 = (np.sin(2.7 * pts1) + 0.4 * np.cos(1.3 * pts1)).astype(np.float64)
    fw1 = f1 * w1

    l1_t, l1_s = plan1.traversal_plan.query_list1_pairs()
    l1_by_t: dict[int, set[int]] = {}
    for tb, sb in zip(l1_t, l1_s, strict=True):
        l1_by_t.setdefault(int(tb), set()).add(int(sb))
    starts = to_host(queue, plan1.traversal.tree.box_source_starts)
    counts = to_host(queue, plan1.traversal.tree.box_source_counts_nonchild)
    leaves = plan1.geometry.leaf_box_ids

    def exact_1d_far(pk: Any) -> np.ndarray:
        ref = np.zeros(
            pts1.size, dtype=np.complex128 if pk.is_complex else np.float64
        )
        for lf in leaves:
            t0, tc = int(starts[lf]), int(counts[lf])
            mask = np.ones(pts1.size, dtype=bool)
            for eb in l1_by_t.get(int(lf), set()):
                s0, sc = int(starts[eb]), int(counts[eb])
                mask[s0 : s0 + sc] = False
            diff = pts1[t0 : t0 + tc, None] - pts1[None, mask]
            ref[t0 : t0 + tc] = eval_kernel_direct(pk, diff[..., None]) @ fw1[mask]
        return ref

    x_sym = sp.Symbol("x", real=True)
    for label, k_arg, kt, ekw, mode in (
        ("yukawa_mono", None, "yukawa", {"lam": 2.0}, "monomial_exp"),
        ("yukawa_svd", None, "yukawa", {"lam": 2.0}, "svd"),
        ("helmholtz", None, "helmholtz", {"k": 3.0}, "svd"),
        ("laplace", None, "laplace", {}, "svd"),
        ("biharmonic", None, "biharmonic", {}, "svd"),
        (
            "smooth_1/(1+x^2)",
            SymbolicKernel1D(1 / (1 + x_sym**2), x_sym),
            None,
            {},
            "svd",
        ),
    ):
        pk = parse_taylor_kernel(
            k_arg, kernel_type=kt, kernel_extra_kwargs=ekw, dim=1
        )
        ref = exact_1d_far(pk)
        solver = make_taylor_m2l_solver(
            queue,
            plan1,
            quad_order=6,
            kernel=k_arg,
            kernel_type=kt or "laplace",
            kernel_extra_kwargs=ekw,
            tol=1e-12,
            m2l_mode=mode,
            pde_conforming=False,
            list4_upsampling=1.0,
        )
        assert isinstance(solver, TaylorM2LFarFieldEngine)
        assert solver.dim == 1
        pot = to_host(queue, solver.solve(fw1, f1, exclude_list1=True))
        err = _rel_l2(pot, ref)
        assert err < 1e-12, f"1D adaptive={adaptive} {label}: err={err:.3e}"


# ---------------------------------------------------------------------------
# 3. End-to-End 2D 4-Cone Volume FMM (Uniform, Adaptive 2:1, & PDE-Conforming)
# ---------------------------------------------------------------------------


def _build_2d_tree_and_samples(
    queue: cl.CommandQueue,
    *,
    q_order: int = 4,
    level: int = 3,
    adaptive: bool = False,
):
    """Build a 2D volume mesh, native plan, smooth density, and sample masks."""
    actx = PyOpenCLArrayContext(queue)
    mesh = MeshGen2D(q_order, level, a=-1.0, b=1.0, queue=queue)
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
    geom = plan.geometry

    pts_t = np.stack(
        [to_host(queue, tree.targets[d]).astype(np.float64) for d in range(2)],
        axis=1,
    )
    src_t = np.stack(
        [to_host(queue, tree.sources[d]).astype(np.float64) for d in range(2)],
        axis=1,
    )
    pts_u = np.asarray(q_pts_h, dtype=np.float64)
    if pts_u.shape[0] == 2 and pts_u.shape[1] != 2:
        pts_u = pts_u.T
    f_user = (
        np.sin(2.1 * pts_u[:, 0]) * np.cos(1.7 * pts_u[:, 1]) + 0.35
    ).astype(np.float64)
    fw_user = f_user * w_np
    u_s_ids = to_host(queue, tree.user_source_ids).astype(np.int64)
    fw_tree = fw_user[u_s_ids]

    l1_t, l1_s = plan.traversal_plan.query_list1_pairs(queue=None)
    l1_by_t: dict[int, set[int]] = {}
    for t_b, s_b in zip(l1_t, l1_s, strict=True):
        l1_by_t.setdefault(int(t_b), set()).add(int(s_b))

    leaf_ids = geom.leaf_box_ids
    t_starts = to_host(queue, tree.box_target_starts).astype(np.int64)
    s_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
    s_counts = to_host(queue, tree.box_source_counts_nonchild).astype(np.int64)

    if adaptive:
        levels = geom.box_levels
        min_lv, max_lv = int(levels[leaf_ids].min()), int(levels[leaf_ids].max())
        sample_leaves = [lf for lf in leaf_ids if levels[lf] == min_lv][:4] + [
            lf for lf in leaf_ids if levels[lf] == max_lv
        ][:4]
    else:
        sample_leaves = list(leaf_ids[:: max(1, len(leaf_ids) // 8)][:8])

    sample_tree_idx: list[int] = []
    sample_excl_mask: list[np.ndarray] = []
    for lf in sample_leaves:
        sample_tree_idx.append(int(t_starts[lf]) + 3)
        excl = l1_by_t.get(int(lf), set()) | {int(lf)}
        mask = np.ones(pts_t.shape[0], dtype=bool)
        for eb in excl:
            s0, sc = int(s_starts[eb]), int(s_counts[eb])
            mask[s0 : s0 + sc] = False
        sample_excl_mask.append(mask)

    sample_tree_idx_arr = np.asarray(sample_tree_idx, dtype=np.int64)
    sample_user_idx = u_s_ids[sample_tree_idx_arr]

    def exact_far_field(kern: Any, ekw: dict[str, Any]) -> np.ndarray:
        pk = parse_taylor_kernel(kern, kernel_extra_kwargs=ekw)
        out = np.zeros(
            len(sample_tree_idx_arr),
            dtype=np.complex128 if pk.is_complex else np.float64,
        )
        for i, (p_i, msk) in enumerate(
            zip(sample_tree_idx_arr, sample_excl_mask, strict=True)
        ):
            diff = pts_t[p_i][None, :] - src_t[msk]
            out[i] = np.dot(eval_kernel_direct(pk, diff), fw_tree[msk])
        return out

    return plan, fw_user, f_user, sample_user_idx, exact_far_field


def test_wave11c_2d_four_cone_uniform_all_kernels_and_precisions() -> None:
    """Verify uniform 2D 4-cone FMM across Laplace, Yukawa, Helmholtz, Biharm,
    Stokeslet, and fp16_mixed/fp32/fp64 tiers.
    """
    _, queue = _cl_ctx_queue()
    plan, fw_user, f_user, sample_user_idx, exact_far_field = (
        _build_2d_tree_and_samples(queue, q_order=4, level=3, adaptive=False)
    )

    # 1. 2D Laplace precision ladder (fp16_mixed / fp32 / fp64) + svd parity
    ref_lap = exact_far_field(sk.LaplaceKernel(2), {})
    for tol, mode, prec, dt in (
        (1e-2, "monomial_exp", "fp16_mixed", np.float32),
        (1e-5, "monomial_exp", "fp32", np.float32),
        (1e-9, "monomial_exp", "fp64", np.float64),
        (1e-9, "svd", "fp64", np.float64),
    ):
        solver = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=4,
            kernel=sk.LaplaceKernel(2),
            tol=tol,
            m2l_mode=mode,
            precision=prec,
            pde_conforming=False,
        )
        assert solver.dim == 2
        pot = to_host(
            queue,
            solver.solve(fw_user.astype(dt), f_user.astype(dt), exclude_list1=True),
        )
        err = _rel_l2(pot[sample_user_idx], ref_lap)
        assert err < tol, f"2D Laplace {mode}/{prec}: err={err:.3e} >= {tol}"

    # 2. Multi-kernel 2D matrix: Yukawa, Helmholtz k=4, Biharmonic, Stokeslet
    for kern, ekw, mode, tol in (
        (sk.YukawaKernel(2), {"lam": 2.0}, "monomial_exp", 1e-9),
        (sk.YukawaKernel(2), {"lam": 2.0}, "svd", 1e-9),
        (sk.HelmholtzKernel(2), {"k": 4.0}, "svd", 1e-9),
        (sk.BiharmonicKernel(2), {}, "svd", 1e-9),
        (sk.StokesletComponentKernel(2, 0, 1), {"mu": 1.5}, "svd", 1e-7),
    ):
        ref = exact_far_field(kern, ekw)
        solver = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=4,
            kernel=kern,
            tol=tol,
            m2l_mode=mode,
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
        )
        pot = to_host(queue, solver.solve(fw_user, f_user, exclude_list1=True))
        err = _rel_l2(pot[sample_user_idx], ref)
        assert err < tol, f"2D {kern} ({mode}): err={err:.3e} >= {tol}"


def test_wave11c_2d_adaptive_2to1_and_pde_conforming_vs_sumpy(
    tmp_path: Path,
) -> None:
    """Verify adaptive 2:1 2D List-3/List-4 and B_2 pde_conforming=True vs sumpy."""
    _, queue = _cl_ctx_queue()
    plan, fw_user, f_user, sample_user_idx, exact_far_field = (
        _build_2d_tree_and_samples(queue, q_order=4, level=3, adaptive=True)
    )

    l3_t, _ = plan.traversal_plan.query_list3_pairs(queue=None)
    l4_t, _ = plan.traversal_plan.query_list4_pairs(queue=None)
    assert l3_t.size > 0 and l4_t.size > 0

    # 1. Adaptive 2:1 far-field across Laplace, Yukawa, Helmholtz, Biharmonic
    for kern, ekw, mode, tol in (
        (sk.LaplaceKernel(2), {}, "monomial_exp", 1e-9),
        (sk.YukawaKernel(2), {"lam": 2.0}, "monomial_exp", 1e-9),
        (sk.HelmholtzKernel(2), {"k": 4.0}, "svd", 1e-9),
        (sk.BiharmonicKernel(2), {}, "svd", 1e-9),
    ):
        ref = exact_far_field(kern, ekw)
        solver = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=4,
            kernel=kern,
            tol=tol,
            m2l_mode=mode,
            kernel_extra_kwargs=ekw,
            pde_conforming=False,
            list4_upsampling=1.0,
        )
        pot = to_host(queue, solver.solve(fw_user, f_user, exclude_list1=True))
        err_coarse = _rel_l2(pot[sample_user_idx[:4]], ref[:4])
        err_fine = _rel_l2(pot[sample_user_idx[4:]], ref[4:])
        assert err_coarse < tol, f"2D adap {kern} List-3 err={err_coarse:.3e}"
        assert err_fine < tol, f"2D adap {kern} List-4 err={err_fine:.3e}"

    # 2. Full 2D volume FMM with B_2 pde_conforming=True cross-checked against sumpy
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_w11c_laplace_2d.sqlite"),
        root_extent=2.0,
        dtype=np.float64,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=6,
        radial_quad_order=12,
    )
    tbl, _ = tm.get_table(2, "Laplace", q_order=4, queue=queue, build_config=cfg)
    fw_d = cla.to_device(queue, fw_user)
    f_d = cla.to_device(queue, f_user)

    solver_pde = TaylorM2LFarFieldEngine(
        queue,
        plan,
        quad_order=4,
        kernel=sk.LaplaceKernel(2),
        near_field_table=tbl,
        config=TaylorM2LConfig(
            tol=1e-9,
            m2l_mode="monomial_exp",
            pde_conforming=True,
            list4_upsampling=1.0,
        ),
    )
    assert solver_pde._pde_conforming_active()
    sumpy_wr = make_volume_fmm_wrangler(
        queue,
        plan,
        sk.LaplaceKernel(2),
        tbl,
        quad_order=4,
        fmm_order=14,
        pde_conforming=PDEConformingConfig(traversal_mode="implicit_morton"),
        traversal_mode="implicit_morton",
    )
    pot_taylor = to_host(queue, solver_pde.solve(fw_d, f_d))
    pot_sumpy = to_host(
        queue,
        drive_native_fmm(
            plan, sumpy_wr, fw_d, f_d, traversal_mode="implicit_morton"
        )[0],
    )
    err_vs_sumpy = _rel_l2(pot_taylor, pot_sumpy)
    assert err_vs_sumpy < 1e-6, f"2D pde_conforming vs sumpy err={err_vs_sumpy:.3e}"


def test_wave11c_edge_cases_and_symmetry_contracts() -> None:
    """Verify dimension validation, zero-base 1D jets, small-kappa 2D Yukawa,
    asymmetric 1D/2D symbolic kernels, and 1D memory_stats contract.
    """
    # 1. Dimension mismatch rejected before 1D dispatch
    with pytest.raises(ValueError, match="does not match requested dim=1"):
        parse_taylor_kernel(sk.LaplaceKernel(2), dim=1)

    # 2. Zero-base nonnegative integer power in 1D forward-AD Taylor jet
    x_sym = sp.Symbol("x", real=True)
    poly_kern = SymbolicKernel1D(expr=(x_sym**2 - 1) ** 2, var=x_sym, name="poly")
    parsed_poly = parse_taylor_kernel(poly_kern, dim=1)
    basis_poly = build_taylor_basis(6, pde_order=0, dim=1)
    t_poly = build_taylor_m2l_matrices(
        parsed_poly,
        basis_poly,
        np.array([[2.0], [-2.0]], dtype=np.float64),
        box_extent=0.5,
    )
    assert np.all(np.isfinite(t_poly)), "zero-base integer power produced non-finite"

    # 3. Ultra-small kappa_b 2D Yukawa monomial_exp radial quadrature
    from scipy.special import k0

    q_tiny_y = build_taylor_quadrature(
        1e-9, kind="yukawa", kappa_b=1e-10, dim=2
    )
    for dx_v, dy_v in ((0.0, 2.0), (3.0, 2.0), (-2.0, 3.0)):
        r_v = float(np.hypot(dx_v, dy_v))
        approx_v = float(
            np.sum(
                q_tiny_y.rad_weights
                * np.exp(-q_tiny_y.s_decay * dy_v)
                * np.cos(q_tiny_y.lam * dx_v)
            )
            / (2.0 * np.pi)
        )
        exact_v = float(k0(1e-10 * r_v) / (2.0 * np.pi))
        assert abs(approx_v - exact_v) < 1e-11, (
            f"2D Yukawa kappa_b=1e-10 ({dx_v},{dy_v}): "
            f"approx={approx_v:.12g} exact={exact_v:.12g}"
        )

    # 4. Non-even 1D symbolic kernel (x + 4) + memory_stats contract
    _, queue = _cl_ctx_queue()
    plan_1d, q_pts, q_wts = build_1d_dyadic_plan(queue, quad_order=6, level=4)
    f_vals = np.sin(2.5 * q_pts) + 0.4 * np.cos(4.0 * q_pts) + 0.7
    fw_vals = f_vals * q_wts
    asym_1d = SymbolicKernel1D(expr=x_sym + 4, var=x_sym, name="lin_asym")
    parsed_asym = parse_taylor_kernel(asym_1d, dim=1)
    assert not parsed_asym.is_isotropic
    solver_asym = make_taylor_m2l_solver(
        queue,
        plan_1d,
        quad_order=6,
        kernel=asym_1d,
        tol=1e-12,
        m2l_mode="svd",
        pde_conforming=False,
    )
    mem_stats: dict[str, object] = {}
    pot_asym = to_host(
        queue,
        solver_asym.solve(
            fw_vals, f_vals, exclude_list1=True, memory_stats=mem_stats
        ),
    )
    l1_t, l1_s = plan_1d.traversal_plan.query_list1_pairs()
    l1_by_t: dict[int, set[int]] = {}
    for tb, sb in zip(l1_t, l1_s, strict=True):
        l1_by_t.setdefault(int(tb), set()).add(int(sb))
    starts_1d = to_host(queue, plan_1d.traversal.tree.box_source_starts)
    counts_1d = to_host(queue, plan_1d.traversal.tree.box_source_counts_nonchild)
    ref_asym = np.zeros(q_pts.size, dtype=np.float64)
    for lf in plan_1d.geometry.leaf_box_ids:
        t0, tc = int(starts_1d[lf]), int(counts_1d[lf])
        mask = np.ones(q_pts.size, dtype=bool)
        for eb in l1_by_t.get(int(lf), set()):
            s0, sc = int(starts_1d[eb]), int(counts_1d[eb])
            mask[s0 : s0 + sc] = False
        diff = q_pts[t0 : t0 + tc, None] - q_pts[None, mask]
        ref_asym[t0 : t0 + tc] = (
            eval_kernel_direct(parsed_asym, diff[..., None]) @ fw_vals[mask]
        )
    err_asym = _rel_l2(pot_asym, ref_asym)
    assert err_asym < 1e-12, f"1D non-even kernel err={err_asym:.3e}"
    assert mem_stats["n_leaves"] == 16
    assert mem_stats["dim"] == 1
    assert "taylor_m2l" in mem_stats

    # 5. Anisotropic 2D symbolic kernel (x^2 + 4 y^2) rotates x-cone cleanly
    class _Aniso2DKernel:
        dim = 2
        is_complex_valued = False

        def get_expression(self, dist_vec: Any) -> Any:
            return dist_vec[0] ** 2 + 4 * dist_vec[1] ** 2

        def get_global_scaling_const(self) -> float:
            return 1.0

        def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
            _ = dist_vec
            return expr

    aniso_2d = _Aniso2DKernel()
    plan_2d, fw_u, f_u, sample_idx, exact_far = _build_2d_tree_and_samples(
        queue, q_order=4, level=3, adaptive=False
    )
    solver_aniso = make_taylor_m2l_solver(
        queue,
        plan_2d,
        quad_order=4,
        kernel=aniso_2d,
        tol=1e-10,
        order=4,
        m2l_mode="svd",
        pde_conforming=False,
    )
    pot_aniso = to_host(queue, solver_aniso.solve(fw_u, f_u, exclude_list1=True))
    ref_aniso = exact_far(aniso_2d, {})
    err_aniso = _rel_l2(pot_aniso[sample_idx], ref_aniso)
    assert err_aniso < 1e-12, f"2D anisotropic symbolic kernel err={err_aniso:.3e}"

    # 6. Mixed-reflection-parity 2D symbolic kernel rejected cleanly
    class _NonRefl2DKernel:
        dim = 2
        is_complex_valued = False

        def get_expression(self, dist_vec: Any) -> Any:
            return dist_vec[0] + 4

        def get_global_scaling_const(self) -> float:
            return 1.0

        def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
            _ = dist_vec
            return expr

    with pytest.raises(ValueError, match="reflection symmetry"):
        build_svd_operators(6, parse_taylor_kernel(_NonRefl2DKernel()), tol=1e-6)

