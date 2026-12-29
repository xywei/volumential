# SPDX-License-Identifier: MIT
"""Wave-11 tests: Symbolic Cartesian Taylor 6-Cone M2L Engine.

Covers:
1. 6-cone List-2 disjoint partition (316 -> 98/98/42/42/18/18) and quadrature
   ladders for 3D Laplace, Yukawa, and Biharmonic.
2. Symbolic PDE-compressed Cartesian Taylor basis, 8x Walsh--Hadamard octant
   M2M/L2L, exact degree-block Cartesian axis swaps, universal 32-quadrant SVD
   compression, and table-bytes / FLOP-to-byte telemetry.
3. Formal Loopty verification: ``IslOracle()`` (0 REFUTED across all 25 kernels),
   ``lanky.check.check_path`` (0 REFUTED), and ``assert_perf_budget`` on GPU
   schedules (0 strided R/W, 0 warnings, 0 ``WARP_TAIL_WASTE``).
4. End-to-end 3D volume FMM on uniform and 2:1-balanced adaptive trees across
   Laplace (``fp16_mixed``/``fp32``/``fp64``, direct vs CGR99 merge-shift,
   ``monomial_exp`` & ``svd``), Yukawa, Helmholtz (``k=2, 4``), Biharmonic
   (``monomial_exp`` & ``svd``), Stokeslet, and Wave-9d ``B_3`` orbit-resident
   ``pde_conforming=True`` cross-checked against ``sumpy``.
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
from loopty.perf.tools import assert_perf_budget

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
    CONE_NAMES,
    TaylorM2LConfig,
    TaylorM2LFarFieldEngine,
    build_monomial_exp_operators,
    build_svd_operators,
    build_taylor_axis_swaps,
    build_taylor_basis,
    build_taylor_m2l_matrices,
    build_taylor_octant_m2m,
    build_taylor_quadrature,
    canonical_list2_cone_tables,
    compute_m2l_memory_metrics,
    eval_kernel_direct,
    eval_taylor_basis,
    kernels as taylor_kernels,
    make_taylor_m2l_solver,
    parse_taylor_kernel,
    select_taylor_m2l_order,
    walsh_hadamard_8,
)
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


_REPO_ROOT = Path(__file__).resolve().parent.parent
_KERNELS_DIR = _REPO_ROOT / "volumential" / "fmm" / "taylor_m2l" / "kernels"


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
def _wave11_module_teardown():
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
# 1. Pure Unit Tests: 6-Cone Partition, Basis, M2M, Axis Swaps, SVD & Metrics
# ---------------------------------------------------------------------------


def test_six_cone_partition_and_quadrature_ladders() -> None:
    """Verify 316-offset 6-cone partition and Laplace/Yukawa/Biharmonic rules."""
    cone_offs, cone_lut, cid_lut = canonical_list2_cone_tables()
    assert len(CONE_NAMES) == 6
    assert tuple(int(c.shape[0]) for c in cone_offs) == (98, 98, 42, 42, 18, 18)
    assert sum(int(c.shape[0]) for c in cone_offs) == 316
    assert int(np.count_nonzero(cone_lut >= 0)) == 316
    assert int(np.count_nonzero(cid_lut >= 0)) == 316

    # Order selection monotonicity across kernels
    tols = (1e-2, 1e-5, 1e-9)
    for kind, pb in (
        ("laplace", 0.0),
        ("yukawa", 1.5),
        ("helmholtz", 2.0),
        ("biharmonic", 0.0),
    ):
        orders = [select_taylor_m2l_order(t, kind=kind, param_b=pb) for t in tols]
        assert orders == sorted(orders)
        assert orders[0] < orders[-1]

    # Quadrature ladders build cleanly with decreasing error budgets
    q_l2 = build_taylor_quadrature(1e-2, kind="laplace")
    q_l5 = build_taylor_quadrature(1e-5, kind="laplace")
    q_l9 = build_taylor_quadrature(1e-9, kind="laplace")
    assert q_l2.avg_mode_count < q_l5.avg_mode_count < q_l9.avg_mode_count

    q_yk = build_taylor_quadrature(1e-6, kind="yukawa", kappa_b=1.2)
    q_bh = build_taylor_quadrature(1e-6, kind="biharmonic")
    assert q_yk.n_lam > 0 and q_bh.n_lam > 0 and q_bh.bih_const_c > 0.0


def test_symbolic_pde_basis_octant_m2m_and_axis_swaps() -> None:
    """Verify PDE-compressed mode counts, 8x octant M2M, and exact axis swaps."""
    rng = np.random.default_rng(7)

    # 1. Exact mode counts: (p+1)^2 for 2nd-order, (p+1)^2 + (p-1)^2 for 4th-order
    for p in (4, 8, 12):
        b2 = build_taylor_basis(p, pde_order=2)
        b4 = build_taylor_basis(p, pde_order=4)
        assert b2.n_modes == (p + 1) ** 2
        assert b4.n_modes == (p + 1) ** 2 + (p - 1) ** 2

    # 2. Walsh-Hadamard 8x8 orthogonality: H^T H = 8 I
    wh = walsh_hadamard_8()
    assert np.allclose(wh.T @ wh, 8.0 * np.eye(8), atol=1e-14)

    # 3. Exact degree-block Cartesian axis swaps and M2L covariance
    for pde_order, kern in ((2, sk.LaplaceKernel(3)), (4, sk.BiharmonicKernel(3))):
        p = 8
        pk = parse_taylor_kernel(kern)
        bas = build_taylor_basis(p, pde_order=pde_order)
        w_z2y, w_z2x, w_y2z, w_x2z = build_taylor_axis_swaps(p, pde_order=pde_order)
        assert np.linalg.norm(w_y2z @ w_z2y - np.eye(bas.n_modes)) < 1e-13
        assert np.linalg.norm(w_x2z @ w_z2x - np.eye(bas.n_modes)) < 1e-13

        t_axes = build_taylor_m2l_matrices(
            pk, bas, np.array([[0.0, 0.0, 2.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
        )
        assert _rel_l2(w_z2y.T @ t_axes[0] @ w_z2y, t_axes[1]) < 1e-13
        assert _rel_l2(w_z2x.T @ t_axes[0] @ w_z2x, t_axes[2]) < 1e-13

    # 4. 8x octant M2M exactness on physical potentials across 4 PDEs
    p_m2m = 12
    u_child = rng.uniform(-0.4, 0.4, size=(12, 3))
    w_child = rng.standard_normal(12)
    y_far = np.array([[2.7, -1.9, 3.1]])
    for kern, ekw in (
        (sk.LaplaceKernel(3), {}),
        (sk.YukawaKernel(3), {"lam": 1.5}),
        (sk.HelmholtzKernel(3), {"k": 2.0}),
        (sk.BiharmonicKernel(3), {}),
    ):
        pk = parse_taylor_kernel(kern, kernel_extra_kwargs=ekw)
        b_parent = 1.0
        b_child = 0.5
        bas_p = build_taylor_basis(
            p_m2m, pde_order=pk.pde_order, sigma_b=pk.sigma_at_extent(b_parent)
        )
        bas_c = build_taylor_basis(
            p_m2m, pde_order=pk.pde_order, sigma_b=pk.sigma_at_extent(b_child)
        )
        t_m2m = build_taylor_octant_m2m(
            p_m2m,
            pde_order=pk.pde_order,
            sigma_child=pk.sigma_at_extent(b_child),
        )
        # Child in octant (+,+,+): u_p = 0.5 * u_c + 0.25
        u_parent = 0.5 * u_child + 0.25
        m_child = (
            eval_taylor_basis(bas_c, u_child[:, 0], u_child[:, 1], u_child[:, 2]).T
            @ w_child
        )
        m_parent_shifted = t_m2m @ m_child
        m_parent_direct = (
            eval_taylor_basis(
                bas_p, u_parent[:, 0], u_parent[:, 1], u_parent[:, 2]
            ).T
            @ w_child
        )
        # Evaluate multipole potential at far point via M2L (offset d = y_far)
        t_far = build_taylor_m2l_matrices(pk, bas_p, y_far, box_extent=b_parent)[0][
            0
        ]
        v_shifted = float(np.abs(np.dot(t_far, m_parent_shifted)))
        v_direct = float(np.abs(np.dot(t_far, m_parent_direct)))
        assert abs(v_shifted - v_direct) / max(v_direct, 1e-30) < 1e-9


def test_svd_compression_and_memory_flop_to_byte_metrics() -> None:
    """Verify SVD < tol reconstruction and monomial_exp table compression."""
    for kern, ekw, order, tol in (
        (sk.LaplaceKernel(3), {}, 12, 1e-6),
        (sk.HelmholtzKernel(3), {"k": 4.0}, 14, 1e-6),
        (sk.BiharmonicKernel(3), {}, 12, 1e-6),
        (sk.StokesletComponentKernel(3, 0, 1), {"mu": 1.2}, 10, 1e-5),
    ):
        pk = parse_taylor_kernel(kern, kernel_extra_kwargs=ekw)
        svd_ops = build_svd_operators(order, pk, tol=tol, box_extent=0.5)
        for cp in svd_ops.cone_pair_ops:
            assert cp.max_rel_err < tol, f"{pk.kind}: {cp.max_rel_err:.2e} >= {tol}"
            assert cp.rank < svd_ops.basis.n_modes

    # Flagship monomial_exp memory & FLOP-to-byte advantage vs dense & sumpy FFT
    mono_ops = build_monomial_exp_operators(
        18, kind="laplace", tol=1e-9, box_extent=1.0
    )
    m_mono = compute_m2l_memory_metrics(
        m2l_mode="monomial_exp",
        order=18,
        n_modes=mono_ops.basis.n_modes,
        dtype_bytes=8,
        monomial_ops=mono_ops,
    )
    assert m_mono["shift_table_compression_ratio"] > 5.0
    assert m_mono["table_compression_vs_sumpy_fft"] > 100.0
    assert m_mono["e2e_flop_per_byte"] > 0.5


# ---------------------------------------------------------------------------
# 2. Formal Loopty Proofs (IslOracle, lanky check) & GPU assert_perf_budget
# ---------------------------------------------------------------------------


def test_loopty_formal_verification_and_gpu_perf_budget() -> None:
    """Prove 0 REFUTED under IslOracle/lanky and 0 warnings under GPU perf budget."""
    from lanky.check import check_path
    from lanky.ledger import Status
    from loopty import IslOracle, decided_facts

    # 1. IslOracle on all 30 @kernel functions
    all_kernels = [
        getattr(taylor_kernels, name)
        for name in taylor_kernels.__all__
        if name.endswith("_kernel")
    ]
    assert len(all_kernels) == 30
    oracle = IslOracle()
    for knl in all_kernels:
        term_facts = decided_facts(knl.term)
        assert term_facts, f"expected facts for {knl.term.name}"
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, f"{knl.term.name} undecided: {fact}"

    # 2. lanky check_path (0 REFUTED across entire kernels subpackage)
    kernel_files = sorted(_KERNELS_DIR.glob("*.py"))
    assert kernel_files, f"no kernel files found in {_KERNELS_DIR}"
    for kernel_file in kernel_files:
        report = check_path(kernel_file)
        refuted = list(report.by_status(Status.REFUTED))
        assert not refuted, (
            f"lanky refuted facts in {kernel_file.name}: {refuted[:5]}"
        )

    # 3. GPU assert_perf_budget on all flagship schedules (0 strided R/W, 0 warnings)
    spec_f64: dict[str, Any] = {
        "T_val": np.float64,
        "T_mat": np.float64,
        "T_out": np.float64,
    }
    spec_fp16: dict[str, Any] = {}
    gpu_schedules: list[tuple[str, Any, dict[str, Any]]] = [
        ("p2m", taylor_kernels.taylor_p2m_volume_schedule("gpu", 32, 1), spec_f64),
        ("l2p", taylor_kernels.taylor_l2p_volume_schedule("gpu", 32, 1), spec_f64),
        (
            "wh_fwd",
            taylor_kernels.taylor_octant_wh_forward_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "m2m_wh",
            taylor_kernels.taylor_m2m_apply_wh_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "l2l_wh",
            taylor_kernels.taylor_l2l_apply_wh_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "wh_bwd",
            taylor_kernels.taylor_octant_wh_backward_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "sparse_apply",
            taylor_kernels.taylor_sparse_apply_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "t2e_rad",
            taylor_kernels.taylor_t2e_radial_horner_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "t2e_bih_rad",
            taylor_kernels.taylor_t2e_biharmonic_radial_horner_schedule(
                "gpu", 32, 1
            ),
            spec_f64,
        ),
        (
            "t2e_bessel_rad",
            taylor_kernels.taylor_t2e_bessel_radial_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "t2e_az",
            taylor_kernels.taylor_t2e_azimuthal_rec_schedule("gpu", 64, 1),
            spec_f64,
        ),
        (
            "e2e_sep",
            taylor_kernels.taylor_e2e_sep_csr_schedule("gpu", 64, 1),
            spec_f64,
        ),
        (
            "e2e_sep_fp16",
            taylor_kernels.taylor_e2e_sep_fp16_csr_schedule("gpu", 64, 1),
            spec_fp16,
        ),
        (
            "e2e_bih_sep",
            taylor_kernels.taylor_e2e_biharmonic_sep_csr_schedule("gpu", 64, 1),
            spec_f64,
        ),
        (
            "e2t_az",
            taylor_kernels.taylor_e2t_azimuthal_rec_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "e2t_rad",
            taylor_kernels.taylor_e2t_radial_horner_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "e2t_bih_rad",
            taylor_kernels.taylor_e2t_biharmonic_radial_horner_schedule(
                "gpu", 32, 1
            ),
            spec_f64,
        ),
        (
            "e2t_bessel_rad",
            taylor_kernels.taylor_e2t_bessel_radial_schedule("gpu", 32, 1),
            spec_f64,
        ),
        (
            "svd_m2l",
            taylor_kernels.taylor_svd_m2l_csr_schedule("gpu", 64, 1),
            spec_f64,
        ),
        (
            "svd_m2l_cplx",
            taylor_kernels.taylor_svd_m2l_complex_csr_schedule("gpu", 64, 1),
            spec_f64,
        ),
        (
            "list34_csr",
            taylor_kernels.taylor_list34_csr_schedule("gpu", 64, 1),
            spec_f64,
        ),
        (
            "gather_w",
            taylor_kernels.taylor_gather_box_weights_schedule("gpu", 32, 1),
            {"T_val": np.float64, "T_out": np.float64},
        ),
        (
            "scatter_p",
            taylor_kernels.taylor_scatter_box_pot_schedule("gpu", 32, 1),
            {"T_val": np.float64, "T_out": np.float64},
        ),
    ]
    for name, sched, spec_kw in gpu_schedules:
        rep = assert_perf_budget(
            sched.specialize(**spec_kw),
            device="generic_gpu",
            max_local_bytes=0,
            max_barriers=0,
            max_strided_reads=0,
            max_strided_writes=0,
            allow_warnings=False,
        )
        assert not rep.warnings, f"{name} GPU warnings: {rep.warnings}"


# ---------------------------------------------------------------------------
# 3. Consolidated End-to-End 3D Volume FMM Tests (Uniform, Adaptive, Near-Field)
# ---------------------------------------------------------------------------


def _build_3d_tree_and_samples(
    queue: cl.CommandQueue,
    *,
    q_order: int = 4,
    level: int = 3,
    adaptive: bool = False,
):
    """Build a 3D volume mesh, native plan, smooth density, and sample masks."""
    actx = PyOpenCLArrayContext(queue)
    mesh = MeshGen3D(q_order, level, a=-1.0, b=1.0, queue=queue)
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
        [to_host(queue, tree.targets[d]).astype(np.float64) for d in range(3)],
        axis=1,
    )
    src_t = np.stack(
        [to_host(queue, tree.sources[d]).astype(np.float64) for d in range(3)],
        axis=1,
    )
    pts_u = np.asarray(q_pts_h, dtype=np.float64)
    if pts_u.shape[0] == 3 and pts_u.shape[1] != 3:
        pts_u = pts_u.T
    f_user = (
        np.sin(2.1 * pts_u[:, 0]) * np.cos(1.7 * pts_u[:, 1]) + 0.3 * pts_u[:, 2]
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
        sample_tree_idx.append(int(t_starts[lf]) + 5)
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


def test_wave11_uniform_3d_all_kernels_and_precisions() -> None:
    """Verify uniform 3D FMM across Laplace, Yukawa, Helmholtz, Biharm, Stokes."""
    _, queue = _cl_ctx_queue()
    plan, fw_user, f_user, sample_user_idx, exact_far_field = (
        _build_3d_tree_and_samples(queue, q_order=4, level=3, adaptive=False)
    )

    # 1. Laplace convergence ladder (fp16_mixed/fp32/fp64) + CGR99 merge-shift parity
    ref_lap = exact_far_field(sk.LaplaceKernel(3), {})
    pot_direct_9: np.ndarray | None = None
    pot_merge_9: np.ndarray | None = None
    for tol, prec, dt, merge in (
        (1e-2, "fp16_mixed", np.float32, True),
        (1e-5, "fp32", np.float32, True),
        (1e-9, "fp64", np.float64, False),
        (1e-9, "fp64", np.float64, True),
    ):
        solver = make_taylor_m2l_solver(
            queue,
            plan,
            quad_order=4,
            kernel=sk.LaplaceKernel(3),
            tol=tol,
            m2l_mode="monomial_exp",
            precision=prec,
            use_merge_shift=merge,
            pde_conforming=False,
        )
        assert isinstance(solver, TaylorM2LFarFieldEngine)
        pot = to_host(
            queue,
            solver.solve(fw_user.astype(dt), f_user.astype(dt), exclude_list1=True),
        )
        err = _rel_l2(pot[sample_user_idx], ref_lap)
        assert err < tol, f"Laplace {prec} merge={merge}: err={err:.3e} >= {tol}"
        if tol == 1e-9 and not merge:
            pot_direct_9 = pot
        if tol == 1e-9 and merge:
            pot_merge_9 = pot

    assert pot_direct_9 is not None and pot_merge_9 is not None
    assert _rel_l2(pot_merge_9, pot_direct_9) < 1e-13

    # 2. Universal multi-kernel matrix (Yukawa, Helmholtz, Biharmonic, Stokeslet)
    for kern, ekw, mode, tol in (
        (sk.LaplaceKernel(3), {}, "svd", 1e-6),
        (sk.YukawaKernel(3), {"lam": 2.0}, "monomial_exp", 1e-6),
        (sk.HelmholtzKernel(3), {"k": 2.0}, "svd", 1e-6),
        (sk.HelmholtzKernel(3), {"k": 4.0}, "svd", 1e-6),
        (sk.BiharmonicKernel(3), {}, "monomial_exp", 1e-6),
        (sk.BiharmonicKernel(3), {}, "svd", 1e-6),
        (sk.StokesletComponentKernel(3, 0, 1), {"mu": 1.5}, "svd", 1e-6),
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
        assert err < tol, f"{kern} ({mode}): err={err:.3e} >= {tol}"


def test_wave11_adaptive_2to1_and_pde_conforming_coupling(tmp_path: Path) -> None:
    """Verify adaptive 2:1 List-3/List-4 and Wave-9d pde_conforming=True coupling."""
    _, queue = _cl_ctx_queue()
    plan, fw_user, f_user, sample_user_idx, exact_far_field = (
        _build_3d_tree_and_samples(queue, q_order=4, level=2, adaptive=True)
    )

    # Confirm List-3 and List-4 are non-empty on this adaptive tree
    l3_t, _ = plan.traversal_plan.query_list3_pairs(queue=None)
    l4_t, _ = plan.traversal_plan.query_list4_pairs(queue=None)
    assert l3_t.size > 0 and l4_t.size > 0

    # 1. Adaptive 2:1 far-field accuracy across Laplace, Helmholtz k=4, Biharmonic
    for kern, ekw, mode, tol in (
        (sk.LaplaceKernel(3), {}, "monomial_exp", 1e-6),
        (sk.HelmholtzKernel(3), {"k": 4.0}, "svd", 1e-6),
        (sk.BiharmonicKernel(3), {}, "monomial_exp", 1e-6),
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
        assert err_coarse < tol, f"Adap {kern} List-3 err={err_coarse:.3e}"
        assert err_fine < tol, f"Adap {kern} List-4 err={err_fine:.3e}"

    # 2. Full volume FMM with Wave-9d B_3 orbit-resident pde_conforming=True vs sumpy
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_w11_laplace.sqlite"),
        root_extent=2.0,
        dtype=np.float64,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=6,
        radial_quad_order=12,
    )
    tbl, _ = tm.get_table(3, "Laplace", q_order=4, queue=queue, build_config=cfg)
    fw_d = cla.to_device(queue, fw_user)
    f_d = cla.to_device(queue, f_user)

    solver_pde = TaylorM2LFarFieldEngine(
        queue,
        plan,
        quad_order=4,
        kernel=sk.LaplaceKernel(3),
        near_field_table=tbl,
        config=TaylorM2LConfig(
            tol=1e-6,
            m2l_mode="monomial_exp",
            pde_conforming=True,
            list4_upsampling=1.0,
        ),
    )
    sumpy_wr = make_volume_fmm_wrangler(
        queue,
        plan,
        sk.LaplaceKernel(3),
        tbl,
        quad_order=4,
        fmm_order=10,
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
    assert _rel_l2(pot_taylor, pot_sumpy) < 2e-5


# ---------------------------------------------------------------------------
# 4. Wave-11b Tests: Goertzel-Clenshaw, Horner Radial, & Device-CSR List-4
# ---------------------------------------------------------------------------


def test_wave11b_goertzel_clenshaw_and_horner_accuracy() -> None:
    """Verify Goertzel-Clenshaw azimuthal and Horner radial kernels to < 1e-14."""
    from volumential.fmm.taylor_m2l.plans import upload_monomial_level_ops

    _, queue = _cl_ctx_queue()
    rng = np.random.default_rng(1102)
    p = 18
    dt = np.dtype(np.float64)
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))

    cache: dict[tuple[Any, ...], Any] = {}
    mdev = upload_monomial_level_ops(queue, p, "laplace", 1.0, 0.0, 1e-9, dt, cache)
    ops = mdev.ops
    rule = ops.rule
    n_b = 4
    n_lam = rule.n_lam
    n_m = ops.n_m
    n_ch_p = 2 * n_m
    n_rad = ops.n_rad_slots
    n_exp = rule.mode_counts_by_axis[0]

    # 1. T2E azimuthal Goertzel-Clenshaw vs direct trig reference (< 1e-14)
    c_ring_h = rng.standard_normal((n_b, n_lam, 2, n_m))
    c_ring_h[:, :, 1, 0] = 0.0
    c_ring_d = cla.to_device(queue, np.ascontiguousarray(c_ring_h))
    w_re_d = cla.empty(queue, (n_b, n_exp), dtype=dt)
    w_im_d = cla.empty(queue, (n_b, n_exp), dtype=dt)
    ev = taylor_kernels.launch_2d(
        taylor_kernels.taylor_t2e_azimuthal_rec_schedule,
        queue,
        "auto",
        n_exp,
        n_b,
        spec_3,
        {
            "c_ring": c_ring_d,
            "ring_of_mode": mdev.ring_of_mode_dev[0],
            "cos_phi": mdev.cos_phi_dev[0],
            "sin_phi": mdev.sin_phi_dev[0],
            "c2_mode": mdev.c2_mode_dev[0],
            "s2_mode": mdev.s2_mode_dev[0],
            "sgn2_mode": mdev.sgn2_mode_dev[0],
            "coef2_mode": mdev.coef2_mode_dev[0],
            "even_m_rev": mdev.even_m_rev_dev,
            "odd_m_rev": mdev.odd_m_rev_dev,
            "zero_m": mdev.zero_m_dev,
            "w_re": w_re_d,
            "w_im": w_im_d,
        },
    )
    ev.wait()
    phi = rule.phi_mode_by_axis[0]
    j_of_mu = rule.ring_of_mode_by_axis[0]
    ref_re = np.zeros((n_b, n_exp), dtype=dt)
    ref_im = np.zeros((n_b, n_exp), dtype=dt)
    for m in range(0, p + 1, 2):
        ref_re += (
            c_ring_h[:, j_of_mu, 0, m] * np.cos(m * phi)[None, :]
            + c_ring_h[:, j_of_mu, 1, m] * np.sin(m * phi)[None, :]
        )
    for m in range(1, p + 1, 2):
        ref_im += (
            c_ring_h[:, j_of_mu, 0, m] * np.cos(m * phi)[None, :]
            + c_ring_h[:, j_of_mu, 1, m] * np.sin(m * phi)[None, :]
        )
    assert _rel_l2(to_host(queue, w_re_d), ref_re) < 1e-14
    assert _rel_l2(to_host(queue, w_im_d), ref_im) < 1e-14

    # 2. E2T azimuthal Reinsch Goertzel-Clenshaw vs direct trig reference (< 1e-14)
    v_re_h = rng.standard_normal((n_b, n_exp))
    v_im_h = rng.standard_normal((n_b, n_exp))
    v_re_d = cla.to_device(queue, v_re_h)
    v_im_d = cla.to_device(queue, v_im_h)
    n_jm = n_lam * n_m
    d_out_d = cla.empty(queue, (n_b, 2, n_jm), dtype=dt)
    ev = taylor_kernels.launch_2d(
        taylor_kernels.taylor_e2t_azimuthal_rec_schedule,
        queue,
        "auto",
        n_jm,
        n_b,
        spec_3,
        {
            "v_re": v_re_d,
            "v_im": v_im_d,
            "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[0],
            "ring_valid": mdev.ring_valid_dev[0],
            "jm_ring": mdev.jm_ring_dev,
            "jm_is_odd": mdev.jm_is_odd_dev,
            "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[0],
            "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[0],
            "cos_out_scale": mdev.e2t_cos_out_scale_dev[0],
            "sin_out_scale": mdev.e2t_sin_out_scale_dev[0],
            "d_out": d_out_d,
        },
    )
    ev.wait()
    got_d = to_host(queue, d_out_d).reshape((n_b, 2, n_lam, n_m))
    ref_d = np.zeros((n_b, 2, n_lam, n_m), dtype=dt)
    starts = rule.ring_starts_by_axis[0]
    h_arr = rule.ring_counts_by_axis[0]
    for j in range(n_lam):
        s0, s1 = int(starts[j]), int(starts[j + 1])
        w_sc = float(rule.rad_weights[j]) / float(h_arr[j])
        phi_j = phi[s0:s1]
        for m in range(n_m):
            src_v = v_im_h[:, s0:s1] if (m & 1) else v_re_h[:, s0:s1]
            ref_d[:, 0, j, m] = w_sc * (src_v @ np.cos(m * phi_j))
            ref_d[:, 1, j, m] = w_sc * (src_v @ np.sin(m * phi_j))
    assert _rel_l2(got_d, ref_d) < 1e-14

    # 3. T2E & E2T Horner radial kernels (2nd-order) vs direct lam^d reference
    f_buf_h = np.zeros((n_b, 2, n_rad, n_ch_p), dtype=dt)
    for k in range(n_rad):
        r = n_rad - 1 - k
        for c in range(n_ch_p):
            m = c % n_m
            if m + 2 * r <= p:
                f_buf_h[:, :, k, c] = rng.standard_normal((n_b, 2)) * (
                    0.1 ** (m + 2 * r)
                )
    c_pos_d = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt)
    c_neg_d = cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt)
    ev = taylor_kernels.launch_2d(
        taylor_kernels.taylor_t2e_radial_horner_schedule,
        queue,
        "auto",
        n_ch_p,
        n_b,
        spec_3,
        {
            "f_buf": cla.to_device(queue, f_buf_h),
            "lam_pows": mdev.lam_pows_dev,
            "s_rho": mdev.s_rho_dev,
            "ch_bits_lsb": mdev.ch_bits_lsb_dev,
            "c_pos": c_pos_d,
            "c_neg": c_neg_d,
        },
    )
    ev.wait()
    ref_cpos = np.zeros((n_b, n_lam, n_ch_p), dtype=dt)
    ref_cneg = np.zeros((n_b, n_lam, n_ch_p), dtype=dt)
    for c in range(n_ch_p):
        m = c % n_m
        ev_sum = np.zeros((n_b, n_lam), dtype=dt)
        od_sum = np.zeros((n_b, n_lam), dtype=dt)
        for k in range(n_rad):
            r = n_rad - 1 - k
            if m + 2 * r <= p:
                lp = ops.lam_rho ** (m + 2 * r)
                ev_sum += f_buf_h[:, 0, k, c : c + 1] * lp[None, :]
                od_sum += f_buf_h[:, 1, k, c : c + 1] * lp[None, :]
        od_sum *= ops.s_rho[None, :]
        ref_cpos[:, :, c] = ev_sum + od_sum
        ref_cneg[:, :, c] = ev_sum - od_sum
    assert _rel_l2(to_host(queue, c_pos_d), ref_cpos) < 1e-14
    assert _rel_l2(to_host(queue, c_neg_d), ref_cneg) < 1e-14

    d_pos_h = rng.standard_normal((n_b, 2, n_lam, n_m)) * 1e-6
    d_neg_h = rng.standard_normal((n_b, 2, n_lam, n_m)) * 1e-6
    f_loc_d = cla.empty(queue, (n_b, 2, n_rad, 2, n_m), dtype=dt)
    ev = taylor_kernels.launch_2d(
        taylor_kernels.taylor_e2t_radial_horner_schedule,
        queue,
        "auto",
        n_m,
        n_b,
        spec_3,
        {
            "d_pos": cla.to_device(queue, np.ascontiguousarray(d_pos_h)),
            "d_neg": cla.to_device(queue, np.ascontiguousarray(d_neg_h)),
            "lam_pows": mdev.lam_pows_dev,
            "s_rho": mdev.s_rho_dev,
            "m_bits_lsb": mdev.m_bits_lsb_dev,
            "r_valid_m": mdev.r_valid_m_dev,
            "f_loc": f_loc_d,
        },
    )
    ev.wait()
    ref_floc = np.zeros((n_b, 2, n_rad, 2, n_m), dtype=dt)
    for k in range(n_rad):
        r = n_rad - 1 - k
        for cs in range(2):
            for m in range(n_m):
                if m + 2 * r <= p:
                    lp = ops.lam_rho ** (m + 2 * r)
                    ref_floc[:, 0, k, cs, m] = (
                        d_pos_h[:, cs, :, m] + d_neg_h[:, cs, :, m]
                    ) @ lp
                    ref_floc[:, 1, k, cs, m] = (
                        d_neg_h[:, cs, :, m] - d_pos_h[:, cs, :, m]
                    ) @ (lp * ops.s_rho)
    assert _rel_l2(to_host(queue, f_loc_d), ref_floc) < 1e-14


def test_wave11b_cached_device_csr_list4_parity_and_zero_host_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cached device-CSR List-4 adaptive parity (< 1e-12) and zero host
    loop on warm solves."""
    import volumential.fmm.taylor_m2l.engine as eng_mod

    _, queue = _cl_ctx_queue()
    plan, fw_user, f_user, sample_user_idx, exact_far_field = (
        _build_3d_tree_and_samples(queue, q_order=4, level=2, adaptive=True)
    )
    ref_lap = exact_far_field(sk.LaplaceKernel(3), {})

    solver = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=4,
        kernel=sk.LaplaceKernel(3),
        tol=1e-9,
        m2l_mode="monomial_exp",
        precision="fp64",
        pde_conforming=False,
        list4_upsampling=1.0,
    )
    # Cold call builds and caches List-4 device-CSR plan
    fw_dev = cla.to_device(queue, fw_user)
    f_dev = cla.to_device(queue, f_user)
    pot1 = to_host(queue, solver.solve(fw_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot1[sample_user_idx[4:]], ref_lap[4:]) < 1e-9
    assert len(solver._list4_plan_cache) == 1

    # Warm call must NOT rebuild List-4 plan or copy src_weights to host!
    def _forbid_rebuild(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("List-4 plan must be reused from cache on warm solve")

    monkeypatch.setattr(solver, "_build_list4_device_plan", _forbid_rebuild)

    # Directly verify warm form_locals makes zero to_host calls
    trav = solver.traversal
    sw_tree = solver.reorder_sources(fw_dev)
    to_host_calls = 0
    orig_to_host = eng_mod.to_host

    def _counting_to_host(*args: Any, **kwargs: Any) -> Any:
        nonlocal to_host_calls
        to_host_calls += 1
        return orig_to_host(*args, **kwargs)

    monkeypatch.setattr(eng_mod, "to_host", _counting_to_host)
    loc_warm, _ = solver.form_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_bigger_starts,
        trav.from_sep_bigger_lists,
        (sw_tree,),
    )
    queue.finish()
    assert to_host_calls == 0, (
        f"warm form_locals triggered {to_host_calls} host transfers!"
    )
    monkeypatch.setattr(eng_mod, "to_host", orig_to_host)

    # Full warm solve must match cold solve to < 1e-12 (exact bit/fp64 parity)
    pot2 = to_host(queue, solver.solve(fw_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot2, pot1) < 1e-12
    assert loc_warm is not None

    # Also verify upsampled List-4 (list4_upsampling=1.5) cold vs warm parity < 1e-12
    solver_up = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=4,
        kernel=sk.LaplaceKernel(3),
        tol=1e-9,
        m2l_mode="monomial_exp",
        precision="fp64",
        pde_conforming=False,
        list4_upsampling=1.5,
    )
    pot_up1 = to_host(queue, solver_up.solve(fw_dev, f_dev, exclude_list1=True))
    monkeypatch.setattr(solver_up, "_build_list4_device_plan", _forbid_rebuild)
    pot_up2 = to_host(queue, solver_up.solve(fw_dev, f_dev, exclude_list1=True))
    assert _rel_l2(pot_up2, pot_up1) < 1e-12
    assert _rel_l2(pot_up1[sample_user_idx[4:]], ref_lap[4:]) < 1e-5
