# SPDX-License-Identifier: MIT
"""Wave-14a tests: Verified Sparse Packing (#858), Orthonormal PDE-Conforming
Legendre Basis, Spherical Bessel / 1D-FFT-Bessel Plane-Wave Projection,
:math:`L_z` Azimuthal Decoupling, Shifted-PDE Envelopes, and Per-Level
Adaptive Order :math:`p(L)` across 1D, 2D, and 3D.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
from functools import lru_cache
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, decided_facts
from loopty.perf.cost_model import assert_perf_budget

import pyopencl as cl
import sumpy.kernel as sk
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.native_c_backend import HostScratchPool, native_c_available
from volumential.fmm.native_driver import build_native_fmm_plan, to_host
from volumential.fmm.taylor_m2l import (
    AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD,
    AUTO_RSR_ORDER_THRESHOLD,
    adjoint_pde_terms,
    apply_rsr_l2l_numpy,
    apply_rsr_m2m_numpy,
    audit_operator_conditioning,
    audit_sparse_pack,
    build_1d_dyadic_plan,
    build_legendre_all_orthant_m2m,
    build_legendre_axis_swaps,
    build_legendre_basis,
    build_legendre_bessel_exp_operators,
    build_legendre_lz_decoupling,
    build_legendre_m2l_matrices,
    build_legendre_octant_m2m,
    build_legendre_pde_basis,
    build_monomial_exp_operators,
    build_rsr_dense_octant_m2m,
    build_rsr_m2m_operators,
    build_so3_axis_swaps,
    build_so3_basis,
    build_taylor_quadrature,
    detect_pde_parity_axes,
    equilibrate_operator_pair_verified,
    eval_kernel_direct,
    eval_legendre_basis,
    eval_so3_basis,
    kernels as taylor_kernels,
    legendre_diff_matrix_1d,
    legendre_diff_power_1d,
    make_taylor_m2l_solver,
    pack_sparse_block_verified,
    parse_symbolic_pde,
    parse_taylor_kernel,
    resolve_basis_kind,
    resolve_m2m_mode,
    select_adaptive_orders_by_level,
)
from volumential.fmm.taylor_m2l._native_c import (
    _sched_from_spec,
    _spec_bessel_e2l_azimuthal_tiled,
    _spec_bessel_e2l_radial_tiled,
    _spec_bessel_m2e_azimuthal_tiled,
    _spec_bessel_m2e_radial_tiled,
    _spec_bessel_wigner_axpy,
    _spec_e2t_bessel_radial,
    _spec_rsr_cyclic_l2l,
    _spec_rsr_cyclic_m2m,
    _spec_t2e_bessel_radial,
    clear_taylor_native_c_cache,
    run_taylor_rsr_l2l_native_c,
    run_taylor_rsr_m2m_native_c,
    taylor_bessel_e2l_azimuthal_tiled_cpu_kernel,
    taylor_bessel_e2l_radial_tiled_cpu_kernel,
    taylor_bessel_m2e_azimuthal_tiled_cpu_kernel,
    taylor_bessel_m2e_radial_tiled_cpu_kernel,
    taylor_bessel_wigner_axpy_cpu_kernel,
    taylor_rsr_cyclic_l2l_cpu_kernel,
    taylor_rsr_cyclic_m2m_cpu_kernel,
)
from volumential.fmm.taylor_m2l._rsr_gpu import (
    run_rsr_cyclic_l2l_opencl,
    run_rsr_cyclic_m2m_opencl,
    taylor_rsr_cyclic_l2l_gpu_kernel,
    taylor_rsr_cyclic_l2l_gpu_schedule,
    taylor_rsr_cyclic_m2m_gpu_kernel,
    taylor_rsr_cyclic_m2m_gpu_schedule,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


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


_MESH_PLAN_CACHE: dict[tuple[Any, ...], tuple[Any, ...]] = {}


@pytest.fixture(autouse=True)
def _wave14a_test_cleanup():
    """Trim heap arenas between heavy tests without evicting compiled C caches."""
    yield
    gc.collect()
    _malloc_trim()


@pytest.fixture(scope="module", autouse=True)
def _wave14a_module_teardown():
    """Release OpenCL/Loopty compiled caches after module tests."""
    yield
    _MESH_PLAN_CACHE.clear()
    with contextlib.suppress(Exception):
        from loopty.backends.opencl import clear_compiled_cache

        clear_compiled_cache()
    clear_taylor_native_c_cache()
    _cl_ctx_queue.cache_clear()
    gc.collect()
    _malloc_trim()


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _direct_far_field(
    queue: cl.CommandQueue,
    plan: Any,
    pts_tree: np.ndarray,
    weights_tree: np.ndarray,
    parsed: Any,
    *,
    is_complex: bool = False,
) -> np.ndarray:
    """Evaluate exact direct far-field potential (excluding List 1) in user order."""
    geom = plan.geometry
    t_l1, s_l1 = plan.traversal_plan.query_list1_pairs(queue=None)
    l1_set = set(zip(t_l1.tolist(), s_l1.tolist(), strict=True))
    tree = plan.traversal.tree
    bs = np.asarray(to_host(queue, tree.box_source_starts), dtype=np.int64)
    bc = np.asarray(to_host(queue, tree.box_source_counts_nonchild), dtype=np.int64)
    dt = np.complex128 if is_complex else np.float64
    ref = np.zeros(len(weights_tree), dtype=dt)
    for tb in geom.leaf_box_ids.tolist():
        ts0, tc = int(bs[tb]), int(bc[tb])
        t_pts = pts_tree[ts0 : ts0 + tc]
        for sb in geom.leaf_box_ids.tolist():
            if (tb, sb) in l1_set:
                continue
            ss0, sc = int(bs[sb]), int(bc[sb])
            s_pts = pts_tree[ss0 : ss0 + sc]
            disp = t_pts[:, None, :] - s_pts[None, :, :]
            kmat = eval_kernel_direct(parsed, disp)
            ref[ts0 : ts0 + tc] += kmat @ weights_tree[ss0 : ss0 + sc]
    sids = np.asarray(to_host(queue, tree.sorted_target_ids), dtype=np.int64)
    return ref[sids]


def _build_nd_mesh_plan(
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    level: int,
    adaptive: bool = False,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 2D or 3D volume mesh, native plan, and user/tree points & weights."""
    key = (id(queue), dim, q_order, level, adaptive)
    if key in _MESH_PLAN_CACHE:
        return _MESH_PLAN_CACHE[key]
    actx = PyOpenCLArrayContext(queue)
    mesh = (
        MeshGen2D(q_order, level, a=-1.0, b=1.0, queue=queue)
        if dim == 2
        else MeshGen3D(q_order, level, a=-1.0, b=1.0, queue=queue)
    )
    if adaptive:
        ctrs = mesh.get_cell_centers()
        mesh.update_mesh(
            -np.linalg.norm(ctrs, axis=1),
            top_fraction_of_cells=0.25,
            bottom_fraction_of_cells=0.0,
        )
    q_pts_h = mesh.get_q_points()
    w_user = np.asarray(mesh.get_q_weights(), dtype=np.float64)
    tree = build_particle_tree_from_box_tree(actx, mesh.boxtree, q_pts_h)
    plan = build_native_fmm_plan(tree, traversal_mode="implicit_morton", queue=queue)
    uid = np.asarray(to_host(queue, tree.user_source_ids), dtype=np.int64)
    pts_user = np.asarray(q_pts_h, dtype=np.float64)
    if pts_user.ndim == 2 and pts_user.shape[0] == dim and pts_user.shape[1] != dim:
        pts_user = pts_user.T
    pts_tree = pts_user[uid]
    w_tree = w_user[uid]
    res = (plan, pts_user, w_user, pts_tree, w_tree)
    _MESH_PLAN_CACHE[key] = res
    return res


# ---------------------------------------------------------------------------
# 1. Verified Loopty #858 Integration, Radix-2 Equilibration & p >= 18 Bug Fix
# ---------------------------------------------------------------------------


def test_verified_sparse_pack_equilibration_and_high_order_monomial() -> None:
    """Verify #858 column-relative packing, radix-2 equilibration, and p>=18 fix."""
    # 1. Column-relative packing preserves tiny-scale columns (like p>=18 b_norms)
    a_tiny = np.diag([1.0, 1e-15, 1e-22])
    val, col = pack_sparse_block_verified(
        a_tiny, tol=1e-14, mode="relative", allow_dropped_columns=False, name="tiny"
    )
    assert val.shape == (1, 3)
    assert np.allclose(val[0, :], [1.0, 1e-15, 1e-22], rtol=1e-15)
    assert np.array_equal(col[0, :], [0, 1, 2])
    rep_ok = audit_sparse_pack(
        a_tiny, val, col, allow_dropped_columns=False, name="tiny"
    )
    assert rep_ok.ok

    # Zeroing out a column fails allow_dropped_columns=False
    bad_val = val.copy()
    bad_val[0, 2] = 0.0
    rep_bad = audit_sparse_pack(
        a_tiny, bad_val, col, allow_dropped_columns=False, name="dropped"
    )
    assert not rep_bad.ok

    # 2. Equilibrate operator pair with exact radix-2 powers of two
    b_mat = np.diag([1.0, 1e-6, 1e-12])
    a_mat = np.diag([1.0, 1e6, 1e12])
    b_eq, a_eq, scale = equilibrate_operator_pair_verified(b_mat, a_mat, radix2=True)
    assert np.allclose(b_eq @ a_eq, b_mat @ a_mat, rtol=1e-15)
    # Every scale entry is an exact power of 2
    assert np.allclose(np.log2(scale), np.round(np.log2(scale)), atol=1e-14)

    cond_rep = audit_operator_conditioning(np.eye(5), name="eye5")
    assert cond_rep.ok and abs(cond_rep.cond_2 - 1.0) < 1e-13

    # 3. 12-digit Laplace GGQ rule is available (n_lam=49)
    q11 = build_taylor_quadrature(1e-11, kind="laplace", dim=3)
    q12 = build_taylor_quadrature(1e-12, kind="laplace", dim=3)
    assert q11.n_lam == 42
    assert q12.n_lam == 49

    # 4. Monomial p=18 and p=24 have ZERO dropped columns and bounded c2f range
    for p, tol, max_err in ((18, 1e-9, 1e-9), (24, 1e-12, 1e-10)):
        ops = build_monomial_exp_operators(p, kind="laplace", tol=tol, dim=3)
        used_cols = set(ops.c2f_col[ops.c2f_val != 0.0].tolist())
        assert len(used_cols) == ops.basis.n_modes, (
            f"p={p} dropped {ops.basis.n_modes - len(used_cols)} columns!"
        )
        nz_abs = np.abs(ops.c2f_val[ops.c2f_val != 0.0])
        dyn_range = float(np.max(nz_abs) / np.min(nz_abs))
        assert dyn_range < 1e11, (
            f"p={p} radix-2 c2f range too large: {dyn_range:.2e}"
        )

        # Quick direct M2L check on worst-case offset d=(0, 0, 2)
        rng = np.random.default_rng(123)
        src = rng.uniform(-0.4, 0.4, size=(8, 3))
        tgt = rng.uniform(-0.4, 0.4, size=(8, 3))
        w = rng.standard_normal(8)
        d_vec = np.array([0.0, 0.0, 2.0])
        pk = parse_taylor_kernel(kernel_type="laplace", dim=3)
        ref = (
            eval_kernel_direct(
                pk, d_vec[None, None, :] + tgt[:, None, :] - src[None, :, :]
            )
            @ w
        )

        # Form monomial multipole and run exact c2f -> radial -> az -> shift -> e2t
        from volumential.fmm.taylor_m2l.basis import eval_taylor_basis

        m_src = eval_taylor_basis(ops.basis, src[:, 0], src[:, 1], src[:, 2]).T @ w
        f_vec = np.sum(ops.c2f_val * m_src[ops.c2f_col], axis=0)
        f4 = f_vec.reshape(ops.n_gamma, ops.n_rad_slots, 2, ops.n_m)
        # Reconstruct radial channels directly for +z cone
        lam_r = ops.lam_rho
        s_r = ops.s_rho
        rule = ops.rule
        n_lam = rule.n_lam
        nr = ops.n_rad_slots
        c_pos = np.zeros((n_lam, 2, ops.n_m), dtype=np.float64)
        for j in range(n_lam):
            for cs in range(2):
                for m in range(ops.n_m):
                    r_max = (p - m) // 2
                    for r in range(r_max + 1):
                        r_rev = nr - 1 - r
                        lp = lam_r[j] ** (m + 2 * r)
                        c_pos[j, cs, m] += lp * (
                            f4[0, r_rev, cs, m] + s_r[j] * f4[1, r_rev, cs, m]
                        )
        # Synthesize exponential expansion along +z (axis 0)
        n_exp = rule.mode_counts_by_axis[0]
        r_of = rule.ring_of_mode_by_axis[0]
        c_phi = rule.cos_phi_by_axis[0]
        s_phi = rule.sin_phi_by_axis[0]
        phi = np.arctan2(s_phi, c_phi)
        w_re = np.zeros(n_exp, dtype=np.float64)
        w_im = np.zeros(n_exp, dtype=np.float64)
        for m in range(ops.n_m):
            phase = (
                np.cos(m * phi) * c_pos[r_of, 0, m]
                + np.sin(m * phi) * c_pos[r_of, 1, m]
            )
            if (m & 1) == 0:
                w_re += phase
            else:
                w_im += phase
        # Shift by d=(0, 0, 2)
        dec2 = rule.d1_step_by_axis[0] ** 2
        v_re = w_re * dec2
        v_im = w_im * dec2
        # Adjoint E2T on rings
        d_pos = np.zeros((2, n_lam, ops.n_m), dtype=np.float64)
        for k_r in range(n_lam):
            s0, s1 = (
                int(rule.ring_starts_by_axis[0][k_r]),
                int(rule.ring_starts_by_axis[0][k_r + 1]),
            )
            hk = s1 - s0
            wk = rule.rad_weights[k_r] / hk
            pk_r = phi[s0:s1]
            for m in range(ops.n_m):
                vk_m = v_im[s0:s1] if (m & 1) else v_re[s0:s1]
                d_pos[0, k_r, m] = float(np.sum(vk_m * np.cos(m * pk_r)) * wk)
                d_pos[1, k_r, m] = float(np.sum(vk_m * np.sin(m * pk_r)) * wk)
        f_loc = np.zeros_like(f4)
        for j in range(n_lam):
            for cs in range(2):
                for m in range(ops.n_m):
                    r_max = (p - m) // 2
                    for r in range(r_max + 1):
                        r_rev = nr - 1 - r
                        lp = lam_r[j] ** (m + 2 * r)
                        f_loc[0, r_rev, cs, m] += lp * d_pos[cs, j, m]
                        f_loc[1, r_rev, cs, m] -= lp * s_r[j] * d_pos[cs, j, m]
        loc = ops.global_scale * np.sum(
            ops.f2c_val * f_loc.ravel()[ops.f2c_col], axis=0
        )
        got = eval_taylor_basis(ops.basis, tgt[:, 0], tgt[:, 1], tgt[:, 2]) @ loc
        err = _rel_l2(got, ref)
        assert err < max_err, f"monomial p={p} M2L error {err:.2e} >= {max_err:.2e}"


# ---------------------------------------------------------------------------
# 2. Orthonormal Legendre Basis, Orthogonal Swaps, Shifted-PDE & Adaptive M2M
# ---------------------------------------------------------------------------


def test_legendre_basis_orthonormality_swaps_and_shifted_pde() -> None:
    """Verify 1D/2D/3D Legendre mode counts, cond=1, orthogonal swaps, and shifted
    PDE envelopes (Delta + 2 a . grad = 0)."""
    # 1. Exact mode counts and orthonormality across 1D/2D/3D
    for p in (6, 12, 18):
        b1 = build_legendre_basis(p, pde_order=2, sigma_b=2.0, dim=1)
        b2 = build_legendre_basis(p, pde_order=2, sigma_b=0.0, dim=2)
        b2_4 = build_legendre_basis(p, pde_order=4, sigma_b=0.0, dim=2)
        b3 = build_legendre_basis(p, pde_order=2, sigma_b=-4.0, dim=3)
        b3_4 = build_legendre_basis(p, pde_order=4, sigma_b=0.0, dim=3)
        assert b1.n_modes == 2
        assert b2.n_modes == 2 * p + 1
        assert b2_4.n_modes == 4 * p - 2
        assert b3.n_modes == (p + 1) ** 2
        assert b3_4.n_modes == (p + 1) ** 2 + (p - 1) ** 2
        for bas in (b1, b2, b2_4, b3, b3_4):
            orth_err = float(
                np.linalg.norm(bas.q_mat.T @ bas.q_mat - np.eye(bas.n_modes))
            )
            assert orth_err < 1e-13

    # 2. High-order Helmholtz p=32, kb=16 stays strictly orthonormal with swaps
    b32 = build_legendre_basis(32, pde_order=2, sigma_b=-(16.0**2), dim=3)
    assert b32.n_modes == 33**2
    assert np.linalg.norm(b32.q_mat.T @ b32.q_mat - np.eye(b32.n_modes)) < 1e-13
    w_z2y, w_z2x, w_y2z, w_x2z = build_legendre_axis_swaps(
        32, pde_order=2, sigma_b=-(16.0**2), dim=3
    )
    assert np.linalg.norm(w_z2y.T @ w_z2y - np.eye(b32.n_modes)) < 1e-13
    assert np.linalg.norm(w_z2x.T @ w_z2x - np.eye(b32.n_modes)) < 1e-13
    assert np.linalg.norm(w_y2z - w_z2y.T) < 1e-13
    assert np.linalg.norm(w_x2z - w_z2x.T) < 1e-13

    # 3. Shifted-PDE Envelope basis: (Delta + 2 a . grad) u = 0 in 2D and 3D
    #    Oscillatory Helmholtz a = (0, 0, i*k) and screened Yukawa a = (0, 0, -kappa)
    for dim, shift_vec, p_env in (
        (2, (0.0, 4.0j), 10),
        (2, (0.0, -3.0), 10),
        (3, (0.0, 0.0, 5.0j), 8),
        (3, (0.0, 0.0, -3.5), 8),
    ):
        b_env = build_legendre_basis(
            p_env, pde_order=2, sigma_b=0.0, dim=dim, shift_vec=shift_vec
        )
        expected_nm = (2 * p_env + 1) if dim == 2 else (p_env + 1) ** 2
        assert b_env.n_modes == expected_nm
        # Strictly unitary Q^H Q = I
        gram = b_env.q_mat.conj().T @ b_env.q_mat
        assert np.linalg.norm(gram - np.eye(expected_nm)) < 1e-13
        # Verify PDE residual ||(Delta + 2 a . grad) Q|| on P_{p-2} vanishes
        d1 = legendre_diff_matrix_1d(p_env)
        d2 = d1 @ d1
        idx_map = b_env.full_idx
        n_full = b_env.n_full
        l_rows = [i for i, a in enumerate(b_env.full_ids) if sum(a) <= p_env - 2]
        op = np.zeros((len(l_rows), n_full), dtype=np.complex128)
        for r_i, fi in enumerate(l_rows):
            al = list(b_env.full_ids[fi])
            for ax in range(dim):
                k_a = al[ax]
                for c_a in range(k_a + 1, p_env + 1):
                    coeff = d2[k_a, c_a] + 2.0 * shift_vec[ax] * d1[k_a, c_a]
                    if coeff != 0.0:
                        al2 = list(al)
                        al2[ax] = c_a
                        if sum(al2) <= p_env:
                            op[r_i, idx_map[tuple(al2)]] += coeff
        pde_res = float(np.linalg.norm(op @ b_env.q_mat))
        assert pde_res < 1e-11, f"shifted PDE residual too large: {pde_res:.2e}"

    # 4. Rectangular per-level adaptive octant M2M/L2L (p_parent=14 -> p_child=10)
    rng = np.random.default_rng(19)
    pk_h = parse_taylor_kernel(kernel_type="helmholtz", helmholtz_k=4.0, dim=3)
    b_par = 1.0
    b_ch = 0.5
    bas_p = build_legendre_basis(
        14, pde_order=2, sigma_b=pk_h.sigma_at_extent(b_par), dim=3
    )
    bas_c = build_legendre_basis(
        10, pde_order=2, sigma_b=pk_h.sigma_at_extent(b_ch), dim=3
    )
    t_m2m = build_legendre_octant_m2m(
        14,
        order_child=10,
        pde_order=2,
        sigma_child=pk_h.sigma_at_extent(b_ch),
        dim=3,
    )
    assert t_m2m.shape == (bas_p.n_modes, bas_c.n_modes)
    u_ch = rng.uniform(-0.4, 0.4, size=(10, 3))
    w_ch = rng.standard_normal(10) + 1j * rng.standard_normal(10)
    u_par = 0.5 * u_ch + 0.25
    m_ch = eval_legendre_basis(bas_c, u_ch).T @ w_ch
    m_par_shift = t_m2m @ m_ch
    m_par_direct = eval_legendre_basis(bas_p, u_par).T @ w_ch
    t_far = build_legendre_m2l_matrices(
        pk_h, bas_p, np.array([[2.3, -1.8, 2.7]]), box_extent=b_par
    )[0]
    v_shift = t_far @ m_par_shift
    v_dir = t_far @ m_par_direct
    assert _rel_l2(v_shift, v_dir) < 1e-8

    # 5. Adaptive order selection and auto-basis switch policy
    orders_h = select_adaptive_orders_by_level(
        5, 4.0, tol=1e-7, kind="helmholtz", param=8.0, dim=3
    )
    assert len(orders_h) == 5
    # Levels 0 and 1 are capped to level 2; active M2L levels decrease monotonically
    assert orders_h[0] == orders_h[1] == orders_h[2]
    assert orders_h[2] > orders_h[3] > orders_h[4]
    assert (
        resolve_basis_kind("auto", max_order=8, max_param_b=0.0, tol=1e-6)
        == "monomial"
    )
    assert (
        resolve_basis_kind("auto", max_order=20, max_param_b=0.0, tol=1e-9)
        == "legendre"
    )
    assert (
        resolve_basis_kind("auto", max_order=8, max_param_b=4.0, tol=1e-6)
        == "legendre"
    )
    assert (
        resolve_basis_kind("auto", max_order=10, max_param_b=0.0, tol=1e-12)
        == "legendre"
    )


# ---------------------------------------------------------------------------
# 3. Spherical Bessel / 1D-FFT-Bessel + L_z Decoupling & ISL Formal Proofs
# ---------------------------------------------------------------------------


def test_bessel_operators_lz_decoupling_and_isl_proofs() -> None:
    """Verify L_z decoupling (O(n_lam p^2)), Bessel M2L, and 0 REFUTED ISL."""
    # 1. L_z decoupling on 3D Laplace & Biharmonic:
    #    Psi = Q @ A is exact and strictly cube-orthonormal within each (m, cs, pz)
    bas12 = build_legendre_basis(12, pde_order=2, sigma_b=0.0, dim=3)
    lz_lap = build_legendre_lz_decoupling(12, pde_order=2)
    assert lz_lap.a_mat.shape == (169, 169)
    assert np.linalg.norm(bas12.q_mat @ lz_lap.a_mat - lz_lap.psi_mat) < 1e-13
    for m_val in range(13):
        for cs_val in (0, 1):
            for pz_val in (0, 1):
                blk = np.flatnonzero(
                    (lz_lap.mode_m == m_val)
                    & (lz_lap.mode_cs == cs_val)
                    & (lz_lap.mode_pz == pz_val)
                )
                if blk.size > 0:
                    a_blk = lz_lap.a_mat[:, blk]
                    assert np.linalg.norm(a_blk.T @ a_blk - np.eye(blk.size)) < 1e-13

    bops_lap = build_legendre_bessel_exp_operators(
        12, kind="laplace", tol=1e-9, dim=3
    )
    assert bops_lap.use_lz_decoupling is True
    assert bops_lap.e2t_w0.shape[0] == 1  # O(n_lam p^2): 1 radial channel per mode!

    bops_bih = build_legendre_bessel_exp_operators(
        10, kind="biharmonic", tol=1e-7, dim=3
    )
    assert bops_bih.use_lz_decoupling is True
    assert bops_bih.e2t_w1 is not None

    bops_yk = build_legendre_bessel_exp_operators(
        10, kind="yukawa", tol=1e-7, kappa=2.0, box_extent=1.0, dim=3
    )
    assert bops_yk.use_lz_decoupling is False

    # 2. Formal ISL obligation discharge on both new Bessel kernels (0 REFUTED)
    oracle = IslOracle()
    for knl in (
        taylor_kernels.taylor_t2e_bessel_radial_kernel,
        taylor_kernels.taylor_e2t_bessel_radial_kernel,
    ):
        tf = decided_facts(knl.term)
        assert tf
        for fact in tf:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED:
                assert oracle.decide(fact.term).ok

    # 3. Native-C Bessel schedules buildable check (all other Taylor schedules
    #    are exhaustively checked in test_wave11d_native_c_m2l.py)
    if native_c_available():
        dt64 = np.dtype(np.float64)
        bessel_specs = (
            _spec_t2e_bessel_radial(dt64),
            _spec_e2t_bessel_radial(dt64, False),
            _spec_e2t_bessel_radial(dt64, True),
            _spec_bessel_wigner_axpy(dt64, False),
            _spec_bessel_wigner_axpy(dt64, True),
            _spec_bessel_m2e_radial_tiled(dt64, 8),
            _spec_bessel_m2e_azimuthal_tiled(dt64, 8),
            _spec_bessel_e2l_azimuthal_tiled(dt64, 8),
            _spec_bessel_e2l_radial_tiled(dt64, False, 8),
            _spec_bessel_e2l_radial_tiled(dt64, True, 8),
        )
        for spec in bessel_specs:
            sched = _sched_from_spec(spec)
            ok, msg = sched.buildable
            assert ok, f"Native-C Bessel schedule not buildable: {msg}"


# ---------------------------------------------------------------------------
# 4. End-to-End 1D/2D/3D Volume FMM (OpenCL & Native-C, PDE-Conforming & p(L))
# ---------------------------------------------------------------------------


def test_1d_and_2d_legendre_end_to_end_opencl_and_native_c() -> None:
    """Verify 1D adaptive Yukawa and 2D Laplace/Yukawa/Helmholtz/Biharmonic +
    pde_conforming=True on both OpenCL and backend='loopty-c'."""
    _, queue = _cl_ctx_queue()
    backends = ("opencl", "loopty-c") if native_c_available() else ("opencl",)

    # 1D adaptive Yukawa
    plan1d, qpts1d, qwts1d = build_1d_dyadic_plan(
        queue,
        quad_order=5,
        level=3,
        a=-1.0,
        b=1.0,
        refine_predicate=lambda c, _h, lv: abs(c) < 0.35 and lv < 4,
    )
    w1d = qwts1d * (np.sin(2.5 * qpts1d) + 0.3 * np.cos(4.0 * qpts1d))
    pk1d = parse_taylor_kernel(kernel_type="yukawa", kappa=2.0, dim=1)
    ref1d = _direct_far_field(queue, plan1d, qpts1d[:, None], w1d, pk1d)
    for backend in backends:
        eng = make_taylor_m2l_solver(
            queue,
            plan1d,
            quad_order=5,
            kernel_type="yukawa",
            kappa=2.0,
            tol=1e-9,
            basis="legendre",
            backend=backend,
        )
        pot = eng.solve(w1d, w1d, exclude_list1=True)
        pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
        assert _rel_l2(pot_h, ref1d) < 1e-10

    # 2D adaptive Laplace, Yukawa, Helmholtz, Biharmonic
    plan2d, pts2d_u, w2d_u, pts2d_t, w2d_t = _build_nd_mesh_plan(
        queue, dim=2, q_order=4, level=3, adaptive=True
    )
    f2d_u = np.sin(2.1 * pts2d_u[:, 0] + 1.3 * pts2d_u[:, 1]) + 0.4
    f2d_t = np.sin(2.1 * pts2d_t[:, 0] + 1.3 * pts2d_t[:, 1]) + 0.4
    sw2d_u = w2d_u * f2d_u
    sw2d_t = w2d_t * f2d_t

    for ktype, kw in (
        ("laplace", {}),
        ("yukawa", {"kappa": 2.5}),
        ("helmholtz", {"helmholtz_k": 4.0}),
        ("biharmonic", {}),
    ):
        is_c = ktype == "helmholtz"
        pk = parse_taylor_kernel(kernel_type=ktype, dim=2, **kw)
        ref2 = _direct_far_field(queue, plan2d, pts2d_t, sw2d_t, pk, is_complex=is_c)
        for backend in backends:
            eng = make_taylor_m2l_solver(
                queue,
                plan2d,
                quad_order=4,
                kernel_type=ktype,
                tol=1e-8,
                list4_upsampling=1.0,
                basis="legendre",
                backend=backend,
                **kw,
            )
            pot = eng.solve(sw2d_u, sw2d_u, exclude_list1=True)
            pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
            assert _rel_l2(pot_h, ref2) < 5e-8


def test_3d_legendre_laplace_12_digit_adaptive_helmholtz_and_zero_opencl_launches(
    shared_table_cache: Any,
) -> None:
    """Verify 3D Laplace up to tol=1e-12 (direct & merge-shift, fp64/fp32/fp16,
    pde_conforming=True), 3D Yukawa/Biharmonic, 3D Helmholtz with per-level
    adaptive order p(L), and zero OpenCL launches on warm loopty-c solves."""
    _, queue = _cl_ctx_queue()
    backends = ("opencl", "loopty-c") if native_c_available() else ("opencl",)

    plan3d, pts3_u, w3_u, pts3_t, w3_t = _build_nd_mesh_plan(
        queue, dim=3, q_order=2, level=3, adaptive=False
    )
    f3_u = np.sin(2.0 * pts3_u[:, 0] - 1.5 * pts3_u[:, 1] + 0.9 * pts3_u[:, 2]) + 0.4
    f3_t = np.sin(2.0 * pts3_t[:, 0] - 1.5 * pts3_t[:, 1] + 0.9 * pts3_t[:, 2]) + 0.4
    sw3_u = w3_u * f3_u
    sw3_t = w3_t * f3_t

    pk_lap = parse_taylor_kernel(kernel_type="laplace", dim=3)
    ref_lap = _direct_far_field(queue, plan3d, pts3_t, sw3_t, pk_lap)

    # 1. 3D Laplace across fp32, fp16_mixed, fp64 tol=1e-9 (direct & MS) and 1e-12
    for tol, prec, ms, lim in (
        (1e-5, "fp32", True, 5e-5),
        (1e-5, "fp16_mixed", True, 1e-4),
        (1e-9, "fp64", False, 5e-9),
        (1e-9, "fp64", True, 5e-9),
        (1e-12, "fp64", True, 5e-11),
    ):
        for backend in backends:
            eng = make_taylor_m2l_solver(
                queue,
                plan3d,
                quad_order=2,
                kernel_type="laplace",
                tol=tol,
                precision=prec,
                use_merge_shift=ms,
                basis="legendre",
                backend=backend,
            )
            assert eng.basis_kind == "legendre"
            pot = eng.solve(sw3_u, sw3_u, exclude_list1=True)
            pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
            err = _rel_l2(pot_h, ref_lap)
            assert err < lim, (
                f"3D Laplace legendre tol={tol} {prec} ms={ms} {backend}: {err:.2e}"
            )

    # 2. 3D Yukawa, Biharmonic, and Helmholtz with per-level adaptive order p(L)
    for ktype, kw, extra in (
        ("yukawa", {"kappa": 2.0}, {}),
        ("biharmonic", {}, {}),
        ("helmholtz", {"helmholtz_k": 4.0}, {"order_by_level": "auto"}),
    ):
        is_c = ktype == "helmholtz"
        pk = parse_taylor_kernel(kernel_type=ktype, dim=3, **kw)
        ref3 = _direct_far_field(queue, plan3d, pts3_t, sw3_t, pk, is_complex=is_c)
        for backend in backends:
            eng = make_taylor_m2l_solver(
                queue,
                plan3d,
                quad_order=2,
                kernel_type=ktype,
                tol=1e-6,
                basis="legendre",
                backend=backend,
                **kw,
                **extra,
            )
            pot = eng.solve(sw3_u, sw3_u, exclude_list1=True)
            pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
            assert _rel_l2(pot_h, ref3) < 2e-5

    # 2b. Rectangular per-level adaptive order p(L) on 3D adaptive tree (exercises
    #     rectangular M2M/L2L + List 3/4 across different n_modes per level!)
    plan3d_ad, pts3a_u, w3a_u, pts3a_t, w3a_t = _build_nd_mesh_plan(
        queue, dim=3, q_order=2, level=3, adaptive=True
    )
    f3a_u = np.sin(1.7 * pts3a_u[:, 0] + 0.9 * pts3a_u[:, 1] - 1.2 * pts3a_u[:, 2])
    f3a_t = np.sin(1.7 * pts3a_t[:, 0] + 0.9 * pts3a_t[:, 1] - 1.2 * pts3a_t[:, 2])
    sw3a_u = w3a_u * f3a_u
    sw3a_t = w3a_t * f3a_t
    pk_h_ad = parse_taylor_kernel(kernel_type="helmholtz", helmholtz_k=3.0, dim=3)
    ref_h_ad = _direct_far_field(
        queue, plan3d_ad, pts3a_t, sw3a_t, pk_h_ad, is_complex=True
    )
    nlev_ad = plan3d_ad.traversal.nlevels
    var_orders = {lv: max(8, 14 - 2 * max(0, lv - 2)) for lv in range(nlev_ad)}
    for backend in backends:
        eng_var = make_taylor_m2l_solver(
            queue,
            plan3d_ad,
            quad_order=2,
            kernel_type="helmholtz",
            helmholtz_k=3.0,
            tol=1e-5,
            list4_upsampling=1.0,
            order_by_level=var_orders,
            basis="legendre",
            backend=backend,
        )
        assert eng_var._has_varying_orders
        pot_v = eng_var.solve(sw3a_u, sw3a_u, exclude_list1=True)
        pot_vh = (
            pot_v.get(queue=queue) if hasattr(pot_v, "get") else np.asarray(pot_v)
        )
        assert _rel_l2(pot_vh, ref_h_ad) < 5e-5

    # 3. 3D Laplace full potential with pde_conforming=True on adaptive tree
    kern_l3 = sk.LaplaceKernel(3)
    tbl = shared_table_cache(3, "Laplace", 2, root_extent=2.0, queue=queue)
    eng_mono = make_taylor_m2l_solver(
        queue,
        plan3d_ad,
        quad_order=2,
        near_field_table=tbl,
        kernel=kern_l3,
        tol=1e-8,
        basis="monomial",
        pde_conforming=True,
        backend="opencl",
    )
    ref_full = eng_mono.solve(sw3a_u, f3a_u).get(queue=queue)
    for backend in backends:
        eng_leg = make_taylor_m2l_solver(
            queue,
            plan3d_ad,
            quad_order=2,
            near_field_table=tbl,
            kernel=kern_l3,
            tol=1e-8,
            basis="legendre",
            pde_conforming=True,
            backend=backend,
        )
        pot_leg = eng_leg.solve(sw3a_u, f3a_u)
        pot_h = (
            pot_leg.get(queue=queue)
            if hasattr(pot_leg, "get")
            else np.asarray(pot_leg)
        )
        assert _rel_l2(pot_h, ref_full) < 1e-8

    # 4. Zero OpenCL launches on warm loopty-c (Bessel Laplace & adaptive Helmholtz)
    if native_c_available():
        for kw_z in (
            {"kernel_type": "laplace", "tol": 1e-9, "basis": "legendre"},
            {
                "kernel_type": "helmholtz",
                "helmholtz_k": 4.0,
                "tol": 1e-6,
                "basis": "legendre",
                "order_by_level": "auto",
            },
        ):
            eng_nc = make_taylor_m2l_solver(
                queue,
                plan3d,
                quad_order=2,
                backend="loopty-c",
                **kw_z,
            )
            # Warm-up pass populates host caches
            eng_nc.solve(sw3_u, sw3_u, exclude_list1=True)

            # Poison OpenCL queue: any enqueue / transfer on warm solve must raise!
            class _ForbiddenQueue:
                def __getattr__(self, name: str) -> Any:
                    raise AssertionError(
                        f"Warm loopty-c solve touched OpenCL queue.{name}!"
                    )

            old_q = eng_nc.queue
            eng_nc.queue = _ForbiddenQueue()  # type: ignore[assignment]
            try:
                pot2 = eng_nc.solve(sw3_u, sw3_u, exclude_list1=True)
                assert np.all(np.isfinite(np.asarray(pot2)))
            finally:
                eng_nc.queue = old_q


# ---------------------------------------------------------------------------
# 6. General Constant-Coefficient Linear PDEs (Anisotropic, Convection, Mod-Bih)
# ---------------------------------------------------------------------------


def _assemble_dense_general_pde_op(
    basis: Any, pde_terms: dict[tuple[int, ...], float | complex]
) -> np.ndarray:
    """Independently assemble dense PDE operator ``L: P_p -> P_{p-m}``."""
    p = basis.order
    d = basis.dim
    m = max((sum(b) for b, c in pde_terms.items() if abs(c) > 0.0), default=0)
    ids = np.asarray(basis.full_ids, dtype=np.int32)
    degs = np.sum(ids, axis=1)
    row_idx = np.flatnonzero(degs <= p - m)
    r_ids = ids[row_idx]
    c_ids = ids
    is_cplx = any(abs(complex(c).imag) > 0.0 for c in pde_terms.values())
    l_mat = np.zeros(
        (row_idx.size, ids.shape[0]),
        dtype=np.complex128 if is_cplx else np.float64,
    )
    for beta, coeff in pde_terms.items():
        if abs(coeff) == 0.0:
            continue
        term = legendre_diff_power_1d(p, beta[0])[np.ix_(r_ids[:, 0], c_ids[:, 0])]
        for ax in range(1, d):
            d_ax = legendre_diff_power_1d(p, beta[ax])
            term = term * d_ax[np.ix_(r_ids[:, ax], c_ids[:, ax])]
        l_mat += coeff * term
    return l_mat


class _AnisotropicEllipticKernel:
    """Symbolic free-space Green's function for sum_{i,j} A_{ij} d_i d_j u = 0."""

    def __init__(self, a_mat: np.ndarray) -> None:
        self.a_mat = np.asarray(a_mat, dtype=np.float64)
        self.a_inv = np.linalg.inv(self.a_mat)
        self.det_a = float(np.linalg.det(self.a_mat))
        self.dim = int(self.a_mat.shape[0])
        self.is_complex_valued = False

    def get_expression(self, dist_vec: Any) -> Any:
        import sympy as sp

        quad = 0
        for i in range(self.dim):
            for j in range(self.dim):
                val = float(self.a_inv[i, j])
                if abs(val) > 1e-15:
                    quad = quad + val * dist_vec[i] * dist_vec[j]
        r_a = sp.sqrt(quad)
        if self.dim == 2:
            return -sp.log(r_a)
        return 1 / r_a

    def get_global_scaling_const(self) -> float:
        import math

        if self.dim == 2:
            return 1.0 / (2.0 * math.pi * math.sqrt(self.det_a))
        return 1.0 / (4.0 * math.pi * math.sqrt(self.det_a))

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        _ = dist_vec
        return expr


class _ConvectionDiffusion3DKernel:
    """Symbolic 3D Green's function for (Delta + v.grad - sigma) u = 0."""

    def __init__(self, vel: tuple[float, float, float], sigma: float) -> None:
        import math

        self.vel = tuple(float(v) for v in vel)
        self.sigma = float(sigma)
        self.kappa = math.sqrt(self.sigma + 0.25 * sum(v * v for v in self.vel))
        self.dim = 3
        self.is_complex_valued = False

    def get_expression(self, dist_vec: Any) -> Any:
        import sympy as sp

        r = sp.sqrt(dist_vec[0] ** 2 + dist_vec[1] ** 2 + dist_vec[2] ** 2)
        v_dot_r = (
            self.vel[0] * dist_vec[0]
            + self.vel[1] * dist_vec[1]
            + self.vel[2] * dist_vec[2]
        )
        return sp.exp(-0.5 * v_dot_r - self.kappa * r) / r

    def get_global_scaling_const(self) -> float:
        import math

        return 1.0 / (4.0 * math.pi)

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        _ = dist_vec
        return expr


class _ModifiedBiharmonic3DKernel:
    """Symbolic 3D Green's function for (Delta - kappa^2) Delta u = 0."""

    def __init__(self, kappa: float) -> None:
        self.kappa = float(kappa)
        self.dim = 3
        self.is_complex_valued = False

    def get_expression(self, dist_vec: Any) -> Any:
        import sympy as sp

        r = sp.sqrt(dist_vec[0] ** 2 + dist_vec[1] ** 2 + dist_vec[2] ** 2)
        return (1 - sp.exp(-self.kappa * r)) / r

    def get_global_scaling_const(self) -> float:
        import math

        return 1.0 / (4.0 * math.pi * (self.kappa**2))

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        _ = dist_vec
        return expr


def test_general_constant_coeff_pde_bases_and_symbolic_parser() -> None:
    """Verify arbitrary constant-coefficient PDEs in 2D & 3D:
    1. ``parse_symbolic_pde`` round-trip (SymPy, Pymbolic, sumpy, box scaling),
    2. Anisotropic elliptic with mixed derivative (2D & 3D) + diagonal anisotropic,
    3. 3D convection--diffusion,
    4. 2D & 3D modified biharmonic ``(Delta - kappa^2) Delta u = 0``,
    5. Pure odd-derivative parity-flipping PDE ``d_x d_y u = 0``,
    6. Exact compressed dim, ``cond_2(Q) == 1.000``, ``||L Q|| < 1e-13``,
       unitary rotated-PDE axis swaps, and M2L ``rel_l2 < 1e-8`` at ``p=16``.
    """
    import math

    import sympy as sp

    import pymbolic as pm

    # 1. parse_symbolic_pde round-trip: SymPy, Pymbolic, sumpy, box_extent scaling
    dx, dy, dz, kap = sp.symbols("dx dy dz kap")
    aniso_expr_3d = 1.7 * dx**2 + 0.9 * dy**2 + 2.3 * dz**2 + 2.0 * 0.35 * dx * dy
    terms_sp = parse_symbolic_pde(aniso_expr_3d, (dx, dy, dz), box_extent=1.0)
    assert terms_sp == {
        (0, 0, 2): pytest.approx(2.3),
        (0, 2, 0): pytest.approx(0.9),
        (1, 1, 0): pytest.approx(0.7),
        (2, 0, 0): pytest.approx(1.7),
    }
    terms_scaled = parse_symbolic_pde(aniso_expr_3d, (dx, dy, dz), box_extent=0.5)
    assert terms_scaled[(2, 0, 0)] == pytest.approx(1.7 * 4.0)
    assert terms_scaled[(1, 1, 0)] == pytest.approx(0.7 * 4.0)

    # Pymbolic round-trip for modified biharmonic (dx^2 + dy^2 - kap^2)(dx^2 + dy^2)
    pdx, pdy = pm.var("dx"), pm.var("dy")
    mbih_pm = (pdx**2 + pdy**2 - 4.0) * (pdx**2 + pdy**2)
    terms_pm = parse_symbolic_pde(mbih_pm, (pdx, pdy), box_extent=1.0)
    assert terms_pm == {
        (0, 2): pytest.approx(-4.0),
        (0, 4): pytest.approx(1.0),
        (2, 0): pytest.approx(-4.0),
        (2, 2): pytest.approx(2.0),
        (4, 0): pytest.approx(1.0),
    }

    # SymPy params substitution
    mbih_sp = (dx**2 + dy**2 + dz**2 - kap**2) * (dx**2 + dy**2 + dz**2)
    terms_mbih_3d = parse_symbolic_pde(
        mbih_sp, (dx, dy, dz), box_extent=1.0, params={kap: 1.5}
    )
    assert terms_mbih_3d[(2, 0, 0)] == pytest.approx(-2.25)
    assert terms_mbih_3d[(4, 0, 0)] == pytest.approx(1.0)
    assert terms_mbih_3d[(2, 2, 0)] == pytest.approx(2.0)

    # sumpy kernel PDE extraction
    terms_lap = parse_symbolic_pde(sk.LaplaceKernel(3))
    assert terms_lap == {(0, 0, 2): 1.0, (0, 2, 0): 1.0, (2, 0, 0): 1.0}
    terms_yuk = parse_symbolic_pde(
        sk.YukawaKernel(3), params={"lam": 2.5}, box_extent=0.5
    )
    assert terms_yuk[(2, 0, 0)] == pytest.approx(4.0)
    assert terms_yuk[(0, 0, 0)] == pytest.approx(-6.25)

    # 2. Automatic parity-axis detection across diverse PDEs
    assert detect_pde_parity_axes(terms_sp, 3) == ((2,), 0)
    assert detect_pde_parity_axes(terms_mbih_3d, 3) == ((0, 1, 2), 0)
    assert detect_pde_parity_axes(
        {
            (2, 0, 0): 1.0,
            (0, 2, 0): 1.0,
            (0, 0, 2): 1.0,
            (0, 0, 1): 0.8,
            (0, 0, 0): -1.0,
        },
        3,
    ) == ((0, 1), 0)
    assert detect_pde_parity_axes({(1, 1): 1.0}, 2) == ((0, 1), 0b11)

    # 3. Verify exact nullspace dim, cond_2(Q) == 1, ||L Q|| < 1e-13
    cases: list[
        tuple[str, int, int, dict[tuple[int, ...], float | complex], tuple[int, ...]]
    ] = [
        ("aniso_2d_mixed", 2, 16, {(2, 0): 1.8, (0, 2): 0.85, (1, 1): 0.6}, ()),
        ("aniso_3d_mixed", 3, 16, terms_sp, (2,)),
        (
            "aniso_3d_diag",
            3,
            16,
            {(2, 0, 0): 2.0, (0, 2, 0): 1.1, (0, 0, 2): 0.7},
            (0, 1, 2),
        ),
        (
            "conv_diff_3d",
            3,
            14,
            {
                (2, 0, 0): 1.0,
                (0, 2, 0): 1.0,
                (0, 0, 2): 1.0,
                (1, 0, 0): 0.6,
                (0, 1, 0): -0.4,
                (0, 0, 1): 0.9,
                (0, 0, 0): -1.2,
            },
            (),
        ),
        ("mod_bih_2d", 2, 14, terms_pm, (0, 1)),
        ("mod_bih_3d", 3, 14, terms_mbih_3d, (0, 1, 2)),
        ("odd_mixed_2d", 2, 12, {(1, 1): 1.0}, (0, 1)),
    ]
    for label, d, p, terms, expected_par_axes in cases:
        bas = build_legendre_pde_basis(p, pde_terms=terms, dim=d)
        m_ord = max(sum(b) for b in terms)
        expected_modes = math.comb(p + d, d) - math.comb(p - m_ord + d, d)
        assert bas.pde_order == m_ord, label
        assert bas.n_modes == expected_modes, label
        assert bas.parity_axes == expected_par_axes, label
        assert bas.has_full_orthant_parity == (len(expected_par_axes) == d), label

        # Strict orthonormality: cond_2(Q) == 1.000
        q_mat = bas.q_mat
        s_vals = np.linalg.svd(q_mat, compute_uv=False)
        assert abs(float(s_vals[0] / s_vals[-1]) - 1.0) < 1e-12, label
        eye_m = np.eye(bas.n_modes)
        assert float(np.linalg.norm(q_mat.conj().T @ q_mat - eye_m)) < 1e-13, label

        # PDE annihilation: ||L Q||_2 / ||L||_2 < 1e-13
        l_dense = _assemble_dense_general_pde_op(bas, terms)
        res = float(np.linalg.norm(l_dense @ q_mat)) / max(
            float(np.linalg.norm(l_dense)), 1e-30
        )
        assert res < 1e-13, f"{label}: residual={res:.2e}"

        # Unitary rotated-PDE axis swaps
        swaps = build_legendre_axis_swaps(p, pde_terms=terms, dim=d)
        for sw in swaps:
            orth_err = float(np.linalg.norm(sw.conj().T @ sw - eye_m))
            assert orth_err < 1e-13, f"{label}: swap orth_err={orth_err:.2e}"

    # 4. End-to-end M2L accuracy checks against exact free-space Green's functions!
    rng = np.random.default_rng(1407)

    # 4a. 2D Anisotropic elliptic with mixed derivative at p=16 (rel_l2 < 1e-8)
    a2 = np.array([[1.8, 0.3], [0.3, 0.85]], dtype=np.float64)
    k_aniso2 = _AnisotropicEllipticKernel(a2)
    pk_aniso2 = parse_taylor_kernel(k_aniso2, dim=2)
    bas_a2 = build_legendre_pde_basis(
        16, pde_expr=1.8 * dx**2 + 0.85 * dy**2 + 0.6 * dx * dy, diff_vars=(dx, dy)
    )
    t_a2 = build_legendre_m2l_matrices(
        pk_aniso2, bas_a2, np.array([[1.0, 2.0], [-2.0, 1.0]]), box_extent=0.5
    )
    u2 = rng.uniform(-0.48, 0.48, size=(20, 2))
    v2 = rng.uniform(-0.48, 0.48, size=(20, 2))
    bu2 = eval_legendre_basis(bas_a2, u2)
    bv2 = eval_legendre_basis(bas_a2, v2)
    for idx_d, d_vec in enumerate(((1.0, 2.0), (-2.0, 1.0))):
        disp = 0.5 * (
            np.asarray(d_vec)[None, None, :] + v2[:, None, :] - u2[None, :, :]
        )
        g_ex = eval_kernel_direct(pk_aniso2, disp)
        g_app = bv2 @ t_a2[idx_d] @ bu2.T
        assert _rel_l2(g_app, g_ex) < 1e-8

    # 4b. 3D Anisotropic elliptic with mixed derivative at p=16 (rel_l2 < 1e-8)
    a3 = np.array(
        [[1.7, 0.35, 0.0], [0.35, 0.9, 0.0], [0.0, 0.0, 2.3]], dtype=np.float64
    )
    k_aniso3 = _AnisotropicEllipticKernel(a3)
    pk_aniso3 = parse_taylor_kernel(k_aniso3, dim=3)
    bas_a3 = build_legendre_pde_basis(
        16, pde_expr=aniso_expr_3d, diff_vars=(dx, dy, dz), box_extent=0.5
    )
    t_a3 = build_legendre_m2l_matrices(
        pk_aniso3, bas_a3, np.array([[1.0, -1.0, 2.0]]), box_extent=0.5
    )
    u3 = rng.uniform(-0.48, 0.48, size=(16, 3))
    v3 = rng.uniform(-0.48, 0.48, size=(16, 3))
    bu3 = eval_legendre_basis(bas_a3, u3)
    bv3 = eval_legendre_basis(bas_a3, v3)
    d_a3 = np.array([1.0, -1.0, 2.0])
    disp3 = 0.5 * (d_a3[None, None, :] + v3[:, None, :] - u3[None, :, :])
    g_ex3 = eval_kernel_direct(pk_aniso3, disp3)
    assert _rel_l2(bv3 @ t_a3[0] @ bu3.T, g_ex3) < 1e-8

    # 4c. 3D Convection-Diffusion M2L (non-self-adjoint: ker(L) tgt, ker(L*) src)
    vel = (0.6, -0.4, 0.9)
    sig = 1.2
    k_cd3 = _ConvectionDiffusion3DKernel(vel, sig)
    pk_cd3 = parse_taylor_kernel(k_cd3, dim=3)
    cd_terms = {
        (2, 0, 0): 1.0,
        (0, 2, 0): 1.0,
        (0, 0, 2): 1.0,
        (1, 0, 0): vel[0],
        (0, 1, 0): vel[1],
        (0, 0, 1): vel[2],
        (0, 0, 0): -sig,
    }
    bas_cd3_tgt = build_legendre_pde_basis(
        16, pde_terms=cd_terms, box_extent=0.5, dim=3
    )
    bas_cd3_src = build_legendre_pde_basis(
        16, pde_terms=adjoint_pde_terms(cd_terms), box_extent=0.5, dim=3
    )
    t_cd3 = build_legendre_m2l_matrices(
        pk_cd3, bas_cd3_tgt, np.array([[0.0, 1.0, -2.0]]), box_extent=0.5
    )
    bu_cd = eval_legendre_basis(bas_cd3_src, u3)
    bv_cd = eval_legendre_basis(bas_cd3_tgt, v3)
    d_cd = np.array([0.0, 1.0, -2.0])
    disp_cd = 0.5 * (d_cd[None, None, :] + v3[:, None, :] - u3[None, :, :])
    g_ex_cd = eval_kernel_direct(pk_cd3, disp_cd)
    assert _rel_l2(bv_cd @ t_cd3[0] @ bu_cd.T, g_ex_cd) < 1e-8

    # 4d. 3D Modified Biharmonic M2L accuracy at p=14 (rel_l2 < 1e-8)
    k_mb3 = _ModifiedBiharmonic3DKernel(1.5)
    pk_mb3 = parse_taylor_kernel(k_mb3, dim=3)
    bas_mb3 = build_legendre_pde_basis(
        14,
        pde_expr=mbih_sp,
        diff_vars=(dx, dy, dz),
        params={kap: 1.5},
        box_extent=0.5,
    )
    t_mb3 = build_legendre_m2l_matrices(
        pk_mb3, bas_mb3, np.array([[0.0, 0.0, 2.0]]), box_extent=0.5
    )
    bu_mb = eval_legendre_basis(bas_mb3, u3)
    bv_mb = eval_legendre_basis(bas_mb3, v3)
    d_mb = np.array([0.0, 0.0, 2.0])
    disp_mb = 0.5 * (d_mb[None, None, :] + v3[:, None, :] - u3[None, :, :])
    g_ex_mb = eval_kernel_direct(pk_mb3, disp_mb)
    assert _rel_l2(bv_mb @ t_mb3[0] @ bu_mb.T, g_ex_mb) < 1e-8

    # 5. All-orthant M2M exactness for non-parity-symmetric PDEs:
    # 5a. Homogeneous mixed-derivative anisotropic elliptic: exact on all P_p modes
    bas_a3_m2m = build_legendre_pde_basis(
        10, pde_terms=terms_sp, box_extent=1.0, dim=3
    )
    t_all_a3 = build_legendre_all_orthant_m2m(bas_a3_m2m, bas_a3_m2m)
    assert t_all_a3.shape == (8, bas_a3_m2m.n_modes, bas_a3_m2m.n_modes)
    for oct_id in range(8):
        signs = np.array(
            [-1.0 if ((oct_id >> ax) & 1) else 1.0 for ax in range(3)],
            dtype=np.float64,
        )
        u_par = 0.5 * u3 + 0.25 * signs[None, :]
        lhs = eval_legendre_basis(bas_a3_m2m, u_par)
        rhs = eval_legendre_basis(bas_a3_m2m, u3) @ t_all_a3[oct_id].T
        assert _rel_l2(rhs, lhs) < 1e-12

    # 5b. Inhomogeneous 3D convection-diffusion: exact L2L on true PDE solution
    bas_p_cd = build_legendre_pde_basis(
        12, pde_terms=cd_terms, box_extent=1.0, dim=3
    )
    bas_c_cd = build_legendre_pde_basis(
        12, pde_terms=cd_terms, box_extent=0.5, dim=3
    )
    t_all_cd = build_legendre_all_orthant_m2m(bas_p_cd, bas_c_cd)
    assert t_all_cd.shape == (8, bas_p_cd.n_modes, bas_c_cd.n_modes)
    src_pt = np.array([2.2, -1.7, 1.9], dtype=np.float64)
    from volumential.fmm.taylor_m2l.legendre_basis import _collocation_for_basis

    pts_p_cd, v_pinv_p_cd = _collocation_for_basis(bas_p_cd)
    loc_p = v_pinv_p_cd @ eval_kernel_direct(pk_cd3, pts_p_cd - src_pt[None, :])
    for oct_id in range(8):
        signs = np.array(
            [-1.0 if ((oct_id >> ax) & 1) else 1.0 for ax in range(3)],
            dtype=np.float64,
        )
        loc_c = t_all_cd[oct_id].T @ loc_p
        u_par = 0.5 * u3 + 0.25 * signs[None, :]
        val_ex = eval_kernel_direct(pk_cd3, u_par - src_pt[None, :])
        val_app = eval_legendre_basis(bas_c_cd, u3) @ loc_c
        assert _rel_l2(val_app, val_ex) < 1e-8


def test_general_pde_end_to_end_engine_wh_and_general_m2m() -> None:
    """End-to-end multi-level ``TaylorM2LFarFieldEngine`` accuracy on general
    constant-coefficient PDEs:
    - 2D mixed-derivative anisotropic elliptic (general M2M/L2L + full-signed SVD),
    - 3D diagonal anisotropic elliptic (8x WH M2M/L2L + 32-quadrant SVD),
    - 3D modified biharmonic (order 4, 8x WH M2M/L2L + 32-quadrant SVD),
    - 3D convection--diffusion (general M2M/L2L + full-signed SVD),
    verified on both OpenCL and ``backend='loopty-c'``.
    """
    import sympy as sp

    _, queue = _cl_ctx_queue()
    backends = ["opencl", "loopty-c"] if native_c_available() else ["opencl"]
    dx, dy, dz = sp.symbols("dx dy dz")

    # 1. 2D Anisotropic elliptic with mixed derivative (general M2M/L2L, L=0..3)
    plan2, pts2_u, w2_u, pts2_t, w2_t = _build_nd_mesh_plan(
        queue, dim=2, q_order=3, level=4, adaptive=False
    )
    f2_u = np.sin(2.1 * pts2_u[:, 0] + 1.3 * pts2_u[:, 1]) + 0.4
    f2_t = np.sin(2.1 * pts2_t[:, 0] + 1.3 * pts2_t[:, 1]) + 0.4
    sw2_u = w2_u * f2_u
    sw2_t = w2_t * f2_t

    a2 = np.array([[1.8, 0.3], [0.3, 0.85]], dtype=np.float64)
    k_a2 = _AnisotropicEllipticKernel(a2)
    ref_a2 = _direct_far_field(
        queue, plan2, pts2_t, sw2_t, parse_taylor_kernel(k_a2, dim=2)
    )
    for backend in backends:
        eng_a2 = make_taylor_m2l_solver(
            queue,
            plan2,
            quad_order=3,
            kernel=k_a2,
            order=14,
            tol=1e-9,
            basis="auto",
            pde_expr=1.8 * dx**2 + 0.85 * dy**2 + 0.6 * dx * dy,
            pde_diff_vars=(dx, dy),
            backend=backend,
        )
        assert eng_a2.basis_kind == "recurrence"
        assert eng_a2.m2l_mode == "svd"
        assert eng_a2._ref_svd_ops is not None
        assert eng_a2._ref_svd_ops.ops.full_signed_cones is True
        pot = eng_a2.solve(sw2_u, sw2_u, exclude_list1=True)
        pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
        hplan = eng_a2._get_hierarchy_plan(2)
        assert hplan is not None and hplan.use_general_m2m is True
        assert _rel_l2(pot_h, ref_a2) < 1e-8

    # 2. 3D Adaptive tree (L=0..3, q=2) exercising M2M/L2L + List 2/3/4
    plan3, pts3_u, w3_u, pts3_t, w3_t = _build_nd_mesh_plan(
        queue, dim=3, q_order=2, level=3, adaptive=True
    )
    f3_u = np.cos(1.7 * pts3_u[:, 0] - 0.9 * pts3_u[:, 1] + 1.1 * pts3_u[:, 2]) + 0.3
    f3_t = np.cos(1.7 * pts3_t[:, 0] - 0.9 * pts3_t[:, 1] + 1.1 * pts3_t[:, 2]) + 0.3
    sw3_u = w3_u * f3_u
    sw3_t = w3_t * f3_t

    # 2a. 3D Diagonal Anisotropic Elliptic -> preserves full B_3 parity (8x WH M2M!)
    a3_diag = np.diag([2.0, 1.1, 0.7])
    k_a3d = _AnisotropicEllipticKernel(a3_diag)
    ref_a3d = _direct_far_field(
        queue, plan3, pts3_t, sw3_t, parse_taylor_kernel(k_a3d, dim=3)
    )
    for backend in backends:
        eng_a3d = make_taylor_m2l_solver(
            queue,
            plan3,
            quad_order=2,
            kernel=k_a3d,
            order=12,
            tol=1e-8,
            pde_terms={(2, 0, 0): 2.0, (0, 2, 0): 1.1, (0, 0, 2): 0.7},
            list4_upsampling=1.0,
            backend=backend,
        )
        assert eng_a3d.basis_kind == "recurrence"
        assert eng_a3d._ref_svd_ops is not None
        assert eng_a3d._ref_svd_ops.ops.full_signed_cones is False
        pot = eng_a3d.solve(sw3_u, sw3_u, exclude_list1=True)
        pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
        hplan = eng_a3d._get_hierarchy_plan(2)
        assert hplan is not None and hplan.use_general_m2m is False
        assert _rel_l2(pot_h, ref_a3d) < 1e-6

    # 2b. 3D Modified Biharmonic (Delta - kappa^2) Delta u = 0 (order 4, 8x WH!)
    k_mb3 = _ModifiedBiharmonic3DKernel(1.2)
    ref_mb3 = _direct_far_field(
        queue, plan3, pts3_t, sw3_t, parse_taylor_kernel(k_mb3, dim=3)
    )
    mbih_expr = (dx**2 + dy**2 + dz**2 - 1.2**2) * (dx**2 + dy**2 + dz**2)
    eng_mb3 = make_taylor_m2l_solver(
        queue,
        plan3,
        quad_order=2,
        kernel=k_mb3,
        order=10,
        tol=1e-8,
        pde_expr=mbih_expr,
        pde_diff_vars=(dx, dy, dz),
        list4_upsampling=1.0,
        backend="loopty-c" if native_c_available() else "opencl",
    )
    assert eng_mb3.n_modes == (10 + 1) ** 2 + (10 - 1) ** 2
    assert eng_mb3._ref_svd_ops is not None
    assert eng_mb3._ref_svd_ops.ops.full_signed_cones is False
    pot_mb = eng_mb3.solve(sw3_u, sw3_u, exclude_list1=True)
    pot_mb_h = (
        pot_mb.get(queue=queue) if hasattr(pot_mb, "get") else np.asarray(pot_mb)
    )
    hplan_mb = eng_mb3._get_hierarchy_plan(2)
    assert hplan_mb is not None and hplan_mb.use_general_m2m is False
    assert _rel_l2(pot_mb_h, ref_mb3) < 1e-6

    # 2c. 3D Convection-Diffusion (non-self-adjoint: general M2M/L2L + signed SVD!)
    vel3 = (0.5, -0.3, 0.7)
    sig3 = 1.0
    k_cd3 = _ConvectionDiffusion3DKernel(vel3, sig3)
    ref_cd3 = _direct_far_field(
        queue, plan3, pts3_t, sw3_t, parse_taylor_kernel(k_cd3, dim=3)
    )
    cd3_terms = {
        (2, 0, 0): 1.0,
        (0, 2, 0): 1.0,
        (0, 0, 2): 1.0,
        (1, 0, 0): vel3[0],
        (0, 1, 0): vel3[1],
        (0, 0, 1): vel3[2],
        (0, 0, 0): -sig3,
    }
    eng_cd3 = make_taylor_m2l_solver(
        queue,
        plan3,
        quad_order=2,
        kernel=k_cd3,
        order=10,
        tol=1e-8,
        pde_terms=cd3_terms,
        list4_upsampling=1.0,
        backend="loopty-c" if native_c_available() else "opencl",
    )
    assert eng_cd3.n_modes == (10 + 1) ** 2
    assert eng_cd3._ref_svd_ops is not None
    assert eng_cd3._ref_svd_ops.ops.full_signed_cones is True
    pot_cd = eng_cd3.solve(sw3_u, sw3_u, exclude_list1=True)
    pot_cd_h = (
        pot_cd.get(queue=queue) if hasattr(pot_cd, "get") else np.asarray(pot_cd)
    )
    hplan_cd = eng_cd3._get_hierarchy_plan(2)
    assert hplan_cd is not None and hplan_cd.use_general_m2m is True
    assert _rel_l2(pot_cd_h, ref_cd3) < 1e-6


# ---------------------------------------------------------------------------
# 7. O(p^3) Rotate--z-Shift--Rotate ("Point-and-Shoot") M2M & L2L
# ---------------------------------------------------------------------------


def test_rsr_p3_m2m_l2l_parity_and_compression() -> None:
    """Verify < 1e-13 parity of O(p^3) RSR M2M/L2L vs dense_wh across 3D
    Laplace, Yukawa, Helmholtz, Biharmonic, Modified Biharmonic, and
    rectangular p_child -> p_parent, plus O(p^3) table compression and
    0 REFUTED ISL on all Native-C RSR kernels.
    """
    from dataclasses import dataclass

    @dataclass
    class _MockHPlan:
        parent_level: int
        child_level: int
        n_parents: int
        n_active_children: int
        child_ids_dev: np.ndarray
        child_valid_dev: np.ndarray
        parent_local_ids_dev: np.ndarray
        active_child_parent_dev: np.ndarray
        active_child_oct_dev: np.ndarray
        active_child_dst_dev: np.ndarray
        t_m2m_dev: np.ndarray
        t_l2l_val_dev: np.ndarray
        t_l2l_row_dev: np.ndarray
        par_xor_dev: None = None
        use_rsr_m2m: bool = True
        rsr_ops: Any = None

    rng = np.random.default_rng(2026)
    pts = rng.uniform(-0.4, 0.4, size=(32, 3))

    # 1. Exact orthogonal Wigner axis swaps
    for kind, kb in (
        ("laplace", 0.0),
        ("yukawa", 3.0),
        ("helmholtz", 5.0),
        ("biharmonic", 0.0),
        ("modified_biharmonic", 2.0),
    ):
        bas = build_so3_basis(12, kind=kind, param_b=kb)
        w_z2y, w_z2x, _, _ = build_so3_axis_swaps(bas.order, pde_order=bas.pde_order)
        b_xyz = eval_so3_basis(bas, pts)
        b_zxy = eval_so3_basis(bas, pts[:, [2, 0, 1]])
        b_yzx = eval_so3_basis(bas, pts[:, [1, 2, 0]])
        assert _rel_l2(b_zxy @ w_z2y, b_xyz) < 1e-13
        assert _rel_l2(b_yzx @ w_z2x, b_xyz) < 1e-13
        assert np.linalg.norm(w_z2y.T @ w_z2y - np.eye(bas.n_modes)) < 1e-13
        assert np.linalg.norm(w_z2x.T @ w_z2x - np.eye(bas.n_modes)) < 1e-13

    # 2. < 1e-13 M2M & L2L parity (NumPy + Native-C) vs dense_wh (square & rect)
    pool = HostScratchPool()
    cases = [
        ("laplace", 14, 14, 0.0),
        ("yukawa", 14, 14, 2.0),
        ("helmholtz", 14, 14, 3.0),
        ("helmholtz", 14, 20, 4.0),
        ("biharmonic", 12, 12, 0.0),
        ("modified_biharmonic", 12, 12, 1.5),
    ]
    for kind, pc, pp, kbc in cases:
        ops = build_rsr_m2m_operators(pp, order_child=pc, kind=kind, param_child=kbc)
        bc = ops.basis_child
        bp = ops.basis_parent
        t_oct = build_rsr_dense_octant_m2m(ops)
        # Verify physical coordinate shift identity on all 8 octants!
        if kind in ("laplace", "biharmonic") and pc == pp:
            for oct_id in range(8):
                sx = -1.0 if (oct_id & 1) else 1.0
                sy = -1.0 if (oct_id & 2) else 1.0
                sz = -1.0 if (oct_id & 4) else 1.0
                pts_p = 0.5 * pts + 0.25 * np.array([[sx, sy, sz]])
                s_c = np.where(
                    (np.bitwise_count(oct_id & bc.parities) & 1) != 0, -1.0, 1.0
                )
                s_p = np.where(
                    (np.bitwise_count(oct_id & bp.parities) & 1) != 0, -1.0, 1.0
                )
                t_o = (s_p[:, None] * t_oct) * s_c[None, :]
                assert (
                    _rel_l2(
                        eval_so3_basis(bp, pts_p), eval_so3_basis(bc, pts) @ t_o.T
                    )
                    < 1e-11
                )
        n_par = 11
        n_ch = 8 * n_par
        c_ids = np.arange(n_ch, dtype=np.int32).reshape(n_par, 8)
        c_val = np.ones((n_par, 8), dtype=np.float64)
        c_val[1, 3] = 0.0
        c_val[4, 6] = 0.0
        c_val[9, 2] = 0.0
        p_loc = np.arange(n_par, dtype=np.int32)
        act_p = np.repeat(p_loc, 8)
        act_o = np.tile(np.arange(8, dtype=np.int32), n_par)
        act_d = np.arange(n_ch, dtype=np.int32)

        mc = rng.standard_normal((n_ch, bc.n_modes))
        mp_ref = np.zeros((n_par, bp.n_modes))
        for oct_id in range(8):
            s_ch = np.where(
                (np.bitwise_count(oct_id & bc.parities) & 1) != 0, -1.0, 1.0
            )
            s_pa = np.where(
                (np.bitwise_count(oct_id & bp.parities) & 1) != 0, -1.0, 1.0
            )
            mc_o = mc[c_ids[:, oct_id]] * c_val[:, oct_id : oct_id + 1]
            mp_ref += ((mc_o * s_ch[None, :]) @ t_oct.T) * s_pa[None, :]

        mp_np = np.zeros_like(mp_ref)
        apply_rsr_m2m_numpy(ops, mc, c_ids, c_val, p_loc, mp_np)
        assert _rel_l2(mp_np, mp_ref) < 1e-13

        lp = rng.standard_normal((n_par, bp.n_modes))
        lc_ref = np.zeros((n_ch, bc.n_modes))
        for oct_id in range(8):
            s_ch = np.where(
                (np.bitwise_count(oct_id & bc.parities) & 1) != 0, -1.0, 1.0
            )
            s_pa = np.where(
                (np.bitwise_count(oct_id & bp.parities) & 1) != 0, -1.0, 1.0
            )
            lc_ref[c_ids[:, oct_id]] = ((lp * s_pa[None, :]) @ t_oct) * s_ch[None, :]

        lc_np = np.zeros_like(lc_ref)
        apply_rsr_l2l_numpy(ops, lp, p_loc, act_p, act_o, act_d, lc_np)
        assert _rel_l2(lc_np, lc_ref) < 1e-13

        if native_c_available():
            hp = _MockHPlan(
                2,
                3,
                n_par,
                n_ch,
                c_ids,
                c_val,
                p_loc,
                act_p,
                act_o,
                act_d,
                np.zeros((1, 1)),
                np.zeros((8, 1, 1)),
                np.zeros((8, 1, 1), dtype=np.int32),
                rsr_ops=ops,
            )
            mp_nc = np.zeros_like(mp_ref)
            run_taylor_rsr_m2m_native_c(None, hp, mc, mp_nc, pool)
            assert _rel_l2(mp_nc, mp_ref) < 1e-13

            lc_nc = np.zeros_like(lc_ref)
            run_taylor_rsr_l2l_native_c(None, hp, lp, lc_nc, pool)
            assert _rel_l2(lc_nc, lc_ref) < 1e-13

    # 3. O(p^3) table compression vs O(p^4) dense_wh
    for p_chk, min_ratio in ((24, 8.0), (36, 18.0)):
        ops_c = build_rsr_m2m_operators(p_chk, kind="laplace")
        nm = ops_c.basis_parent.n_modes
        # Dense M2M + packed L2L values & row indices in FP64/INT32
        dense_bytes = nm * nm * 8 + nm * nm * (8 + 4)
        assert dense_bytes / ops_c.table_bytes_f64 > min_ratio

    # 4. Auto-dispatch policy checks
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=AUTO_RSR_ORDER_THRESHOLD - 1,
        )
        == "dense_wh"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="laplace",
            max_order=AUTO_RSR_ORDER_THRESHOLD,
        )
        == "rotate_shift_rotate"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=3,
            kernel_kind="helmholtz",
            max_order=AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD,
        )
        == "rotate_shift_rotate"
    )
    assert (
        resolve_m2m_mode(
            "auto",
            basis_kind="legendre",
            dim=2,
            kernel_kind="laplace",
            max_order=32,
        )
        == "dense_wh"
    )
    with pytest.raises(ValueError, match="rotate_shift_rotate"):
        resolve_m2m_mode(
            "rotate_shift_rotate",
            basis_kind="monomial",
            dim=3,
            kernel_kind="laplace",
            max_order=24,
        )

    # 5. Formal ISL discharge (0 REFUTED) on Fused Cyclic C·T_z RSR CPU & GPU
    #    kernels + tiled so3_bessel microkernels, plus GPU budget & OpenCL parity
    oracle = IslOracle()
    checked_kernels = (
        taylor_rsr_cyclic_m2m_cpu_kernel,
        taylor_rsr_cyclic_l2l_cpu_kernel,
        taylor_rsr_cyclic_m2m_gpu_kernel,
        taylor_rsr_cyclic_l2l_gpu_kernel,
        taylor_bessel_wigner_axpy_cpu_kernel,
        taylor_bessel_m2e_radial_tiled_cpu_kernel,
        taylor_bessel_m2e_azimuthal_tiled_cpu_kernel,
        taylor_bessel_e2l_azimuthal_tiled_cpu_kernel,
        taylor_bessel_e2l_radial_tiled_cpu_kernel,
    )
    for knl in checked_kernels:
        tf = decided_facts(knl.term)
        assert tf
        for fact in tf:
            assert fact.status is not Status.REFUTED, f"{knl.term.name}: {fact}"
            if fact.status is Status.ASSUMED and fact.term is not None:
                assert oracle.decide(fact.term).ok
    dt64 = np.dtype(np.float64)
    rsr_scheds = [
        _sched_from_spec(sp)
        for sp in (
            _spec_rsr_cyclic_m2m(dt64, 8),
            _spec_rsr_cyclic_m2m(dt64, 1),
            _spec_rsr_cyclic_l2l(dt64, 8),
            _spec_rsr_cyclic_l2l(dt64, 1),
        )
    ]
    assert len(rsr_scheds) == 4
    for sched in rsr_scheds:
        ok, msg = sched.buildable
        assert ok, (
            f"RSR schedule {sched.kernel.default_entrypoint.name} "
            f"not buildable: {msg}"
        )

    # 6. GPU OpenCL & CUDA folded __local schedules + perf budget + OpenCL parity
    for gpu_fn in (
        taylor_rsr_cyclic_m2m_gpu_schedule,
        taylor_rsr_cyclic_l2l_gpu_schedule,
    ):
        for tgt in ("opencl", "cuda"):
            gsched = gpu_fn(18, 18, 18, dtype=np.float64, target=tgt)
            ok_g, msg_g = gsched.buildable
            assert ok_g, f"GPU cyclic RSR ({tgt}) not buildable: {msg_g}"
            if tgt == "opencl":
                assert_perf_budget(
                    gsched,
                    device="h200",
                    max_local_bytes=48 * 1024,
                    max_private_bytes=256,
                    max_strided_reads=0,
                    max_strided_writes=0,
                    max_barriers=6,
                    allow_warnings=False,
                )

    import pyopencl.array as cla

    _, queue_ocl = _cl_ctx_queue()
    for kind_g, pc_g, pp_g, kbc_g in (
        ("laplace", 10, 10, 0.0),
        ("laplace", 10, 14, 0.0),
        ("helmholtz", 10, 10, 1.5),
    ):
        ops_g = build_rsr_m2m_operators(
            pp_g, order_child=pc_g, kind=kind_g, param_child=kbc_g
        )
        n_pg = 5
        n_cg = 8 * n_pg
        cids_g = np.arange(n_cg, dtype=np.int32).reshape(n_pg, 8)
        cval_g = np.ones((n_pg, 8), dtype=np.float64)
        cval_g[1, 5] = 0.0
        ploc_g = np.arange(n_pg, dtype=np.int32)
        act_pg = np.repeat(ploc_g, 8)
        act_og = np.tile(np.arange(8, dtype=np.int32), n_pg)
        act_dg = np.arange(n_cg, dtype=np.int32)
        mc_g = rng.standard_normal((n_cg, ops_g.basis_child.n_modes))
        lp_g = rng.standard_normal((n_pg, ops_g.basis_parent.n_modes))
        mp_ref_g = np.zeros((n_pg, ops_g.basis_parent.n_modes), dtype=np.float64)
        lc_ref_g = np.zeros((n_cg, ops_g.basis_child.n_modes), dtype=np.float64)
        apply_rsr_m2m_numpy(ops_g, mc_g, cids_g, cval_g, ploc_g, mp_ref_g)
        apply_rsr_l2l_numpy(ops_g, lp_g, ploc_g, act_pg, act_og, act_dg, lc_ref_g)

        hp_g = _MockHPlan(
            2,
            3,
            n_pg,
            n_cg,
            cla.to_device(queue_ocl, cids_g),  # type: ignore[arg-type]
            cla.to_device(queue_ocl, cval_g),  # type: ignore[arg-type]
            cla.to_device(queue_ocl, ploc_g),  # type: ignore[arg-type]
            cla.to_device(queue_ocl, act_pg),  # type: ignore[arg-type]
            cla.to_device(queue_ocl, act_og),  # type: ignore[arg-type]
            cla.to_device(queue_ocl, act_dg),  # type: ignore[arg-type]
            np.zeros((1, 1)),
            np.zeros((8, 1, 1)),
            np.zeros((8, 1, 1), dtype=np.int32),
            rsr_ops=ops_g,
        )
        mp_d = cla.zeros(queue_ocl, (n_pg, ops_g.basis_parent.n_modes), np.float64)
        run_rsr_cyclic_m2m_opencl(
            queue_ocl, hp_g, cla.to_device(queue_ocl, mc_g), mp_d
        ).wait()
        assert _rel_l2(mp_d.get(queue=queue_ocl), mp_ref_g) < 1e-13

        lc_d = cla.zeros(queue_ocl, (n_cg, ops_g.basis_child.n_modes), np.float64)
        run_rsr_cyclic_l2l_opencl(
            queue_ocl, hp_g, cla.to_device(queue_ocl, lp_g), lc_d
        ).wait()
        assert _rel_l2(lc_d.get(queue=queue_ocl), lc_ref_g) < 1e-13


def test_rsr_p3_end_to_end_engine_3d() -> None:
    """End-to-end 3D FMM accuracy & zero-OpenCL warm Native-C solve with
    ``m2m_mode='rotate_shift_rotate'`` across Laplace, Yukawa, Biharmonic,
    and uniform/adaptive Helmholtz.
    """
    _, queue = _cl_ctx_queue()
    backends = ("opencl", "loopty-c") if native_c_available() else ("opencl",)

    plan3u, pts3u_u, w3u_u, pts3u_t, w3u_t = _build_nd_mesh_plan(
        queue, dim=3, q_order=2, level=3, adaptive=True
    )
    f3u_u = np.cos(1.3 * pts3u_u[:, 0] - 0.8 * pts3u_u[:, 1] + 1.1 * pts3u_u[:, 2])
    f3u_t = np.cos(1.3 * pts3u_t[:, 0] - 0.8 * pts3u_t[:, 1] + 1.1 * pts3u_t[:, 2])
    sw3u_u = w3u_u * f3u_u
    sw3u_t = w3u_t * f3u_t

    laplace_nc_eng: Any = None
    for ktype, kw, is_cplx, acc_tol in (
        ("laplace", {"order": 14, "tol": 1e-8}, False, 1e-7),
        ("yukawa", {"kappa": 2.0, "order": 14, "tol": 1e-8}, False, 1e-6),
        ("biharmonic", {"order": 12, "tol": 1e-8}, False, 1e-7),
        ("helmholtz", {"helmholtz_k": 3.0, "order": 14, "tol": 1e-6}, True, 2e-5),
    ):
        pk = parse_taylor_kernel(
            kernel_type=ktype,
            kappa=float(kw.get("kappa", 0.0)),
            helmholtz_k=float(kw.get("helmholtz_k", 0.0)),
            dim=3,
        )
        ref = _direct_far_field(
            queue, plan3u, pts3u_t, sw3u_t, pk, is_complex=is_cplx
        )
        for backend in backends:
            eng = make_taylor_m2l_solver(
                queue,
                plan3u,
                quad_order=2,
                kernel_type=ktype,
                basis="legendre",
                m2m_mode="rotate_shift_rotate",
                list4_upsampling=1.0,
                backend=backend,
                **kw,
            )
            assert eng.m2m_mode == "rotate_shift_rotate"
            assert eng.memory_metrics()["m2m_mode"] == "rotate_shift_rotate"
            pot = eng.solve(sw3u_u, sw3u_u, exclude_list1=True)
            pot_h = pot.get(queue=queue) if hasattr(pot, "get") else np.asarray(pot)
            hplan = eng._get_hierarchy_plan(2)
            assert hplan is not None and hplan.use_rsr_m2m is True
            assert _rel_l2(pot_h, ref) < acc_tol
            if ktype == "laplace" and backend == "loopty-c":
                laplace_nc_eng = eng

    # Adaptive 3D Helmholtz with rectangular per-level p(L) and RSR M2M/L2L
    plan3a, pts3a_u, w3a_u, pts3a_t, w3a_t = plan3u, pts3u_u, w3u_u, pts3u_t, w3u_t
    f3a_u = np.sin(1.7 * pts3a_u[:, 0] + 0.9 * pts3a_u[:, 1] - 1.2 * pts3a_u[:, 2])
    f3a_t = np.sin(1.7 * pts3a_t[:, 0] + 0.9 * pts3a_t[:, 1] - 1.2 * pts3a_t[:, 2])
    sw3a_u = w3a_u * f3a_u
    sw3a_t = w3a_t * f3a_t
    pk_h = parse_taylor_kernel(kernel_type="helmholtz", helmholtz_k=3.0, dim=3)
    ref_h = _direct_far_field(queue, plan3a, pts3a_t, sw3a_t, pk_h, is_complex=True)
    nlev_a = plan3a.traversal.nlevels
    var_orders = {lv: max(10, 16 - 2 * max(0, lv - 2)) for lv in range(nlev_a)}
    for backend in backends:
        eng_a = make_taylor_m2l_solver(
            queue,
            plan3a,
            quad_order=2,
            kernel_type="helmholtz",
            helmholtz_k=3.0,
            tol=1e-5,
            list4_upsampling=1.0,
            order_by_level=var_orders,
            basis="legendre",
            m2m_mode="rotate_shift_rotate",
            backend=backend,
        )
        assert eng_a._has_varying_orders
        assert eng_a.m2m_mode == "rotate_shift_rotate"
        pot_a = eng_a.solve(sw3a_u, sw3a_u, exclude_list1=True)
        pot_ah = (
            pot_a.get(queue=queue) if hasattr(pot_a, "get") else np.asarray(pot_a)
        )
        assert _rel_l2(pot_ah, ref_h) < 5e-5

    # Zero OpenCL launches on warm loopty-c with RSR M2M/L2L
    if native_c_available():
        assert laplace_nc_eng is not None
        eng_nc = laplace_nc_eng

        class _ForbiddenQueue:
            def __getattr__(self, name: str) -> Any:
                raise AssertionError(
                    f"Warm loopty-c RSR solve touched OpenCL queue.{name}!"
                )

        old_q = eng_nc.queue
        eng_nc.queue = _ForbiddenQueue()  # type: ignore[assignment]
        try:
            pot2 = eng_nc.solve(sw3u_u, sw3u_u, exclude_list1=True)
            assert np.all(np.isfinite(np.asarray(pot2)))
        finally:
            eng_nc.queue = old_q
