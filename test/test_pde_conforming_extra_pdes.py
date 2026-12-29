# SPDX-License-Identifier: MIT
"""Tests for Biharmonic, Stokes, Elasticity, Stresslet, Brinkman, and 3D Maxwell PDEs
in ``volumential.fmm.pde_conforming``.
"""

from __future__ import annotations

import numpy as np
import pyopencl.array as cla
import pytest
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk
from numpy.polynomial.chebyshev import chebvander
from pytools.obj_array import new_1d as obj_array_1d

from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    PDEConformingConfig,
)
from volumential.fmm.pde_conforming import select_chebyshev_mode_indices
from volumential.fmm.pde_conforming.basis import (
    _build_1d_gl_to_cheb,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _fold_modal_to_octant_matrix,
    _mode_parity,
    _strip_muted_bubbles_basis,
)


# ---------------------------------------------------------------------------
# Helpers: exact spectral differentiation on [-1/2, 1/2]^d & FMM setup
# ---------------------------------------------------------------------------


def _cheb_lobatto_diff_1d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(x_unit, D1_unit)`` on ``[-1/2, 1/2]`` with ``n`` Chebyshev-Lobatto nodes."""
    k = np.arange(n, dtype=np.float64)
    t = np.cos(np.pi * k / (n - 1))
    c = np.ones(n, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** k
    X = np.tile(t[:, None], (1, n))
    dX = X - X.T
    D = np.outer(c, 1.0 / c) / (dX + np.eye(n))
    D -= np.diag(np.sum(D, axis=1))
    return 0.5 * t, 2.0 * D


def _apply_axis_op(arr: np.ndarray, op_1d: np.ndarray, axis: int) -> np.ndarray:
    """Apply 1D matrix *op_1d* along *axis* of an array with leading tensor shape."""
    return np.moveaxis(np.tensordot(op_1d, arr, axes=([1], [axis])), 0, axis)


def _apply_laplacian(arr: np.ndarray, d2_1d: np.ndarray, dim: int) -> np.ndarray:
    out = np.zeros_like(arr)
    for ax in range(dim):
        out = out + _apply_axis_op(arr, d2_1d, ax)
    return out


def _eval_cheb_modes_on_grid(
    dim: int, modes: list[tuple[int, ...]], x_1d: np.ndarray
) -> np.ndarray:
    """Evaluate tensor Chebyshev modes ``T_m(2x)`` on ``x_1d^dim`` -> ``(n_pts, n_modes)``."""
    max_deg = max(max(m) for m in modes)
    v1 = chebvander(2.0 * x_1d, max_deg)
    grids = np.meshgrid(*([np.arange(len(x_1d))] * dim), indexing="ij")
    idx_axes = [g.ravel() for g in grids]
    cols = []
    for m in modes:
        v = np.ones(idx_axes[0].size, dtype=np.float64)
        for ax in range(dim):
            v *= v1[idx_axes[ax], m[ax]]
        cols.append(v)
    return np.column_stack(cols)


def _make_tree_indep(ctx, base_knl, target_kernels, *, source_kernels=None, strength_usage=None):
    return FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda order, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                base_knl, order, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda order, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                base_knl, order, use_rscale=use_rscale
            )
        ),
        target_kernels=target_kernels,
        source_kernels=source_kernels,
        strength_usage=strength_usage,
    )


def _build_mesh_and_tables(
    ctx,
    queue,
    tmp_path,
    *,
    dim: int,
    q: int,
    level: int,
    target_kernels: list,
    kkw: dict,
    dtype: np.dtype,
    tag: str,
    geom_cache: dict | None = None,
):
    key = (dim, q, level)
    if geom_cache is not None and key in geom_cache:
        pts_np, w_np, tree, trav = geom_cache[key]
    else:
        mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
        mesh = mesh_cls(q, level, a=-1.0, b=1.0, queue=queue)
        q_pts, q_w, tree, trav = build_geometry_info(
            ctx, queue, dim, q, mesh, a=-1.0, b=1.0
        )
        pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
        w_np = q_w.get(queue)
        if geom_cache is not None:
            geom_cache[key] = (pts_np, w_np, tree, trav)
    leaf_level = int(tree.nlevels) - 1

    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 12,
    )
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_{tag}.sqlite"),
        root_extent=2.0,
        dtype=dtype,
        queue=queue,
    )
    tbl_dict = {}
    for tk in target_kernels:
        tbl, _ = tm.get_table(
            dim,
            repr(tk),
            q_order=q,
            sumpy_knl=tk,
            source_box_level=leaf_level,
            queue=queue,
            build_config=cfg,
            **kkw,
        )
        tbl_dict[repr(tk)] = tbl
    return pts_np, w_np, tree, trav, tbl_dict


@pytest.fixture(scope="module")
def _extra_pde_geom_cache():
    """Module-shared geometry cache keyed by ``(dim, q, level)``."""
    cache: dict = {}
    yield cache
    cache.clear()


def _assert_isolated_p2m_l2p_and_gpu_parity(
    queue,
    trav,
    w_ref,
    w_cpu,
    w_gpu,
    f_dev,
    sw_dev,
    *,
    tol: float = 1e-13,
    check_gpu_full_solve: bool = True,
):
    """Verify isolated P2M, isolated L2P, and CPU-vs-GPU full solve parity."""
    f_tree = w_ref.reorder_sources(f_dev)
    sw_tree = obj_array_1d([w_ref.reorder_sources(sw_dev)])

    mp_ref, _ = w_ref.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, sw_tree
    )
    mp_cpu, _ = w_cpu.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, sw_tree
    )
    mp_gpu, _ = w_gpu.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, sw_tree
    )
    mp_r = mp_ref.get(queue)
    mp_c = mp_cpu.get(queue)
    mp_g = mp_gpu.get(queue)
    nrm_mp = max(float(np.linalg.norm(mp_r)), 1e-30)
    assert float(np.linalg.norm(mp_c - mp_r)) / nrm_mp < tol
    assert float(np.linalg.norm(mp_g - mp_r)) / nrm_mp < tol

    loc_ref, _ = w_ref.multipole_to_local(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_siblings_starts,
        trav.from_sep_siblings_lists,
        mp_ref,
    )
    lp_ref, _ = w_ref.eval_locals(
        trav.level_start_target_box_nrs, trav.target_boxes, loc_ref
    )
    lp_cpu, _ = w_cpu.eval_locals(
        trav.level_start_target_box_nrs, trav.target_boxes, loc_ref
    )
    lp_gpu, _ = w_gpu.eval_locals(
        trav.level_start_target_box_nrs, trav.target_boxes, loc_ref
    )
    for r_arr, c_arr, g_arr in zip(lp_ref, lp_cpu, lp_gpu, strict=True):
        rv, cv, gv = r_arr.get(queue), c_arr.get(queue), g_arr.get(queue)
        nrm_l = max(float(np.linalg.norm(rv)), 1e-30)
        assert float(np.linalg.norm(cv - rv)) / nrm_l < tol
        assert float(np.linalg.norm(gv - rv)) / nrm_l < tol

    # Full solve (with optional GPU transform full-solve cross-check)
    u_cpu = drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)
    if check_gpu_full_solve:
        u_gpu = drive_volume_fmm(trav, w_gpu, sw_dev, f_dev)
        for ca, ga in zip(u_cpu, u_gpu, strict=True):
            cv, gv = ca.get(queue), ga.get(queue)
            nrm = max(float(np.linalg.norm(cv)), 1e-30)
            assert float(np.linalg.norm(cv - gv)) / nrm < tol
    return u_cpu


# ---------------------------------------------------------------------------
# 1. Exact PDE-residual, octant-parity & muted-bubble tests for u_p
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_local_particular_solver_biharmonic_pde_and_bubbles(fp64_queue, dim: int):
    q = 3 if dim == 3 else 4
    modes = select_chebyshev_mode_indices(dim, q, "max")
    # Homogeneous layer total degree of S_lap^2 f is at most (q - 1) * dim + 4
    n_eval = (q - 1) * dim + 6
    x_1d, d1 = _cheb_lobatto_diff_1d(n_eval)
    d2 = d1 @ d1
    grids = np.meshgrid(*([x_1d] * dim), indexing="ij")
    pts_eval = np.stack([g.ravel() for g in grids], axis=0)
    f_vals = _eval_cheb_modes_on_grid(dim, modes, x_1d)

    alpha0 = (0,) * dim
    alpha_dx = (1,) + (0,) * (dim - 1)
    up_map = _build_particular_solver_derivatives(
        dim,
        modes,
        pts_eval,
        deriv_alphas=[alpha0, alpha_dx],
        pde_kind="biharmonic",
    )
    u_grid = up_map[alpha0].reshape((n_eval,) * dim + (len(modes),))
    du_grid = up_map[alpha_dx].reshape((n_eval,) * dim + (len(modes),))

    # Delta^2 u_p == f_m
    lap_u = _apply_laplacian(u_grid, d2, dim)
    bih_u = _apply_laplacian(lap_u, d2, dim).reshape(-1, len(modes))
    assert np.max(np.abs(bih_u - f_vals)) / np.max(np.abs(f_vals)) < 5e-10

    # Analytic derivative matrix matches d/dx_0 u_p
    du_spec = _apply_axis_op(u_grid, d1, 0)
    assert np.max(np.abs(du_grid - du_spec)) / np.max(np.abs(du_spec)) < 1e-11

    # Octant parity check on q^d GL grid
    xi_gl, _, _, _ = _build_1d_gl_to_cheb(q)
    pts_gl = np.stack([g.ravel() for g in np.meshgrid(*([xi_gl] * dim), indexing="ij")], axis=0)
    up_gl = _build_particular_solver_derivatives(
        dim, modes, pts_gl, deriv_alphas=[alpha0, alpha_dx], pde_kind="biharmonic"
    )
    oct_meta = _build_octant_butterfly_meta(fp64_queue, dim, q, np.dtype(np.float64))
    src_par = [_mode_parity(m) for m in modes]
    _fold_modal_to_octant_matrix(up_gl[alpha0], src_par, oct_meta, verify_tol=1e-12)
    _fold_modal_to_octant_matrix(
        up_gl[alpha_dx], [p ^ 1 for p in src_par], oct_meta, verify_tol=1e-12
    )

    # 4th-order muted bubbles: skipped for q < 9, active for q = 9 in 2D
    P_act, R_act, P_mut, _ = _strip_muted_bubbles_basis(
        dim, modes, pts_gl, pde_kind="biharmonic"
    )
    assert P_mut.shape[0] == 0
    assert np.allclose(P_act, np.eye(len(modes)))
    assert np.allclose(R_act, np.eye(len(modes)))

    if dim == 2:
        q_b = 9
        modes_b = select_chebyshev_mode_indices(2, q_b, "max")
        xi_b, _, _, _ = _build_1d_gl_to_cheb(q_b)
        pts_b = np.stack([g.ravel() for g in np.meshgrid(xi_b, xi_b, indexing="ij")], axis=0)
        P_act_b, R_act_b, P_mut_b, U_mut_b = _strip_muted_bubbles_basis(
            2, modes_b, pts_b, pde_kind="biharmonic", deriv_alphas=[(0, 0), (1, 0)]
        )
        assert P_mut_b.shape[0] == 1  # Phi^4 * 1
        assert R_act_b.shape[1] == len(modes_b) - 1
        assert U_mut_b[(0, 0)].shape == (q_b * q_b, 1)
        assert np.max(np.abs(P_act_b @ R_act_b - np.eye(R_act_b.shape[1]))) < 1e-12
        # Verify bubble u_mut = Phi^4 vanishes to order 3 on boundary x = +/- 1/2
        x_bd = np.linspace(-0.5, 0.5, 9)
        bd_pts = np.vstack([np.full_like(x_bd, 0.5), x_bd])
        _, _, _, U_bd = _strip_muted_bubbles_basis(
            2,
            modes_b,
            bd_pts,
            pde_kind="biharmonic",
            deriv_alphas=[(0, 0), (1, 0), (2, 0), (3, 0)],
        )
        for da in [(0, 0), (1, 0), (2, 0), (3, 0)]:
            assert np.max(np.abs(U_bd[da])) < 1e-14


@pytest.mark.parametrize("dim", [2, 3])
def test_local_particular_solver_stokes_elasticity_stresslet_brinkman(
    fp64_queue, dim: int
):
    q = 3 if dim == 3 else 4
    modes = select_chebyshev_mode_indices(dim, q, "max")
    n_eval = (q - 1) * dim + 8
    x_1d, d1 = _cheb_lobatto_diff_1d(n_eval)
    d2 = d1 @ d1
    pts_eval = np.stack(
        [g.ravel() for g in np.meshgrid(*([x_1d] * dim), indexing="ij")], axis=0
    )
    f_grid = _eval_cheb_modes_on_grid(dim, modes, x_1d).reshape(
        (n_eval,) * dim + (len(modes),)
    )
    lap_f = _apply_laplacian(f_grid, d2, dim)

    xi_gl, _, _, _ = _build_1d_gl_to_cheb(q)
    pts_gl = np.stack(
        [g.ravel() for g in np.meshgrid(*([xi_gl] * dim), indexing="ij")], axis=0
    )
    oct_meta = _build_octant_butterfly_meta(fp64_queue, dim, q, np.dtype(np.float64))
    src_par = [_mode_parity(m) for m in modes]
    alpha0 = (0,) * dim

    mu = 1.7
    nu = 0.3
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    k_brink = 1.3
    sigma_hat = k_brink**2

    # --- Stokeslet: Delta^2 u_{ij} = (1/mu)(delta_ij Delta - d_i d_j) f, div_i u_{ij} = 0 ---
    stokes_u = {}
    for ic in range(dim):
        for jc in range(dim):
            up = _build_particular_solver_derivatives(
                dim, modes, pts_eval, pde_kind="stokeslet", tensor_comps=(ic, jc), mu=mu
            )[alpha0]
            stokes_u[(ic, jc)] = up.reshape((n_eval,) * dim + (len(modes),))
            # Check octant parity on GL grid
            up_gl = _build_particular_solver_derivatives(
                dim, modes, pts_gl, pde_kind="stokeslet", tensor_comps=(ic, jc), mu=mu
            )[alpha0]
            flip = (1 << ic) ^ (1 << jc)
            _fold_modal_to_octant_matrix(
                up_gl, [p ^ flip for p in src_par], oct_meta, verify_tol=1e-12
            )

    for jc in range(dim):
        div_j = np.zeros_like(f_grid)
        for ic in range(dim):
            u_ij = stokes_u[(ic, jc)]
            div_j += _apply_axis_op(u_ij, d1, ic)
            lhs = _apply_laplacian(_apply_laplacian(u_ij, d2, dim), d2, dim)
            rhs = -_apply_axis_op(_apply_axis_op(f_grid, d1, ic), d1, jc)
            if ic == jc:
                rhs = rhs + lap_f
            rhs = rhs / mu
            scale = max(float(np.max(np.abs(rhs))), 1.0)
            assert float(np.max(np.abs(lhs - rhs))) / scale < 1e-8
        assert float(np.max(np.abs(div_j))) / max(float(np.max(np.abs(f_grid))), 1.0) < 1e-10

    # --- Elasticity: mu Delta u_{ij} + (lam + mu) d_i (sum_k d_k u_{kj}) = delta_{ij} f ---
    elast_u = {}
    for ic in range(dim):
        for jc in range(dim):
            up = _build_particular_solver_derivatives(
                dim,
                modes,
                pts_eval,
                pde_kind="elasticity",
                tensor_comps=(ic, jc),
                mu=mu,
                nu=nu,
            )[alpha0]
            elast_u[(ic, jc)] = up.reshape((n_eval,) * dim + (len(modes),))
            up_gl = _build_particular_solver_derivatives(
                dim,
                modes,
                pts_gl,
                pde_kind="elasticity",
                tensor_comps=(ic, jc),
                mu=mu,
                nu=nu,
            )[alpha0]
            flip = (1 << ic) ^ (1 << jc)
            _fold_modal_to_octant_matrix(
                up_gl, [p ^ flip for p in src_par], oct_meta, verify_tol=1e-12
            )

    for jc in range(dim):
        div_j = sum(_apply_axis_op(elast_u[(kc, jc)], d1, kc) for kc in range(dim))
        for ic in range(dim):
            lhs = mu * _apply_laplacian(elast_u[(ic, jc)], d2, dim) + (
                lam + mu
            ) * _apply_axis_op(div_j, d1, ic)
            rhs = f_grid if ic == jc else np.zeros_like(f_grid)
            assert float(np.max(np.abs(lhs - rhs))) / float(np.max(np.abs(f_grid))) < 1e-10

    # Incompressible limit nu -> 0.5 matches Stokeslet
    el_lim = _build_particular_solver_derivatives(
        dim, modes, pts_gl, pde_kind="elasticity", tensor_comps=(0, 1), mu=mu, nu=0.5 - 1e-12
    )[alpha0]
    st_ref = _build_particular_solver_derivatives(
        dim, modes, pts_gl, pde_kind="stokeslet", tensor_comps=(0, 1), mu=mu
    )[alpha0]
    assert np.allclose(el_lim, st_ref, rtol=1e-10, atol=1e-13)

    # --- Stresslet: Delta^2 u_{ijk} = ((d_ij d_k + d_ik d_j + d_jk d_i) Delta - 2 d_i d_j d_k) f ---
    for tc in [(0, 0, 0), (0, 0, 1)]:
        ic, jc, kc = tc
        up = _build_particular_solver_derivatives(
            dim, modes, pts_eval, pde_kind="stresslet", tensor_comps=tc, mu=mu
        )[alpha0].reshape((n_eval,) * dim + (len(modes),))
        lhs = _apply_laplacian(_apply_laplacian(up, d2, dim), d2, dim)
        rhs = -2.0 * _apply_axis_op(
            _apply_axis_op(_apply_axis_op(f_grid, d1, ic), d1, jc), d1, kc
        )
        if ic == jc:
            rhs = rhs + _apply_axis_op(lap_f, d1, kc)
        if ic == kc:
            rhs = rhs + _apply_axis_op(lap_f, d1, jc)
        if jc == kc:
            rhs = rhs + _apply_axis_op(lap_f, d1, ic)
        scale = max(float(np.max(np.abs(rhs))), 1.0)
        assert float(np.max(np.abs(lhs - rhs))) / scale < 1e-9
        up_gl = _build_particular_solver_derivatives(
            dim, modes, pts_gl, pde_kind="stresslet", tensor_comps=tc, mu=mu
        )[alpha0]
        flip = (1 << ic) ^ (1 << jc) ^ (1 << kc)
        _fold_modal_to_octant_matrix(
            up_gl, [p ^ flip for p in src_par], oct_meta, verify_tol=1e-12
        )

    # --- Brinkmanlet: (Delta^2 - sigma_hat Delta) u_{ij} = (1/mu)(delta_ij Delta - d_i d_j) f, div = 0 ---
    brink_u = {}
    for ic in range(dim):
        for jc in range(dim):
            up = _build_particular_solver_derivatives(
                dim,
                modes,
                pts_eval,
                sigma_hat=sigma_hat,
                pde_kind="brinkmanlet",
                tensor_comps=(ic, jc),
                mu=mu,
            )[alpha0]
            brink_u[(ic, jc)] = up.reshape((n_eval,) * dim + (len(modes),))
            up_gl = _build_particular_solver_derivatives(
                dim,
                modes,
                pts_gl,
                sigma_hat=sigma_hat,
                pde_kind="brinkmanlet",
                tensor_comps=(ic, jc),
                mu=mu,
            )[alpha0]
            flip = (1 << ic) ^ (1 << jc)
            _fold_modal_to_octant_matrix(
                up_gl, [p ^ flip for p in src_par], oct_meta, verify_tol=1e-12
            )

    for jc in range(dim):
        div_j = np.zeros_like(f_grid)
        for ic in range(dim):
            u_ij = brink_u[(ic, jc)]
            div_j += _apply_axis_op(u_ij, d1, ic)
            lap_u = _apply_laplacian(u_ij, d2, dim)
            lhs = _apply_laplacian(lap_u, d2, dim) - sigma_hat * lap_u
            rhs = -_apply_axis_op(_apply_axis_op(f_grid, d1, ic), d1, jc)
            if ic == jc:
                rhs = rhs + lap_f
            rhs = rhs / mu
            scale = max(float(np.max(np.abs(rhs))), 1.0)
            assert float(np.max(np.abs(lhs - rhs))) / scale < 1e-7
        assert float(np.max(np.abs(div_j))) / max(float(np.max(np.abs(f_grid))), 1.0) < 1e-9

    # Small-k limit of Brinkmanlet matches Stokeslet
    br_lim = _build_particular_solver_derivatives(
        dim,
        modes,
        pts_gl,
        sigma_hat=1e-14,
        pde_kind="brinkmanlet",
        tensor_comps=(0, 1),
        mu=mu,
    )[alpha0]
    assert np.allclose(br_lim, st_ref, rtol=1e-11, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Regression test: Sumpy Cartesian tensor kernel table symmetry
# ---------------------------------------------------------------------------


def test_tensor_kernel_table_symmetry_regression(fp64_queue, tmp_path):
    """Ensure NearFieldInteractionTable preserves odd-odd symmetry for Stokeslet(2, 0, 1)."""
    queue = fp64_queue
    ctx = queue.context
    q, level = 5, 3
    mu = 1.7
    knl = sk.StokesletKernel(2, 0, 1)
    pts_np, _, tree, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=2,
        q=q,
        level=level,
        target_kernels=[knl],
        kkw={"mu": mu},
        dtype=np.dtype(np.float64),
        tag="sym_reg_stokes01",
    )
    ti = _make_tree_indep(ctx, knl, [knl])
    w_csr = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        lambda *_: 4,
        tbl_dict,
        q,
        kernel_extra_kwargs={"mu": mu},
        list1_extra_kwargs={"list1_backend": "loopy"},
        pde_conforming=False,
    )
    f_ones = cla.to_device(queue, np.ones(pts_np.shape[1], dtype=np.float64))
    l1_out, _ = w_csr.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        w_csr.reorder_sources(f_ones),
    )
    pot_user = w_csr.reorder_potentials(l1_out)[0].get(queue)

    # Interior box [-0.5, 0]^2 has List 1 neighborhood [-1, 0.5]^2.
    # For constant density f=1, G_{01}(x-y) = -dx*dy/(4*pi*mu*r^2) is odd-odd around (-0.25, -0.25).
    in_box = (pts_np[0] > -0.5) & (pts_np[0] < 0.0) & (pts_np[1] > -0.5) & (pts_np[1] < 0.0)
    # Split [-1, 0.5]^2 at (x0, x1) into 4 sub-rectangles so the singularity sits at
    # corners only and polar/Gauss quadrature is high-order accurate.
    t24, w24 = np.polynomial.legendre.leggauss(24)

    def _subrect_quad(a, b):
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        return mid + half * t24, half * w24

    exact_vals = []
    for x0, x1 in pts_np[:, in_box].T:
        val = 0.0
        for ax_lo, ax_hi in [(-1.0, x0), (x0, 0.5)]:
            yx, wx = _subrect_quad(ax_lo, ax_hi)
            for ay_lo, ay_hi in [(-1.0, x1), (x1, 0.5)]:
                yy, wy = _subrect_quad(ay_lo, ay_hi)
                Y0, Y1 = np.meshgrid(yx, yy, indexing="ij")
                W = np.multiply.outer(wx, wy)
                dx, dy = x0 - Y0, x1 - Y1
                val += float(np.sum(W * (-1.0 / (4.0 * np.pi * mu)) * (dx * dy / (dx * dx + dy * dy))))
        exact_vals.append(val)
    exact_vals = np.asarray(exact_vals)
    box_vals = pot_user[in_box]
    rel_err = float(np.linalg.norm(box_vals - exact_vals)) / float(
        np.linalg.norm(exact_vals)
    )
    assert rel_err < 1e-4
    # Verify exact odd-odd antisymmetry about box center (-0.25, -0.25)
    box_pts = pts_np[:, in_box]
    xi_1d, _, _, _ = _build_1d_gl_to_cheb(q)
    x_nodes = -0.25 + 0.5 * xi_1d
    grid_vals = np.empty((q, q), dtype=np.float64)
    for k_pt in range(box_vals.size):
        ix = int(np.argmin(np.abs(x_nodes - box_pts[0, k_pt])))
        iy = int(np.argmin(np.abs(x_nodes - box_pts[1, k_pt])))
        grid_vals[ix, iy] = box_vals[k_pt]
    assert np.max(np.abs(grid_vals + grid_vals[::-1, :])) < 1e-13
    assert np.max(np.abs(grid_vals + grid_vals[:, ::-1])) < 1e-13


# ---------------------------------------------------------------------------
# 3. End-to-end FMM tests: Biharmonic 2D/3D
# ---------------------------------------------------------------------------


def _exact_biharmonic_gaussian(dim: int, pts: np.ndarray, alpha: float = 24.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (
        16.0 * (alpha**4) * (r2**2)
        - 16.0 * (dim + 2) * (alpha**3) * r2
        + 4.0 * dim * (dim + 2) * (alpha**2)
    ) * u
    du_dx = (-2.0 * alpha * pts[0]) * u
    return f, u, du_dx


def test_biharmonic_2d_with_derivative_end_to_end(
    fp64_queue, tmp_path, _extra_pde_geom_cache
):
    queue = fp64_queue
    ctx = queue.context
    q, level = 6, 4
    base = sk.BiharmonicKernel(2)
    tknls = [base, sk.AxisTargetDerivative(0, base)]
    pts_np, w_np, _, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=2,
        q=q,
        level=level,
        target_kernels=tknls,
        kkw={},
        dtype=np.dtype(np.float64),
        tag="bih2d",
        geom_cache=_extra_pde_geom_cache,
    )
    f_np, u_ex, dux_ex = _exact_biharmonic_gaussian(2, pts_np, alpha=26.0)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_tree_indep(ctx, base, tknls)
    l2o = lambda *_: 8
    w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.float64, l2o, tbl_dict, q, pde_conforming=False)
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None
    assert w_gpu._pde_conforming_engine is not None

    u_pde = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev
    )
    u_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)

    u_num, dux_num = u_pde[0].get(queue), u_pde[1].get(queue)
    u_base, dux_base = u_ref[0].get(queue), u_ref[1].get(queue)
    assert np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex) < 5e-4
    assert np.linalg.norm(dux_num - dux_ex) / np.linalg.norm(dux_ex) < 1e-3
    assert np.linalg.norm(u_num - u_base) / np.linalg.norm(u_base) < 5e-4
    assert np.linalg.norm(dux_num - dux_base) / np.linalg.norm(dux_base) < 1e-3


def test_biharmonic_2d_muted_stripping_does_not_change_the_potential(
    fp64_queue, shared_table_cache
):
    """Order 9 is the first that mutes fourth-order bubbles; the values must match."""
    queue = fp64_queue
    q = 9
    knl = sk.BiharmonicKernel(2)
    mesh = MeshGen2D(q, 3, a=-0.5, b=0.5, queue=queue)
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, 2, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([ax.get(queue) for ax in q_pts], axis=0)
    f = np.cos(20.0 * (np.array([0.6, 0.8]) @ pts) + 0.3)
    f_dev = cla.to_device(queue, f)
    sw_dev = cla.to_device(queue, f * q_w.get(queue))
    table = shared_table_cache(
        2, repr(knl), q, source_box_level=tree.nlevels - 1, queue=queue, sumpy_knl=knl
    )
    ti = _make_tree_indep(queue.context, knl, [knl])
    pots = []
    for strip in (True, False):
        wrangler = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, lambda *_: 6, table, q,
            pde_conforming=PDEConformingConfig(strip_muted=strip),
        )
        assert wrangler._pde_conforming_active()
        assert (wrangler._pde_conforming_engine.n_src < q**2) == strip
        pots.append(
            drive_volume_fmm(trav, wrangler, sw_dev, f_dev, list1_only=True)[0].get(queue)
        )
    diff = np.max(np.abs(pots[0] - pots[1])) / np.max(np.abs(pots[1]))
    assert diff < 1e-12, f"{diff:.2e}"


def test_biharmonic_3d_end_to_end(fp64_queue, tmp_path, _extra_pde_geom_cache):
    from scipy.special import erf

    queue = fp64_queue
    ctx = queue.context
    q, level = 5, 3
    base = sk.BiharmonicKernel(3)
    pts_np, w_np, _, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=3,
        q=q,
        level=level,
        target_kernels=[base],
        kkw={},
        dtype=np.dtype(np.float64),
        tag="bih3d",
        geom_cache=_extra_pde_geom_cache,
    )
    # Exact free-space 3D biharmonic potential for smooth Gaussian source f = exp(-alpha r^2):
    # u(r) = -exp(-a r^2)/(8 a^2) - (sqrt(pi)/(8 a^(3/2))) * (r + 1/(2 a r)) * erf(sqrt(a) r)
    alpha = 16.0
    r2 = np.sum(pts_np * pts_np, axis=0)
    r = np.sqrt(r2)
    f_np = np.exp(-alpha * r2)
    u_ex = -f_np / (8.0 * alpha**2) - (
        np.sqrt(np.pi) / (8.0 * alpha**1.5)
    ) * (r + 1.0 / (2.0 * alpha * r)) * erf(np.sqrt(alpha) * r)

    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_tree_indep(ctx, base, [base])
    l2o = lambda *_: 5
    w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.float64, l2o, tbl_dict, q, pde_conforming=False)
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    u_pde = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev
    )
    u_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)
    u_num = u_pde[0].get(queue)
    u_base = u_ref[0].get(queue)
    assert np.linalg.norm(u_num - u_base) / np.linalg.norm(u_base) < 1e-4
    assert np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex) < 1e-3


# ---------------------------------------------------------------------------
# 4. End-to-end FMM tests: Stokeslet 2D (vector + div-free) & 3D
# ---------------------------------------------------------------------------


def test_stokeslet_2d_vector_and_derivatives_end_to_end(
    fp64_queue, tmp_path, _extra_pde_geom_cache
):
    queue = fp64_queue
    ctx = queue.context
    q, level = 6, 4
    mu = 1.5
    alpha = 26.0
    kkw = {"mu": mu}

    key = (2, q, level)
    if key in _extra_pde_geom_cache:
        pts_np, w_np, tree, trav = _extra_pde_geom_cache[key]
    else:
        mesh = MeshGen2D(q, level, a=-1.0, b=1.0, queue=queue)
        q_pts, q_w, tree, trav = build_geometry_info(
            ctx, queue, 2, q, mesh, a=-1.0, b=1.0
        )
        pts_np = np.stack([q_pts[0].get(queue), q_pts[1].get(queue)], axis=0)
        w_np = q_w.get(queue)
        _extra_pde_geom_cache[key] = (pts_np, w_np, tree, trav)
    leaf_level = int(tree.nlevels) - 1

    x, y = pts_np[0], pts_np[1]
    r2 = x * x + y * y
    psi = np.exp(-alpha * r2)
    ux_ex = -2.0 * alpha * y * psi
    uy_ex = 2.0 * alpha * x * psi
    lap_fac = 8.0 * (alpha**2) * (2.0 - alpha * r2) * psi
    fx_np = mu * y * lap_fac
    fy_np = -mu * x * lap_fac
    forces = [
        (cla.to_device(queue, fx_np), cla.to_device(queue, fx_np * w_np)),
        (cla.to_device(queue, fy_np), cla.to_device(queue, fy_np * w_np)),
    ]

    cfg = DuffyBuildConfig(radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=25)
    tm = NearFieldInteractionTableManager(str(tmp_path / "stokes2d.sqlite"), root_extent=2.0, queue=queue)
    l2o = lambda *_: 7

    def build_pair(base, tknls):
        tbl_dict = {}
        for tk in tknls:
            tbl, _ = tm.get_table(
                2, repr(tk), q_order=q, sumpy_knl=tk, source_box_level=leaf_level,
                queue=queue, build_config=cfg, **kkw,
            )
            tbl_dict[repr(tk)] = tbl
        ti = _make_tree_indep(ctx, base, tknls)
        w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.float64, l2o, tbl_dict, q, kernel_extra_kwargs=kkw, pde_conforming=False)
        w_cpu = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, l2o, tbl_dict, q,
            kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="cpu"),
        )
        w_gpu = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, l2o, tbl_dict, q,
            kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="gpu"),
        )
        assert w_cpu._pde_conforming_engine is not None
        return w_ref, w_cpu, w_gpu

    u_num = [np.zeros_like(ux_ex), np.zeros_like(uy_ex)]
    du_diag = [np.zeros_like(ux_ex), np.zeros_like(uy_ex)]

    # Diagonal blocks (0, 0) and (1, 1) with derivative targets
    for ic in range(2):
        base = sk.StokesletKernel(2, ic, ic)
        w_ref, w_cpu, w_gpu = build_pair(base, [base, sk.AxisTargetDerivative(ic, base)])
        f_dev, sw_dev = forces[ic]
        if ic == 0:
            out = _assert_isolated_p2m_l2p_and_gpu_parity(
                queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev, check_gpu_full_solve=False
            )
            out_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)
            assert np.linalg.norm(out[0].get(queue) - out_ref[0].get(queue)) / np.linalg.norm(out_ref[0].get(queue)) < 1e-3
        else:
            out = drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)
        u_num[ic] += out[0].get(queue)
        du_diag[ic] += out[1].get(queue)

    # Off-diagonal symmetric block (0, 1) with both dx and dy targets
    g01 = sk.StokesletKernel(2, 0, 1)
    w_ref, w_cpu, w_gpu = build_pair(
        g01, [g01, sk.AxisTargetDerivative(0, g01), sk.AxisTargetDerivative(1, g01)]
    )
    out_fy = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue,
        trav,
        w_ref,
        w_cpu,
        w_gpu,
        forces[1][0],
        forces[1][1],
        check_gpu_full_solve=False,
    )
    out_fy_ref = drive_volume_fmm(trav, w_ref, forces[1][1], forces[1][0])
    assert np.linalg.norm(out_fy[0].get(queue) - out_fy_ref[0].get(queue)) / np.linalg.norm(out_fy_ref[0].get(queue)) < 2e-3
    u_num[0] += out_fy[0].get(queue)
    du_diag[0] += out_fy[1].get(queue)

    out_fx = drive_volume_fmm(trav, w_cpu, forces[0][1], forces[0][0])
    u_num[1] += out_fx[0].get(queue)
    du_diag[1] += out_fx[2].get(queue)

    u_ex_vec = np.concatenate([ux_ex, uy_ex])
    u_num_vec = np.concatenate([u_num[0], u_num[1]])
    assert np.linalg.norm(u_num_vec - u_ex_vec) / np.linalg.norm(u_ex_vec) < 1e-3
    div_u = du_diag[0] + du_diag[1]
    grad_scale = np.linalg.norm(du_diag[0]) + np.linalg.norm(du_diag[1])
    assert np.linalg.norm(div_u) / grad_scale < 1e-10


@pytest.mark.parametrize(("icomp", "jcomp"), [(0, 0), (0, 1)])
def test_stokeslet_3d_end_to_end(
    fp64_queue, tmp_path, _extra_pde_geom_cache, icomp: int, jcomp: int
):
    queue = fp64_queue
    ctx = queue.context
    q, level = 4, 2
    mu = 1.5
    kkw = {"mu": mu}
    base = sk.StokesletKernel(3, icomp, jcomp)
    pts_np, w_np, _, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=3,
        q=q,
        level=level,
        target_kernels=[base],
        kkw=kkw,
        dtype=np.dtype(np.float64),
        tag=f"stokes3d_{icomp}{jcomp}",
        geom_cache=_extra_pde_geom_cache,
    )
    f_np = np.exp(-3.0 * np.sum(pts_np * pts_np, axis=0))
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_tree_indep(ctx, base, [base])
    l2o = lambda *_: 5
    w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.float64, l2o, tbl_dict, q, kernel_extra_kwargs=kkw, pde_conforming=False)
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    u_pde = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev, check_gpu_full_solve=False
    )
    u_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)
    u_num, u_base = u_pde[0].get(queue), u_ref[0].get(queue)
    assert np.linalg.norm(u_num - u_base) / np.linalg.norm(u_base) < 5e-2


# ---------------------------------------------------------------------------
# 5. End-to-end FMM tests: 2D Elasticity (Navier-Cauchy) & 2D Stresslet
# ---------------------------------------------------------------------------


def test_elasticity_2d_navier_cauchy_end_to_end(
    fp64_queue, tmp_path, _extra_pde_geom_cache
):
    queue = fp64_queue
    ctx = queue.context
    q, level = 5, 4
    mu, nu = 1.5, 0.3
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    alpha = 26.0
    kkw = {"mu": mu, "nu": nu}

    key = (2, q, level)
    if key in _extra_pde_geom_cache:
        pts_np, w_np, tree, trav = _extra_pde_geom_cache[key]
    else:
        mesh = MeshGen2D(q, level, a=-1.0, b=1.0, queue=queue)
        q_pts, q_w, tree, trav = build_geometry_info(
            ctx, queue, 2, q, mesh, a=-1.0, b=1.0
        )
        pts_np = np.stack([q_pts[0].get(queue), q_pts[1].get(queue)], axis=0)
        w_np = q_w.get(queue)
        _extra_pde_geom_cache[key] = (pts_np, w_np, tree, trav)
    leaf_level = int(tree.nlevels) - 1

    # Purely irrotational displacement u = grad(exp(-alpha r^2)) => curl u = 0,
    # so mu Delta u + (lam + mu) grad(div u) = (lam + 2 mu) Delta u = f.
    x, y = pts_np[0], pts_np[1]
    r2 = x * x + y * y
    phi = np.exp(-alpha * r2)
    ux_ex = -2.0 * alpha * x * phi
    uy_ex = -2.0 * alpha * y * phi
    lap_fac = 8.0 * (alpha**2) * (2.0 - alpha * r2) * phi
    fx_np = (lam + 2.0 * mu) * x * lap_fac
    fy_np = (lam + 2.0 * mu) * y * lap_fac
    forces = [
        (cla.to_device(queue, fx_np), cla.to_device(queue, fx_np * w_np)),
        (cla.to_device(queue, fy_np), cla.to_device(queue, fy_np * w_np)),
    ]

    cfg = DuffyBuildConfig(radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=25)
    tm = NearFieldInteractionTableManager(str(tmp_path / "elast2d.sqlite"), root_extent=2.0, queue=queue)
    l2o = lambda *_: 7

    u_num = [np.zeros_like(ux_ex), np.zeros_like(uy_ex)]
    for ic, jc in [(0, 0), (1, 1), (0, 1)]:
        base = sk.ElasticityKernel(2, ic, jc)
        tbl, _ = tm.get_table(
            2, repr(base), q_order=q, sumpy_knl=base, source_box_level=leaf_level,
            queue=queue, build_config=cfg, **kkw,
        )
        tbl_dict = {repr(base): tbl}
        ti = _make_tree_indep(ctx, base, [base])
        w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.float64, l2o, tbl_dict, q, kernel_extra_kwargs=kkw, pde_conforming=False)
        w_cpu = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, l2o, tbl_dict, q,
            kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="cpu"),
        )
        w_gpu = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, l2o, tbl_dict, q,
            kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="gpu"),
        )
        assert w_cpu._pde_conforming_engine is not None
        if (ic, jc) == (0, 0):
            out = _assert_isolated_p2m_l2p_and_gpu_parity(
                queue,
                trav,
                w_ref,
                w_cpu,
                w_gpu,
                forces[0][0],
                forces[0][1],
                check_gpu_full_solve=False,
            )
            out_ref = drive_volume_fmm(trav, w_ref, forces[0][1], forces[0][0])
            assert np.linalg.norm(out[0].get(queue) - out_ref[0].get(queue)) / np.linalg.norm(out_ref[0].get(queue)) < 2e-3
            u_num[0] += out[0].get(queue)
        elif (ic, jc) == (1, 1):
            out = drive_volume_fmm(trav, w_cpu, forces[1][1], forces[1][0])
            u_num[1] += out[0].get(queue)
        else:
            out_fy = _assert_isolated_p2m_l2p_and_gpu_parity(
                queue,
                trav,
                w_ref,
                w_cpu,
                w_gpu,
                forces[1][0],
                forces[1][1],
                check_gpu_full_solve=False,
            )
            out_fy_ref = drive_volume_fmm(trav, w_ref, forces[1][1], forces[1][0])
            assert np.linalg.norm(out_fy[0].get(queue) - out_fy_ref[0].get(queue)) / np.linalg.norm(out_fy_ref[0].get(queue)) < 5e-3
            u_num[0] += out_fy[0].get(queue)
            u_num[1] += drive_volume_fmm(trav, w_cpu, forces[0][1], forces[0][0])[0].get(queue)

    u_ex_vec = np.concatenate([ux_ex, uy_ex])
    u_num_vec = np.concatenate([u_num[0], u_num[1]])
    assert np.linalg.norm(u_num_vec - u_ex_vec) / np.linalg.norm(u_ex_vec) < 5e-3


def test_stresslet_2d_end_to_end(fp64_queue, tmp_path):
    queue = fp64_queue
    ctx = queue.context
    q, level = 5, 3
    kkw = {"mu": 1.5}
    base = sk.StressletKernel(2, 0, 0, 1)
    pts_np, w_np, _, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=2,
        q=q,
        level=level,
        target_kernels=[base],
        kkw=kkw,
        dtype=np.dtype(np.float64),
        tag="stress2d",
    )
    f_np = np.exp(-6.0 * np.sum(pts_np * pts_np, axis=0))
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_tree_indep(ctx, base, [base])
    l2o = lambda *_: 6
    w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.float64, l2o, tbl_dict, q, kernel_extra_kwargs=kkw, pde_conforming=False)
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    u_pde = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev, check_gpu_full_solve=False
    )
    u_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)
    assert np.linalg.norm(u_pde[0].get(queue) - u_ref[0].get(queue)) / np.linalg.norm(u_ref[0].get(queue)) < 5e-3


# ---------------------------------------------------------------------------
# 6. End-to-end FMM tests: 2D Brinkmanlet
# ---------------------------------------------------------------------------


def test_brinkmanlet_2d_end_to_end(fp64_queue, tmp_path):
    queue = fp64_queue
    ctx = queue.context
    q, level = 5, 3
    kkw = {"mu": 1.7, "k": 1.3}
    base = sk.BrinkmanletKernel(2, 0, 0)
    pts_np, w_np, _, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=2,
        q=q,
        level=level,
        target_kernels=[base],
        kkw=kkw,
        dtype=np.dtype(np.complex128),
        tag="brink2d_00",
    )
    f_np = np.exp(-6.0 * np.sum(pts_np * pts_np, axis=0)).astype(np.complex128)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_tree_indep(ctx, base, [base])
    l2o = lambda *_: 3
    w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.complex128, l2o, tbl_dict, q, kernel_extra_kwargs=kkw, pde_conforming=False)
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw, pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    u_pde = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev, check_gpu_full_solve=False
    )
    u_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)
    assert np.linalg.norm(u_pde[0].get(queue) - u_ref[0].get(queue)) / np.linalg.norm(u_ref[0].get(queue)) < 5e-4


# ---------------------------------------------------------------------------
# 7. End-to-end FMM tests: 3D Maxwell curl-of-Helmholtz + multi-source P2M
# ---------------------------------------------------------------------------


def test_maxwell_3d_curl_of_helmholtz_and_multi_source_p2m(
    fp64_queue, tmp_path, _extra_pde_geom_cache
):
    queue = fp64_queue
    ctx = queue.context
    q, level = 5, 3
    k_val = 1.2
    alpha = 8.0
    kkw = {"k": k_val}
    h3 = sk.HelmholtzKernel(3)
    dy_h = sk.AxisTargetDerivative(1, h3)
    dz_h = sk.AxisTargetDerivative(2, h3)
    tknls = [dy_h, dz_h]

    pts_np, w_np, _, trav, tbl_dict = _build_mesh_and_tables(
        ctx,
        queue,
        tmp_path,
        dim=3,
        q=q,
        level=level,
        target_kernels=tknls,
        kkw=kkw,
        dtype=np.dtype(np.complex128),
        tag="maxwell3d_curl",
        geom_cache=_extra_pde_geom_cache,
    )

    # Manufactured vector potential A = (exp(-alpha r^2), 0, 0),
    # J_x = (-Delta - k^2) A_x => curl(G_k * (J_x, 0, 0)) = (0, d_z A_x, -d_y A_x).
    r2 = np.sum(pts_np * pts_np, axis=0)
    ax = np.exp(-alpha * r2)
    jx = ((6.0 * alpha - 4.0 * (alpha**2) * r2 - k_val**2) * ax).astype(np.complex128)
    dy_ax_ex = (-2.0 * alpha * pts_np[1] * ax).astype(np.complex128)
    dz_ax_ex = (-2.0 * alpha * pts_np[2] * ax).astype(np.complex128)
    f_dev = cla.to_device(queue, jx)
    sw_dev = cla.to_device(queue, jx * w_np)

    ti = _make_tree_indep(ctx, h3, tknls)
    l2o = lambda *_: 5
    w_ref = FPNDSumpyExpansionWrangler(ti, queue, trav, np.complex128, l2o, tbl_dict, q, kernel_extra_kwargs=kkw, pde_conforming=False)
    # With strip_muted=False, isolated P2M matches Sumpy's truncated multipole order to < 1e-13
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(strip_muted=False, transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(strip_muted=False, transform="gpu"),
    )
    w_default = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=True,
    )
    assert w_cpu._pde_conforming_engine is not None
    assert w_default._pde_conforming_engine is not None

    out_pde = _assert_isolated_p2m_l2p_and_gpu_parity(
        queue, trav, w_ref, w_cpu, w_gpu, f_dev, sw_dev
    )
    out_def = drive_volume_fmm(trav, w_default, sw_dev, f_dev)
    out_ref = drive_volume_fmm(trav, w_ref, sw_dev, f_dev)

    dy_num, dz_num = out_pde[0].get(queue), out_pde[1].get(queue)
    dy_def, dz_def = out_def[0].get(queue), out_def[1].get(queue)
    dy_base, dz_base = out_ref[0].get(queue), out_ref[1].get(queue)
    # curl(G_k * J) = (0, dz A_x, -dy A_x)
    curl_num = np.concatenate([dz_num, -dy_num])
    curl_def = np.concatenate([dz_def, -dy_def])
    curl_ex = np.concatenate([dz_ax_ex, -dy_ax_ex])
    curl_base = np.concatenate([dz_base, -dy_base])
    assert np.linalg.norm(curl_num - curl_base) / np.linalg.norm(curl_base) < 1e-2
    assert np.linalg.norm(curl_num - curl_ex) / np.linalg.norm(curl_ex) < 1e-2
    assert np.linalg.norm(curl_def - curl_ex) / np.linalg.norm(curl_ex) < 1e-2

    # Multi-source-component (ns = 2) P2M: source_kernels = [d_{y'} G_k, d_{z'} G_k]
    dsy_h = sk.AxisSourceDerivative(1, h3)
    dsz_h = sk.AxisSourceDerivative(2, h3)
    ti_ms = _make_tree_indep(
        ctx, h3, [h3], source_kernels=[dsy_h, dsz_h], strength_usage=[0, 1]
    )
    # Reuse an already-built 3D complex table for wrangler init (P2M never reads it)
    tbl_h3 = {repr(h3): next(iter(tbl_dict.values()))}
    w_ms_ref = FPNDSumpyExpansionWrangler(
        ti_ms, queue, trav, np.complex128, l2o, tbl_h3, q, kernel_extra_kwargs=kkw, pde_conforming=False
    )
    w_ms_pde = FPNDSumpyExpansionWrangler(
        ti_ms,
        queue,
        trav,
        np.complex128,
        l2o,
        tbl_h3,
        q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(strip_muted=False),
    )
    assert w_ms_pde._pde_conforming_engine is not None

    rng = np.random.default_rng(77)
    s0 = (rng.normal(size=pts_np.shape[1]) + 1j * rng.normal(size=pts_np.shape[1])) * w_np
    s1 = (rng.normal(size=pts_np.shape[1]) + 1j * rng.normal(size=pts_np.shape[1])) * w_np
    sw_ms = obj_array_1d([
        w_ms_ref.reorder_sources(cla.to_device(queue, s0)),
        w_ms_ref.reorder_sources(cla.to_device(queue, s1)),
    ])
    mp_ms_ref, _ = w_ms_ref.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, sw_ms
    )
    mp_ms_pde, _ = w_ms_pde.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, sw_ms
    )
    mr, mp = mp_ms_ref.get(queue), mp_ms_pde.get(queue)
    assert np.linalg.norm(mp - mr) / np.linalg.norm(mr) < 1e-13


def test_complex_real_declared_material_params_rejected():
    """Sumpy real-declared parameters (mu, nu, Brinkman k) reject complex values."""
    from volumential.fmm.pde_conforming.config import _parse_pde_kernel

    assert _parse_pde_kernel(sk.StokesletKernel(2, 0, 0), {"mu": 1.0 + 0.1j}) is None
    assert _parse_pde_kernel(sk.StokesletKernel(2, 0, 0), {"mu": 1.5}) is not None
    assert _parse_pde_kernel(sk.StokesletKernel(2, 0, 0), {"mu": 1.5 + 0.0j}) is not None
    assert (
        _parse_pde_kernel(sk.ElasticityKernel(2, 0, 0), {"mu": 1.0, "nu": 0.25 + 0.1j})
        is None
    )
    assert (
        _parse_pde_kernel(sk.ElasticityKernel(2, 0, 0), {"mu": 1.0 + 0.1j, "nu": 0.25})
        is None
    )
    assert _parse_pde_kernel(sk.StressletKernel(2, 0, 0, 0), {"mu": 1.0 + 0.2j}) is None
    assert (
        _parse_pde_kernel(sk.BrinkmanletKernel(2, 0, 0), {"mu": 1.0, "k": 1.5 + 0.2j})
        is None
    )
    assert (
        _parse_pde_kernel(sk.BrinkmanletKernel(2, 0, 0), {"mu": 1.0 + 0.2j, "k": 1.5})
        is None
    )
    assert (
        _parse_pde_kernel(sk.BrinkmanletKernel(2, 0, 0), {"mu": 1.0, "k": 1.5})
        is not None
    )


def test_tensor_table_cache_invalidates_unversioned_preupgrade_row(fp64_queue, tmp_path):
    """Pre-upgrade compact tensor tables without tensor_symmetry_version trigger rebuild."""
    import sqlite3

    db_path = str(tmp_path / "nft_tensor_version.sqlite")
    knl = sk.StokesletKernel(2, 0, 1)
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=8, radial_quad_order=21
    )

    tm = NearFieldInteractionTableManager(db_path, root_extent=2.0, queue=fp64_queue)
    tbl1, recomputed1 = tm.get_table(
        2, repr(knl), 3, sumpy_knl=knl, mu=1.0, queue=fp64_queue, build_config=cfg
    )
    assert recomputed1
    assert tbl1.is_built

    # Verify normal cached reload hits cache
    _, recomputed2 = tm.get_table(
        2, repr(knl), 3, sumpy_knl=knl, mu=1.0, queue=fp64_queue, build_config=cfg
    )
    assert not recomputed2

    # Simulate a pre-upgrade SQLite cache row lacking tensor_symmetry_version
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM nearfield_cache_kwargs WHERE key = 'tensor_symmetry_version'"
        )
        conn.commit()

    # Read-only manager reports unavailability / rebuild required
    tm_ro = NearFieldInteractionTableManager(
        db_path, root_extent=2.0, queue=fp64_queue, read_only=True
    )
    with pytest.raises(RuntimeError, match="read-only"):
        tm_ro.get_table(
            2, repr(knl), 3, sumpy_knl=knl, mu=1.0, queue=fp64_queue, build_config=cfg
        )

    # Writable manager treats it as a cache miss and rebuilds cleanly
    tbl3, recomputed3 = tm.get_table(
        2, repr(knl), 3, sumpy_knl=knl, mu=1.0, queue=fp64_queue, build_config=cfg
    )
    assert recomputed3
    assert tbl3.is_built


def test_biharmonic_noncanonical_far_field_weights_preserves_bare_density(
    fp64_queue, tmp_path
):
    """Non-canonical far-field weights must not corrupt List 1's bare density."""
    ctx = fp64_queue.context
    knl = sk.BiharmonicKernel(2)
    q, level = 4, 3
    pts_np, w_np, _tree, trav, tables = _build_mesh_and_tables(
        ctx,
        fp64_queue,
        tmp_path,
        dim=2,
        q=q,
        level=level,
        target_kernels=[knl],
        kkw={},
        dtype=np.dtype(np.float64),
        tag="bih_nc",
    )
    x, y = pts_np[0], pts_np[1]
    f_np = np.exp(-8.0 * (x**2 + y**2))
    ti = _make_tree_indep(ctx, knl, [knl])
    l2o = lambda *args: 6

    w_ref = FPNDSumpyExpansionWrangler(
        ti, fp64_queue, trav, np.float64, l2o, tables, q, pde_conforming=False
    )
    w_pde = FPNDSumpyExpansionWrangler(
        ti, fp64_queue, trav, np.float64, l2o, tables, q, pde_conforming=True
    )
    assert w_pde._pde_conforming_engine is not None

    f_dev = cla.to_device(fp64_queue, np.ascontiguousarray(f_np, dtype=np.float64))
    noncanon_sw_dev = cla.to_device(
        fp64_queue, np.ascontiguousarray(2.0 * f_np * w_np, dtype=np.float64)
    )
    u_ref = drive_volume_fmm(trav, w_ref, noncanon_sw_dev, f_dev)[0].get(fp64_queue)
    u_pde = drive_volume_fmm(trav, w_pde, noncanon_sw_dev, f_dev)[0].get(fp64_queue)
    rel_diff = np.linalg.norm(u_pde - u_ref) / np.linalg.norm(u_ref)
    assert rel_diff < 5e-3, f"non-canonical weights biharmonic diff={rel_diff:.3e}"
