# SPDX-License-Identifier: MIT
"""1D Jacobi--Anger Bessel M2L, 2-sphere SVD M2L, and M2M dispatch policy."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv

from volumential.fmm.taylor_m2l.basis import (
    ParsedTaylorKernel,
    eval_kernel_direct,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators,
    _pack_bessel_t2e_e2t_tables,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDConePairOps,
    SVDOperators,
    _canonical_quadrant_offsets,
    _compress_cone_pair_svd,
    build_taylor_quadrature,
)
from volumential.fmm.taylor_m2l.rsr_m2m._cyclic_ops import (
    _cyclic_mid_padding,
    _mode_indices_for_m_cs,
    _p_tilde_table,
)
from volumential.fmm.taylor_m2l.rsr_m2m._so3_basis import (
    _COLLOC_RADII,
    _SHIFT_RADII,
    AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD,
    AUTO_RSR_ORDER_THRESHOLD,
    SO3BasisSpec,
    _build_so3_basis_cached,
    _eval_basis_radial,
    _quantize_param,
    build_so3_basis,
    eval_so3_basis,
)
from volumential.fmm.taylor_m2l.rsr_m2m._wigner import _build_so3_axis_swaps_cached


@lru_cache(maxsize=64)
def _build_so3_bessel_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
) -> LegendreBesselExpOperators:
    """Build and cache :class:`LegendreBesselExpOperators` in :class:`SO3BasisSpec`.

    Uses exact 1D Jacobi--Anger radial-polar quadrature (zero FFT, exact
    :math:`L_z` decoupling for 3D Laplace, 3D Yukawa, AND 3D Biharmonic, zero
    ``±z`` pre/post transforms, and :math:`O(p^3)` orthogonal Wigner axis swaps).
    """
    p = int(order)
    if kind not in ("laplace", "yukawa", "biharmonic"):
        raise ValueError(
            f"SO(3) Bessel exponential M2L supports laplace/yukawa/biharmonic, "
            f"got {kind!r}"
        )
    pde_order = 4 if kind == "biharmonic" else 2
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    basis = build_so3_basis(p, kind=kind, param_b=kb)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=3)
    n_lam = rule.n_lam
    n_modes = basis.n_modes
    is_bih = kind == "biharmonic"
    n_m = p + 1
    n_ch_p = 2 * n_m

    q_th = p + 14
    t_gl, w_gl = leggauss(q_th)
    r_arr_2 = np.array(_SHIFT_RADII, dtype=np.float64)

    r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
    r1 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64) if is_bih else None

    # Precompute P_tilde(l, m, t_gl) for each m
    pt_by_m = [_p_tilde_table(p, m, t_gl) for m in range(p + 1)]

    # Precompute radial basis values at _SHIFT_RADII and exact 1x1 / 2x2 inverses
    radial_inv: dict[int, np.ndarray] = {}
    for ell in range(p + 1):
        rv0 = _eval_basis_radial(basis, ell, 0, r_arr_2)
        if not is_bih or ell > p - 2:
            radial_inv[ell] = np.array(
                [[1.0 / max(float(np.dot(rv0, rv0)), 1e-300)]]
            )
        else:
            rv1 = _eval_basis_radial(basis, ell, 1, r_arr_2)
            g2 = np.array(
                [
                    [float(np.dot(rv0, rv0)), float(np.dot(rv0, rv1))],
                    [float(np.dot(rv1, rv0)), float(np.dot(rv1, rv1))],
                ],
                dtype=np.float64,
            )
            radial_inv[ell] = np.linalg.inv(g2)

    for j in range(n_lam):
        lj = float(rule.lam[j])
        sj = float(rule.s_decay[j])
        for m in range(p + 1):
            fac_m = (
                math.sqrt(2.0 * math.pi) if m == 0 else (2.0 * math.sqrt(math.pi))
            )
            sgn_m = (
                (1.0 if ((m >> 1) & 1) == 0 else -1.0)
                if (m & 1) == 0
                else (-1.0 if (((m - 1) >> 1) & 1) == 0 else 1.0)
            )
            scale_m = fac_m * sgn_m
            pt_m = pt_by_m[m]

            n_b0 = p - m + 1
            n_b1 = max(p - 2 - m + 1, 0) if is_bih else 0
            rhs0 = np.zeros(n_b0 + n_b1, dtype=np.float64)
            rhs1 = np.zeros(n_b0 + n_b1, dtype=np.float64) if is_bih else None

            for rad in _SHIFT_RADII:
                r_vec = np.array([rad], dtype=np.float64)
                rho = rad * np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
                z = rad * t_gl
                exp_z = np.exp(sj * z)
                jm_rho = jv(m, lj * rho)
                pw0 = exp_z * jm_rho * w_gl
                pw1 = ((-sj * z) * pw0) if is_bih else None

                for i_l, ell in enumerate(range(m, p + 1)):
                    v0 = (
                        float(_eval_basis_radial(basis, ell, 0, r_vec)[0])
                        * pt_m[i_l]
                    )
                    rhs0[i_l] += float(np.dot(v0, pw0))
                    if is_bih and rhs1 is not None and pw1 is not None:
                        rhs1[i_l] += float(np.dot(v0, pw1))
                    if is_bih and ell <= p - 2:
                        v1 = (
                            float(_eval_basis_radial(basis, ell, 1, r_vec)[0])
                            * pt_m[i_l]
                        )
                        i_b1 = n_b0 + (ell - m)
                        rhs0[i_b1] += float(np.dot(v1, pw0))
                        if rhs1 is not None and pw1 is not None:
                            rhs1[i_b1] += float(np.dot(v1, pw1))

            # Solve per-ell radial Gram system and scatter to cos/sin channels
            sol0 = np.empty(n_b0 + n_b1, dtype=np.float64)
            sol1 = np.empty(n_b0 + n_b1, dtype=np.float64) if is_bih else None
            for i_l, ell in enumerate(range(m, p + 1)):
                ginv = radial_inv[ell]
                if not is_bih or ell > p - 2:
                    sol0[i_l] = scale_m * float(ginv[0, 0]) * rhs0[i_l]
                    if is_bih and sol1 is not None and rhs1 is not None:
                        sol1[i_l] = scale_m * float(ginv[0, 0]) * rhs1[i_l]
                else:
                    i_b1 = n_b0 + (ell - m)
                    vec0 = ginv @ np.array([rhs0[i_l], rhs0[i_b1]])
                    sol0[i_l] = scale_m * float(vec0[0])
                    sol0[i_b1] = scale_m * float(vec0[1])
                    if is_bih and sol1 is not None and rhs1 is not None:
                        vec1 = ginv @ np.array([rhs1[i_l], rhs1[i_b1]])
                        sol1[i_l] = scale_m * float(vec1[0])
                        sol1[i_b1] = scale_m * float(vec1[1])

            for cs in (0,) if m == 0 else (0, 1):
                ch = cs * n_m + m
                ids_mc = _mode_indices_for_m_cs(basis, m, cs)
                r0[j, ch, ids_mc] = sol0
                if is_bih and r1 is not None and sol1 is not None:
                    r1[j, ch, ids_mc] = sol1

    mode_pz = ((basis.parities >> 2) & 1).astype(np.int32)
    mode_channels = [
        [int(basis.mode_cs[mu]) * n_m + int(basis.mode_m[mu])]
        for mu in range(n_modes)
    ]
    (
        w_ev0,
        w_od0,
        w_ev1,
        w_od1,
        idx_ev,
        idx_od,
        e2t_w0,
        e2t_w1,
        e2t_ch,
        e2t_pz_sgn,
    ) = _pack_bessel_t2e_e2t_tables(r0, r1, mode_pz, mode_channels, n_ch_p, n_modes)

    # Zero pre/post transform on +-z; orthogonal O(p^3) Wigner swaps on +-y, +-x!
    w_z2y, w_z2x, _, _ = _build_so3_axis_swaps_cached(p, pde_order)
    pre_mats: tuple[np.ndarray | None, ...] = (None, w_z2y, w_z2x)
    post_mats: tuple[np.ndarray | None, ...] = (None, w_z2y.T, w_z2x.T)
    pre_vals: list[np.ndarray | None] = []
    pre_cols: list[np.ndarray | None] = []
    post_vals: list[np.ndarray | None] = []
    post_cols: list[np.ndarray | None] = []
    for ax, (pm, qm) in enumerate(zip(pre_mats, post_mats, strict=True)):
        if pm is None:
            pre_vals.append(None)
            pre_cols.append(None)
        else:
            pv, pc = pack_sparse_block_verified(
                pm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"so3_pre_ax{ax}",
            )
            pv.setflags(write=False)
            pc.setflags(write=False)
            pre_vals.append(pv)
            pre_cols.append(pc)
        if qm is None:
            post_vals.append(None)
            post_cols.append(None)
        else:
            qv, qc = pack_sparse_block_verified(
                qm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"so3_post_ax{ax}",
            )
            qv.setflags(write=False)
            qc.setflags(write=False)
            post_vals.append(qv)
            post_cols.append(qc)

    if kind in ("laplace", "yukawa"):
        global_scale = 1.0 / (4.0 * math.pi * box_extent_key)
        monopole_const = 0.0
    else:
        global_scale = -box_extent_key / (8.0 * math.pi)
        monopole_const = rule.bih_const_c

    # Monopole mode 0 is B_0(u) = val0 = c0[0] / sqrt(4*pi). Engine multiplies
    # by global_scale * monopole_const * (monopole_b_norm**2); we need
    # B_0(v) * L_0 = global_scale * C * sum(w), i.e., L_0 = C * M_0 / val0^2,
    # hence monopole_b_norm = 1 / val0.
    val0 = float(basis.radial_c0[0]) / math.sqrt(4.0 * math.pi)
    monopole_b_norm = 1.0 / max(val0, 1e-300)

    for arr in (w_ev0, w_od0, idx_ev, idx_od, e2t_w0, e2t_ch, e2t_pz_sgn):
        arr.setflags(write=False)
    for arr_opt in (w_ev1, w_od1, e2t_w1):
        if arr_opt is not None:
            arr_opt.setflags(write=False)

    return LegendreBesselExpOperators(
        basis=basis,  # type: ignore[arg-type]
        rule=rule,
        n_gamma=pde_order,
        n_m=n_m,
        use_lz_decoupling=True,
        w_ev0=w_ev0,
        w_od0=w_od0,
        w_ev1=w_ev1,
        w_od1=w_od1,
        idx_ev=idx_ev,
        idx_od=idx_od,
        e2t_w0=e2t_w0,
        e2t_w1=e2t_w1,
        e2t_ch=e2t_ch,
        e2t_pz_sgn=e2t_pz_sgn,
        pre_val_by_axis=tuple(pre_vals),
        pre_col_by_axis=tuple(pre_cols),
        post_val_by_axis=tuple(post_vals),
        post_col_by_axis=tuple(post_cols),
        global_scale=global_scale,
        monopole_b_norm=monopole_b_norm,
        monopole_const=float(monopole_const),
        dim=3,
    )


def build_so3_bessel_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    kappa: float = 0.0,
) -> LegendreBesselExpOperators:
    """Return cached 3D
    :class:`~volumential.fmm.taylor_m2l.legendre_basis.LegendreBesselExpOperators`
    in :class:`SO3BasisSpec`.
    """
    return _build_so3_bessel_exp_ops_cached(
        int(order),
        str(kind).strip().lower(),
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        0.0 if abs(float(kappa)) < 1e-14 else float(f"{float(kappa):.10g}"),
    )


@lru_cache(maxsize=128)
def _so3_collocation_nodes_and_pinv(
    order: int, kind: str, param_b_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build analytical orthogonal 2-sphere collocation nodes and exact
    pseudoinverse ``(pts, V_pinv)`` for :class:`SO3BasisSpec` (zero ``pinv``
    inversion, resonance-free for Helmholtz, strictly disjoint for List 2/3/4).
    """
    basis = _build_so3_basis_cached(order, kind, param_b_key)
    p = basis.order
    qt = p + 3
    qp = 2 * p + 3
    t_gl, wt = leggauss(qt)
    phi = np.arange(qp, dtype=np.float64) * (2.0 * math.pi / float(qp))
    wp = (2.0 * math.pi) / float(qp)
    tt, pp = np.meshgrid(t_gl, phi, indexing="ij")
    st = np.sqrt(np.maximum(1.0 - tt * tt, 0.0))
    u_sph = np.stack([st * np.cos(pp), st * np.sin(pp), tt], axis=-1).reshape(-1, 3)
    w_sph = (np.broadcast_to(wt[:, None], tt.shape) * wp).ravel()

    r1, r2 = _COLLOC_RADII
    pts = np.ascontiguousarray(np.vstack([r1 * u_sph, r2 * u_sph]), dtype=np.float64)
    w_all = np.concatenate([w_sph, w_sph])
    v_mat = eval_so3_basis(basis, pts)
    r_arr_2 = np.array(_COLLOC_RADII, dtype=np.float64)

    # Analytical V_pinv via exact spherical harmonic orthogonality!
    vw = v_mat.T * w_all[None, :]  # (n_modes, n_pts)
    v_pinv = np.empty_like(vw)
    if basis.pde_order == 2:
        for ell in range(p + 1):
            rv = _eval_basis_radial(basis, ell, 0, r_arr_2)
            inv_d = 1.0 / max(float(np.dot(rv, rv)), 1e-300)
            s0, s1 = ell * ell, (ell + 1) ** 2
            v_pinv[s0:s1] = inv_d * vw[s0:s1]
    else:
        b1_off = (p + 1) ** 2
        for ell in range(p + 1):
            rv0 = _eval_basis_radial(basis, ell, 0, r_arr_2)
            s0, s1 = ell * ell, (ell + 1) ** 2
            if ell <= p - 2:
                rv1 = _eval_basis_radial(basis, ell, 1, r_arr_2)
                g2 = np.array(
                    [
                        [float(np.dot(rv0, rv0)), float(np.dot(rv0, rv1))],
                        [float(np.dot(rv1, rv0)), float(np.dot(rv1, rv1))],
                    ],
                    dtype=np.float64,
                )
                ginv = np.linalg.inv(g2)
                t0, t1 = b1_off + ell * ell, b1_off + (ell + 1) ** 2
                v_pinv[s0:s1] = ginv[0, 0] * vw[s0:s1] + ginv[0, 1] * vw[t0:t1]
                v_pinv[t0:t1] = ginv[1, 0] * vw[s0:s1] + ginv[1, 1] * vw[t0:t1]
            else:
                inv_d = 1.0 / max(float(np.dot(rv0, rv0)), 1e-300)
                v_pinv[s0:s1] = inv_d * vw[s0:s1]

    v_pinv = np.ascontiguousarray(v_pinv, dtype=np.float64)
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


def build_so3_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    d_arr: np.ndarray,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact 3D M2L matrices ``T_all (M, n_modes, n_modes)`` in
    :class:`SO3BasisSpec` via analytical orthogonal 2-sphere collocation.
    """
    if parsed.dim != 3:
        raise ValueError(f"build_so3_m2l_matrices requires dim=3, got {parsed.dim}")
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    m_offs = int(d_f64.shape[0])
    pts, v_pinv = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    dt = np.complex128 if parsed.is_complex else np.float64
    t_all = np.empty((m_offs, basis.n_modes, basis.n_modes), dtype=dt)
    b_ext = float(box_extent)
    delta_pts = pts[:, None, :] - pts[None, :, :]
    v_pinv_t = v_pinv.T
    for m_i in range(m_offs):
        disp = b_ext * (d_f64[m_i][None, None, :] + delta_pts)
        g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
        t_all[m_i] = (v_pinv @ g_mat) @ v_pinv_t
    return np.ascontiguousarray(t_all)


def eval_so3_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` in
    :class:`SO3BasisSpec`.
    """
    pts, v_pinv = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (w_f64[:, None, :] - pts[None, :, :])
    dt = np.complex128 if parsed.is_complex else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(g_mat @ v_pinv.T)


def eval_so3_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` in
    :class:`SO3BasisSpec`.
    """
    pts, v_pinv = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (pts[:, None, :] - w_f64[None, :, :])
    dt = np.complex128 if parsed.is_complex else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(v_pinv @ g_mat)


@lru_cache(maxsize=64)
def _build_so3_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
) -> SVDOperators:
    """Build and cache 3D :class:`SVDOperators` in :class:`SO3BasisSpec`."""
    p = int(order)
    kb = parsed.param_at_extent(box_extent_key)
    basis = build_so3_basis(p, kind=parsed.kind, param_b=kb)
    q_offs = _canonical_quadrant_offsets(3)
    t_quad = build_so3_m2l_matrices(
        parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
    )
    cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
    cone_pairs: tuple[SVDConePairOps, ...] = (cp0, cp0, cp0)

    w_z2y, w_z2x, _, _ = _build_so3_axis_swaps_cached(p, basis.pde_order)
    sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
        w_z2y,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_z2y",
    )
    sw_z2x_v, sw_z2x_c = pack_sparse_block_verified(
        w_z2x,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_z2x",
    )
    sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
        w_z2y.T,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_y2z_t",
    )
    sw_x2z_tv, sw_x2z_tc = pack_sparse_block_verified(
        w_z2x.T,
        tol=1e-14,
        mode="relative",
        allow_dropped_columns=False,
        name="so3_svd_x2z_t",
    )
    for arr in (
        q_offs,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,  # type: ignore[arg-type]
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        quad_offsets=q_offs,
        dim=3,
        full_signed_cones=False,
    )


def build_so3_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached 3D
    :class:`~volumential.fmm.taylor_m2l.operators.SVDOperators` in
    :class:`SO3BasisSpec`.
    """
    eff_ext = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    return _build_so3_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext
    )


# ---------------------------------------------------------------------------
# 5. M2M Mode Auto-Dispatch Policy
# ---------------------------------------------------------------------------


def rsr_cyclic_gpu_local_mem_bytes(
    order_mid: int,
    order_par: int | None = None,
    *,
    dtype: Any = np.float64,
) -> int:
    """Return ``__local`` shared-memory bytes per work-group for GPU Cyclic RSR."""
    p_mid = int(order_mid) + 1
    p_par = p_mid if order_par is None else int(order_par) + 1
    itemsize = int(np.dtype(dtype).itemsize)
    return (12 * p_mid * p_mid + p_par * p_par) * itemsize


def resolve_m2m_mode(
    m2m_mode: str,
    *,
    basis_kind: str,
    dim: int,
    kernel_kind: str,
    max_order: int,
    has_custom_pde: bool = False,
    device_kind: str | None = None,
    local_mem_size: int | None = None,
    work_dtype: Any = np.float64,
    param_child: float = 0.0,
) -> str:
    """Resolve ``m2m_mode in ('auto', 'dense_wh', 'rotate_shift_rotate')``.

    On CPU (including ``backend='loopty-c'``), ``'auto'`` selects
    ``'rotate_shift_rotate'`` at ``max_order >= AUTO_RSR_ORDER_THRESHOLD``
    (or ``AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD`` for Helmholtz). On OpenCL GPUs
    when *local_mem_size* is known, ``'auto'`` additionally requires the
    ``__local`` shared-memory footprint of the fused cyclic kernel (including
    intermediate-order padding for nonzero *param_child*) to fit within
    ``local_mem_size // 2`` so 48 KiB GPUs retain at least 2 work-groups
    per multiprocessor. Explicit ``m2m_mode='rotate_shift_rotate'`` is always
    honored for eligible 3D isotropic PDEs.
    """
    mode = str(m2m_mode).strip().lower()
    if mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
        raise ValueError(
            f"unknown m2m_mode={m2m_mode!r}; expected 'auto', 'dense_wh', "
            "or 'rotate_shift_rotate'"
        )
    eligible = (
        int(dim) == 3
        and str(basis_kind).strip().lower() in ("legendre", "recurrence")
        and not has_custom_pde
        and str(kernel_kind).strip().lower()
        in ("laplace", "yukawa", "helmholtz", "biharmonic")
    )
    if mode == "dense_wh":
        return "dense_wh"
    if mode == "rotate_shift_rotate":
        if not eligible:
            raise ValueError(
                "m2m_mode='rotate_shift_rotate' requires dim=3, "
                "basis in ('legendre', 'recurrence'), and an isotropic 3D PDE "
                f"(laplace/yukawa/helmholtz/biharmonic); got dim={dim}, "
                f"basis_kind={basis_kind!r}, kind={kernel_kind!r}"
            )
        return "rotate_shift_rotate"
    if not eligible:
        return "dense_wh"
    thresh = (
        AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD
        if str(kernel_kind).strip().lower() == "helmholtz"
        else AUTO_RSR_ORDER_THRESHOLD
    )
    if int(max_order) < thresh:
        return "dense_wh"
    if (
        device_kind is not None
        and str(device_kind).strip().lower() == "gpu"
        and local_mem_size is not None
        and int(local_mem_size) > 0
    ):
        pad = _cyclic_mid_padding(
            str(kernel_kind).strip().lower(),
            _quantize_param(2.0 * float(param_child)),
        )
        smem_bytes = rsr_cyclic_gpu_local_mem_bytes(
            int(max_order) + pad, int(max_order), dtype=work_dtype
        )
        if smem_bytes > int(local_mem_size) // 2:
            return "dense_wh"
    return "rotate_shift_rotate"
