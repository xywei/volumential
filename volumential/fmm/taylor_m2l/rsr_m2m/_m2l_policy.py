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
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBesselExpOperators,
    _pack_bessel_t2e_e2t_tables,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDOperators,
    build_taylor_quadrature,
)
from volumential.fmm.taylor_m2l.operators._svd import (
    _assemble_svd_operators,
    _collocation_m2l_matrices,
    _collocation_m2p_mat,
    _collocation_p2l_mat,
    _pack_svd_axis_swaps,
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


def _radial_gram_inverses(
    basis: SO3BasisSpec, radii: np.ndarray, is_order4: bool
) -> dict[int, np.ndarray]:
    """Build per-degree 1x1 or 2x2 radial Gram matrix inverses on *radii*."""
    out: dict[int, np.ndarray] = {}
    p = basis.order
    for ell in range(p + 1):
        rv0 = _eval_basis_radial(basis, ell, 0, radii)
        if not is_order4 or ell > p - 2:
            out[ell] = np.array([[1.0 / max(float(np.dot(rv0, rv0)), 1e-300)]])
        else:
            rv1 = _eval_basis_radial(basis, ell, 1, radii)
            d01 = float(np.dot(rv0, rv1))
            out[ell] = np.linalg.inv(
                np.array(
                    [[float(np.dot(rv0, rv0)), d01], [d01, float(np.dot(rv1, rv1))]],
                    dtype=np.float64,
                )
            )
    return out


@lru_cache(maxsize=64)
def _build_so3_bessel_exp_ops_cached(
    order: int, kind: str, tol_key: float, box_extent_key: float, param_key: float
) -> LegendreBesselExpOperators:
    """Build and cache ``LegendreBesselExpOperators`` in :class:`SO3BasisSpec`."""
    p = int(order)
    if kind not in ("laplace", "yukawa", "biharmonic"):
        raise ValueError(
            f"SO(3) Bessel exponential M2L supports laplace/yukawa/biharmonic, "
            f"got {kind!r}"
        )
    pde_ord, is_bih = (4 if kind == "biharmonic" else 2), (kind == "biharmonic")
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    basis = build_so3_basis(p, kind=kind, param_b=kb)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=3)
    n_lam, n_modes, n_m = rule.n_lam, basis.n_modes, p + 1

    t_gl, w_gl = leggauss(p + 14)
    r_arr_2 = np.array(_SHIFT_RADII, dtype=np.float64)
    r0 = np.zeros((n_lam, 2 * n_m, n_modes), dtype=np.float64)
    r1 = np.zeros((n_lam, 2 * n_m, n_modes), dtype=np.float64) if is_bih else None
    pt_by_m = [_p_tilde_table(p, m, t_gl) for m in range(p + 1)]
    radial_inv = _radial_gram_inverses(basis, r_arr_2, is_bih)

    for j in range(n_lam):
        lj, sj = float(rule.lam[j]), float(rule.s_decay[j])
        for m in range(p + 1):
            fac_m = (
                math.sqrt(2.0 * math.pi) if m == 0 else (2.0 * math.sqrt(math.pi))
            )
            sgn_m = (
                (1.0 if ((m >> 1) & 1) == 0 else -1.0)
                if (m & 1) == 0
                else (-1.0 if (((m - 1) >> 1) & 1) == 0 else 1.0)
            )
            scale_m, pt_m = fac_m * sgn_m, pt_by_m[m]
            n_b0 = p - m + 1
            n_b1 = max(p - 2 - m + 1, 0) if is_bih else 0
            rhs0 = np.zeros(n_b0 + n_b1, dtype=np.float64)
            rhs1 = np.zeros(n_b0 + n_b1, dtype=np.float64) if is_bih else None

            for rad in _SHIFT_RADII:
                r_vec = np.array([rad], dtype=np.float64)
                rho = rad * np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
                z = rad * t_gl
                pw0 = np.exp(sj * z) * jv(m, lj * rho) * w_gl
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
                    v0_s = scale_m * (ginv @ np.array([rhs0[i_l], rhs0[i_b1]]))
                    sol0[i_l], sol0[i_b1] = float(v0_s[0]), float(v0_s[1])
                    if is_bih and sol1 is not None and rhs1 is not None:
                        v1_s = scale_m * (ginv @ np.array([rhs1[i_l], rhs1[i_b1]]))
                        sol1[i_l], sol1[i_b1] = float(v1_s[0]), float(v1_s[1])

            for cs in (0,) if m == 0 else (0, 1):
                ids_mc = _mode_indices_for_m_cs(basis, m, cs)
                r0[j, cs * n_m + m, ids_mc] = sol0
                if is_bih and r1 is not None and sol1 is not None:
                    r1[j, cs * n_m + m, ids_mc] = sol1

    mode_pz = ((basis.parities >> 2) & 1).astype(np.int32)
    mode_ch = [
        [int(basis.mode_cs[mu]) * n_m + int(basis.mode_m[mu])]
        for mu in range(n_modes)
    ]
    packed = _pack_bessel_t2e_e2t_tables(r0, r1, mode_pz, mode_ch, 2 * n_m, n_modes)
    w_z2y, w_z2x, _, _ = _build_so3_axis_swaps_cached(p, pde_ord)

    def _pack_opt(
        mat: np.ndarray | None, name: str
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        if mat is None:
            return None, None
        v, c = pack_sparse_block_verified(
            mat, tol=1e-14, mode="relative", allow_dropped_columns=False, name=name
        )
        v.setflags(write=False)
        c.setflags(write=False)
        return v, c

    pre_p = [
        _pack_opt(m, f"so3_pre_ax{i}") for i, m in enumerate((None, w_z2y, w_z2x))
    ]
    post_p = [
        _pack_opt(m, f"so3_post_ax{i}")
        for i, m in enumerate((None, w_z2y.T, w_z2x.T))
    ]
    for arr in packed:
        if arr is not None:
            arr.setflags(write=False)

    g_scale = (
        1.0 / (4.0 * math.pi * box_extent_key)
        if not is_bih
        else -box_extent_key / (8.0 * math.pi)
    )
    val0 = float(basis.radial_c0[0]) / math.sqrt(4.0 * math.pi)
    return LegendreBesselExpOperators(
        basis=basis,  # type: ignore[arg-type]
        rule=rule,
        n_gamma=pde_ord,
        n_m=n_m,
        use_lz_decoupling=True,
        w_ev0=packed[0],
        w_od0=packed[1],
        w_ev1=packed[2],
        w_od1=packed[3],
        idx_ev=packed[4],
        idx_od=packed[5],
        e2t_w0=packed[6],
        e2t_w1=packed[7],
        e2t_ch=packed[8],
        e2t_pz_sgn=packed[9],
        pre_val_by_axis=tuple(x[0] for x in pre_p),
        pre_col_by_axis=tuple(x[1] for x in pre_p),
        post_val_by_axis=tuple(x[0] for x in post_p),
        post_col_by_axis=tuple(x[1] for x in post_p),
        global_scale=g_scale,
        monopole_b_norm=1.0 / max(val0, 1e-300),
        monopole_const=float(rule.bih_const_c if is_bih else 0.0),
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
    """Return cached 3D Bessel exponential M2L operators in :class:`SO3BasisSpec`."""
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
    """Build analytical orthogonal 2-sphere collocation ``(pts, V_pinv)``."""
    basis = _build_so3_basis_cached(order, kind, param_b_key)
    p = basis.order
    t_gl, wt = leggauss(p + 3)
    qp = 2 * p + 3
    phi = np.arange(qp, dtype=np.float64) * (2.0 * math.pi / float(qp))
    tt, pp = np.meshgrid(t_gl, phi, indexing="ij")
    st = np.sqrt(np.maximum(1.0 - tt * tt, 0.0))
    u_sph = np.stack([st * np.cos(pp), st * np.sin(pp), tt], axis=-1).reshape(-1, 3)
    w_sph = (np.broadcast_to(wt[:, None], tt.shape) * (2.0 * math.pi / qp)).ravel()

    r1, r2 = _COLLOC_RADII
    pts = np.ascontiguousarray(np.vstack([r1 * u_sph, r2 * u_sph]), dtype=np.float64)
    vw = eval_so3_basis(basis, pts).T * np.concatenate([w_sph, w_sph])[None, :]
    v_pinv = np.empty_like(vw)
    is_o4 = basis.pde_order == 4
    ginvs = _radial_gram_inverses(basis, np.array(_COLLOC_RADII, np.float64), is_o4)
    b1_off = (p + 1) ** 2
    for ell in range(p + 1):
        s0, s1 = ell * ell, (ell + 1) ** 2
        g = ginvs[ell]
        if is_o4 and ell <= p - 2:
            t0, t1 = b1_off + s0, b1_off + s1
            v_pinv[s0:s1] = g[0, 0] * vw[s0:s1] + g[0, 1] * vw[t0:t1]
            v_pinv[t0:t1] = g[1, 0] * vw[s0:s1] + g[1, 1] * vw[t0:t1]
        else:
            v_pinv[s0:s1] = g[0, 0] * vw[s0:s1]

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
    """Build exact 3D M2L matrices ``(M, n_modes, n_modes)`` in SO3 basis."""
    if parsed.dim != 3:
        raise ValueError(f"build_so3_m2l_matrices requires dim=3, got {parsed.dim}")
    pts, vp = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    return _collocation_m2l_matrices(
        parsed, pts, vp, pts, vp, d_arr, box_extent, is_complex=parsed.is_complex
    )


def eval_so3_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` in SO3 basis."""
    pts, vp = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    return _collocation_m2p_mat(
        parsed, pts, vp, w_pts, box_extent, is_complex=parsed.is_complex
    )


def eval_so3_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: SO3BasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` in SO3 basis."""
    pts, vp = _so3_collocation_nodes_and_pinv(
        basis.order, basis.kind, _quantize_param(basis.param_b)
    )
    return _collocation_p2l_mat(
        parsed, pts, vp, w_pts, box_extent, is_complex=parsed.is_complex
    )


@lru_cache(maxsize=64)
def _build_so3_svd_ops_cached(
    order: int, parsed: ParsedTaylorKernel, tol_key: float, box_extent_key: float
) -> SVDOperators:
    """Build and cache 3D ``SVDOperators`` in :class:`SO3BasisSpec`."""
    p = int(order)
    basis = build_so3_basis(
        p, kind=parsed.kind, param_b=parsed.param_at_extent(box_extent_key)
    )
    w_z2y, w_z2x, _, _ = _build_so3_axis_swaps_cached(p, basis.pde_order)
    swaps = _pack_svd_axis_swaps(3, w_z2y, w_z2x, w_z2y.T, w_z2x.T, prefix="so3_svd")
    return _assemble_svd_operators(
        basis=basis,
        parsed=parsed,
        tol_key=tol_key,
        box_extent_key=box_extent_key,
        m2l_builder=lambda pk, bas, d_a, source_basis=None, box_extent=1.0: (
            build_so3_m2l_matrices(pk, bas, d_a, box_extent=box_extent)
        ),
        swaps_packed=swaps,
    )


def build_so3_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
) -> SVDOperators:
    """Return cached 3D ``SVDOperators`` in :class:`SO3BasisSpec`."""
    eff_ext = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    return _build_so3_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext
    )


def rsr_cyclic_gpu_local_mem_bytes(
    order_mid: int, order_par: int | None = None, *, dtype: Any = np.float64
) -> int:
    """Return ``__local`` shared-memory bytes per work-group for GPU Cyclic RSR."""
    p_mid = int(order_mid) + 1
    p_par = p_mid if order_par is None else int(order_par) + 1
    return (12 * p_mid * p_mid + p_par * p_par) * int(np.dtype(dtype).itemsize)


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
    """Resolve ``m2m_mode in ('auto', 'dense_wh', 'rotate_shift_rotate')``."""
    mode = str(m2m_mode).strip().lower()
    if mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
        raise ValueError(
            f"unknown m2m_mode={m2m_mode!r}; expected 'auto', 'dense_wh', "
            "or 'rotate_shift_rotate'"
        )
    kk = str(kernel_kind).strip().lower()
    eligible = (
        int(dim) == 3
        and str(basis_kind).strip().lower() in ("legendre", "recurrence")
        and not has_custom_pde
        and kk in ("laplace", "yukawa", "helmholtz", "biharmonic")
    )
    if mode == "dense_wh":
        return "dense_wh"
    if mode == "rotate_shift_rotate":
        if not eligible:
            raise ValueError(
                "m2m_mode='rotate_shift_rotate' requires dim=3, "
                "basis in ('legendre', 'recurrence'), and an isotropic 3D PDE; "
                f"got dim={dim}, basis_kind={basis_kind!r}, kind={kernel_kind!r}"
            )
        return "rotate_shift_rotate"
    if not eligible:
        return "dense_wh"
    thresh = (
        AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD
        if kk == "helmholtz"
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
        pad = _cyclic_mid_padding(kk, _quantize_param(2.0 * float(param_child)))
        smem = rsr_cyclic_gpu_local_mem_bytes(
            int(max_order) + pad, int(max_order), dtype=work_dtype
        )
        if smem > int(local_mem_size) // 2:
            return "dense_wh"
    return "rotate_shift_rotate"
