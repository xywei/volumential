# SPDX-License-Identifier: MIT
"""1D Jacobi--Anger Bessel M2L, 2-sphere SVD M2L, and M2M dispatch policy."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import jv

from volumential.fmm.taylor_m2l import (
    basis as _tb,
    legendre_basis as _lb,
    operators as _op,
)
from volumential.fmm.taylor_m2l.operators import _svd as _sv
from volumential.fmm.taylor_m2l.rsr_m2m import (
    _cyclic_ops as _co,
    _so3_basis as _sb,
    _wigner as _wg,
)


_SO3_M2L_CACHE: dict[tuple[Any, ...], Any] = {}

def build_so3_bessel_exp_operators(
    order: int, *, kind: str = "laplace", tol: float = 1e-9,
    box_extent: float = 1.0, kappa: float = 0.0,
) -> _lb.LegendreBesselExpOperators:
    """Return cached 3D Bessel exponential M2L ops in :class:`SO3BasisSpec`."""
    p, kn = int(order), str(kind).strip().lower()
    tk, bek = float(f"{float(tol):.6g}"), float(f"{float(box_extent):.12g}")
    pk = _tb._quantize(kappa, eps=1e-14, sig=10)
    if (hit := _SO3_M2L_CACHE.get(key := ("bes", p, kn, tk, bek, pk))) is not None:
        return hit
    if kn not in ("laplace", "yukawa", "biharmonic"):
        raise ValueError(f"SO(3) Bessel exp M2L unsupported for kind={kind!r}")
    is_b, po = (kn == "biharmonic"), (4 if kn == "biharmonic" else 2)
    kb = pk * bek if kn == "yukawa" else 0.0
    bas = _sb.build_so3_basis(p, kind=kn, param_b=kb)
    rule = _op.build_taylor_quadrature(tk, kind=kn, kappa_b=kb, dim=3)
    nl, nm, n_m = rule.n_lam, bas.n_modes, p + 1
    t_gl, w_gl = leggauss(p + 14)
    r0 = np.zeros((nl, 2 * n_m, nm))
    r1 = np.zeros((nl, 2 * n_m, nm)) if is_b else None
    pt_m = [_co._p_tilde_table(p, m, t_gl) for m in range(p + 1)]
    ra = np.array(_sb._SHIFT_RADII)
    r_inv = _sb._radial_gram_inverses(bas, ra, is_b)
    m_sgns = _lb._neg_i_sign(np.arange(p + 1, dtype=np.int32))
    sin_t = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
    rv0 = np.column_stack(
        [_sb._eval_basis_radial(bas, el, 0, ra) for el in range(p + 1)]
    )
    rv1 = (
        np.column_stack(
            [_sb._eval_basis_radial(bas, el, 1, ra) for el in range(p - 1)]
        ) if (is_b and p >= 2) else np.zeros((2, 0))
    )
    for j in range(nl):
        lj, sj = float(rule.lam[j]), float(rule.s_decay[j])
        for m in range(p + 1):
            fac = math.sqrt(2.0 * math.pi) if m == 0 else (2.0 * math.sqrt(math.pi))
            scm, pt = fac * float(m_sgns[m]), pt_m[m]
            nb0, nb1 = p - m + 1, (max(p - 1 - m, 0) if is_b else 0)
            rhss = [np.zeros(nb0 + nb1) for _ in range(2 if is_b else 1)]
            for ir, rad in enumerate(_sb._SHIFT_RADII):
                z = rad * t_gl
                pw0 = np.exp(sj * z) * jv(m, lj * rad * sin_t) * w_gl
                p0 = pt @ pw0
                rhss[0][:nb0] += rv0[ir, m:] * p0
                if is_b:
                    p1 = pt @ ((-sj * z) * pw0)
                    rhss[1][:nb0] += rv0[ir, m:] * p1
                    if nb1 > 0:
                        rhss[0][nb0:] += rv1[ir, m : p - 1] * p0[:nb1]
                        rhss[1][nb0:] += rv1[ir, m : p - 1] * p1[:nb1]
            sols = [np.empty_like(r) for r in rhss]
            for il, ell in enumerate(range(m, p + 1)):
                g = r_inv[ell]
                for sol, rhs in zip(sols, rhss, strict=True):
                    if not is_b or ell > p - 2:
                        sol[il] = scm * float(g[0, 0]) * rhs[il]
                    else:
                        vs = scm * (g @ np.array([rhs[il], rhs[nb0 + il]]))
                        sol[il], sol[nb0 + il] = float(vs[0]), float(vs[1])
            for cs in (0,) if m == 0 else (0, 1):
                ids = _co._mode_indices_for_m_cs(bas, m, cs)
                r0[j, cs * n_m + m, ids] = sols[0]
                if r1 is not None:
                    r1[j, cs * n_m + m, ids] = sols[1]
    mpz = ((bas.parities >> 2) & 1).astype(np.int32)
    mch = [[int(bas.mode_cs[u]) * n_m + int(bas.mode_m[u])] for u in range(nm)]
    w0, w1, _, _ = _wg._build_so3_axis_swaps_cached(p, po)
    v0 = float(bas.radial_c0[0]) / math.sqrt(4.0 * math.pi)
    res = _lb._finalize_bessel_exp_ops(
        bas, rule, po, n_m, True, r0, r1, mpz, mch,
        [None, w0, w1], [None, w0.T, w1.T], kind=kn, box_extent=bek,
        param=pk, dim=3, prefix="so3", monopole_b_norm=1.0 / max(v0, 1e-300),
    )
    return _tb._cache_put(_SO3_M2L_CACHE, key, res, maxsize=64)

@lru_cache(maxsize=128)
def _so3_collocation_nodes_and_pinv(
    order: int, kind: str, param_b_key: float
) -> tuple[np.ndarray, np.ndarray]:
    bas = _sb.build_so3_basis(order, kind=kind, param_b=param_b_key)
    p, qp = bas.order, 2 * bas.order + 3
    t_gl, wt = leggauss(p + 3)
    tt, pp = np.meshgrid(t_gl, np.arange(qp) * (2.0 * math.pi / qp), indexing="ij")
    st = np.sqrt(np.maximum(1.0 - tt * tt, 0.0))
    u = np.stack([st * np.cos(pp), st * np.sin(pp), tt], axis=-1).reshape(-1, 3)
    w = (np.broadcast_to(wt[:, None], tt.shape) * (2.0 * math.pi / qp)).ravel()
    r1, r2 = _sb._COLLOC_RADII
    pts = np.ascontiguousarray(np.vstack([r1 * u, r2 * u]), float)
    vw = _sb.eval_so3_basis(bas, pts).T * np.concatenate([w, w])[None]
    vp, is_o4, b1 = np.empty_like(vw), (bas.pde_order == 4), (p + 1) ** 2
    ginvs = _sb._radial_gram_inverses(bas, np.array(_sb._COLLOC_RADII), is_o4)
    for ell in range(p + 1):
        s0, s1, g = ell * ell, (ell + 1) ** 2, ginvs[ell]
        if is_o4 and ell <= p - 2:
            t0, t1 = b1 + s0, b1 + s1
            vp[s0:s1] = g[0, 0] * vw[s0:s1] + g[0, 1] * vw[t0:t1]
            vp[t0:t1] = g[1, 0] * vw[s0:s1] + g[1, 1] * vw[t0:t1]
        else:
            vp[s0:s1] = g[0, 0] * vw[s0:s1]
    vp = np.ascontiguousarray(vp, float)
    _tb._freeze(pts, vp)
    return pts, vp

def _so3_colloc(bas: _sb.SO3BasisSpec) -> tuple[np.ndarray, np.ndarray]:
    return _so3_collocation_nodes_and_pinv(
        bas.order, bas.kind, _sb._quantize_param(bas.param_b)
    )

def build_so3_m2l_matrices(
    parsed: _tb.ParsedTaylorKernel, basis: _sb.SO3BasisSpec, d_arr: np.ndarray, *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact 3D M2L matrices ``(M, n_modes, n_modes)`` in SO3 basis."""
    if parsed.dim != 3:
        raise ValueError(f"build_so3_m2l_matrices requires dim=3, got {parsed.dim}")
    pts, vp = _so3_colloc(basis)
    return _sv._collocation_m2l_matrices(
        parsed, pts, vp, pts, vp, d_arr, box_extent, is_complex=parsed.is_complex
    )

def eval_so3_m2p_kernel_mat(
    parsed: _tb.ParsedTaylorKernel, basis: _sb.SO3BasisSpec,
    w_pts: np.ndarray, box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` in SO3 basis."""
    return _sv._collocation_pt_mat(
        parsed, *_so3_colloc(basis), w_pts, box_extent,
        is_complex=parsed.is_complex, is_m2p=True,
    )

def eval_so3_p2l_kernel_mat(
    parsed: _tb.ParsedTaylorKernel, basis: _sb.SO3BasisSpec,
    w_pts: np.ndarray, box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` in SO3 basis."""
    return _sv._collocation_pt_mat(
        parsed, *_so3_colloc(basis), w_pts, box_extent,
        is_complex=parsed.is_complex, is_m2p=False,
    )

def build_so3_svd_operators(
    order: int, parsed: _tb.ParsedTaylorKernel, *,
    tol: float = 1e-9, box_extent: float = 1.0,
) -> _op.SVDOperators:
    """Return cached 3D ``SVDOperators`` in :class:`SO3BasisSpec`."""
    p, tk = int(order), float(f"{float(tol):.6g}")
    eff = 1.0 if parsed.is_homogeneous else float(f"{float(box_extent):.12g}")
    if (hit := _SO3_M2L_CACHE.get(key := ("svd", p, parsed, tk, eff))) is not None:
        return hit
    pb = parsed.param_at_extent(eff)
    bas = _sb.build_so3_basis(p, kind=parsed.kind, param_b=pb)
    swm = _wg._build_so3_axis_swaps_cached(p, bas.pde_order)
    sw = _sv._pack_axis_swaps_for_dim(
        3, swm, swm, prefix="so3_svd", transpose_tgt=True
    )
    res = _sv._assemble_svd_operators(
        basis=bas, parsed=parsed, tol_key=tk, box_extent_key=eff,
        m2l_builder=lambda pk, b, da, source_basis=None, box_extent=1.0: (
            build_so3_m2l_matrices(pk, b, da, box_extent=box_extent)
        ),
        swaps_packed=sw,
    )
    return _tb._cache_put(_SO3_M2L_CACHE, key, res, maxsize=64)

def rsr_cyclic_gpu_local_mem_bytes(
    order_mid: int, order_par: int | None = None, *, dtype: Any = np.float64
) -> int:
    """Return ``__local`` shared-memory bytes per work-group for GPU RSR."""
    pm = int(order_mid) + 1
    pp = pm if order_par is None else int(order_par) + 1
    return (12 * pm * pm + pp * pp) * int(np.dtype(dtype).itemsize)

def resolve_m2m_mode(
    m2m_mode: str, *, basis_kind: str, dim: int, kernel_kind: str,
    max_order: int, has_custom_pde: bool = False, device_kind: str | None = None,
    local_mem_size: int | None = None, work_dtype: Any = np.float64,
    param_child: float = 0.0,
) -> str:
    """Resolve ``m2m_mode in ('auto', 'dense_wh', 'rotate_shift_rotate')``."""
    mode, kk = str(m2m_mode).strip().lower(), str(kernel_kind).strip().lower()
    if mode not in ("auto", "dense_wh", "rotate_shift_rotate"):
        raise ValueError(f"unknown m2m_mode={m2m_mode!r}")
    if mode == "dense_wh":
        return "dense_wh"
    elig = (
        int(dim) == 3 and not has_custom_pde
        and str(basis_kind).strip().lower() in ("legendre", "recurrence")
        and kk in ("laplace", "yukawa", "helmholtz", "biharmonic")
    )
    if mode == "rotate_shift_rotate":
        if not elig:
            raise ValueError(
                "m2m_mode='rotate_shift_rotate' requires 3D isotropic "
                f"legendre/recurrence; got dim={dim}, "
                f"basis_kind={basis_kind!r}, kind={kernel_kind!r}"
            )
        return "rotate_shift_rotate"
    thr = (_sb.AUTO_RSR_HELMHOLTZ_ORDER_THRESHOLD if kk == "helmholtz"
           else _sb.AUTO_RSR_ORDER_THRESHOLD)
    if not elig or int(max_order) < thr:
        return "dense_wh"
    if (
        device_kind and str(device_kind).strip().lower() == "gpu"
        and local_mem_size and int(local_mem_size) > 0
    ):
        pad = _co._cyclic_mid_padding(
            kk, _sb._quantize_param(2.0 * float(param_child))
        )
        smem = rsr_cyclic_gpu_local_mem_bytes(
            int(max_order) + pad, int(max_order), dtype=work_dtype
        )
        if smem > int(local_mem_size) // 2:
            return "dense_wh"
    return "rotate_shift_rotate"
