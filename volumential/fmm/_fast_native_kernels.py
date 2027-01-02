# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Unified idiomatic Loopty kernels for ``fast_native_fmm`` (1D--3D, FP32/FP64)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import loopty as lt
import numpy as np
from loopty import Arr, Const, Distinct, DType, Fin, Ragged, dims, kernel, let
from loopty.math import cast, exp, floor, fmax, fmin, sqrt, where

import volumential._runtime.native_c_backend as _ncb
from volumential.fmm._adaptive_fmm_kernels import (
    P2P_TILE_WIDTH,
    _common as _c,
    compute_miller_start,
    miller_3d_cf_coefs as miller_cf_coefficients,
    schmidt_adaptive_tables,
    select_yukawa_squaring_steps,
)


(
    _np, _nd, _nb, _npr, _ms, _mo, _npa, _noc, _nq, _nst, _ntt, _nlf,
    _no, _no1, _nsh, _nml,
) = dims(
    "n_pts_fn ndim_fn n_boxes_fn n_pairs_fn m_src_fn m_out_fn n_par_fn n_oct_fn "
    "n_q_fn n_stiles_fn n_ttiles_fn n_leaves_fn n_ord_fn n_ord1_fn n_sh_fn n_mil_fn"
)
_tile_nbrs_fn, _leaf_pts_fn = Ragged("tile_nbrs_fn"), Ragged("leaf_pts_fn")
_T = _Sc = DType("T_fn")
_A, _F, _PW = Arr, Fin, P2P_TILE_WIDTH
_FCrd = _A[_F[_nd], _F[_np], _T]
_FTT, _FTCr = _A[_F[_ntt], _F[_PW], _T], _A[_F[_nd], _F[_ntt], _F[_PW], _T]
_FLf, _FLfP = _A[_F[_nlf], _T], _A[_F[_nlf], _leaf_pts_fn, _T]
_FLfSh, _FOrd2 = _A[_F[_nlf], _F[_nsh], _T], _A[_F[_no1], _F[_no1], _T]
_FShI = _A[_F[_no1], _F[_no1], _F[_nsh]]


def _bin_axis(c: Any, o: Any, d: int, i: Any, ih: Any, nb1: Any) -> Any:
    return let(cast(fmax(0.0, fmin(nb1, floor((c[d, i] - o[d]) * ih))), np.int32))


def _tile_load(tc: Any, ta: Any, ndim: int) -> tuple[Any, ...]:
    acc, tx, ty, tz, rb, pb = (lt.scratch((_F[_PW],), dtype=_T) for _ in range(6))
    for i0 in _F.loop(_PW):
        acc[i0], tx[i0] = 0.0, tc[0, ta, i0]
        ty[i0] = tc[1, ta, i0] if ndim >= 2 else 0.0
        tz[i0] = tc[2, ta, i0] if ndim >= 3 else 0.0
    return acc, tx, ty, tz, rb, pb


def _tile_src(
    tx: Any, ty: Any, tz: Any, sc: Any, sq: Any, tb: Any, rb: Any, pb: Any,
    acc: Any, nks: Any, *, ndim: int, mode: int, is_f64: bool, n_sq: int,
    qa: Any = None, ub_j: Any = None, acc_b: Any = None,
) -> None:
    for j in _F.loop(_PW):
        xj, qj = let(sc[0, tb, j]), let(sq[tb, j])
        yj = let(sc[1, tb, j]) if ndim >= 2 else 0.0
        zj = let(sc[2, tb, j]) if ndim >= 3 else 0.0

        def _r2(i: Any, xj: Any = xj, yj: Any = yj, zj: Any = zj) -> Any:
            dx = let(tx[i] - xj)
            r2 = dx * dx + ((ty[i] - yj) * (ty[i] - yj) if ndim >= 2 else 0.0)
            return let(r2 + ((tz[i] - zj) * (tz[i] - zj) if ndim >= 3 else 0.0))

        if mode == 1:
            for i in _F.loop(_PW):
                r2_v = _r2(i)
                r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                rb[i] = where(r2_v > 0.0, 1.0, 0.0) / r
                pb[i] = _c._horner_exp10(nks * r)
            for _s in _F.loop(n_sq):
                for i in _F.loop(_PW):
                    pb[i] = pb[i] * pb[i]
        for i in _F.loop(_PW):
            if mode == 1:
                g = let(pb[i] * rb[i])
            elif mode == 0:
                g = let(_c._fast_inv_sqrt_expr(_r2(i), is_f64=is_f64))
            else:
                r2_v = _r2(i)
                r = let(sqrt(where(r2_v > 0.0, r2_v, 1.0)))
                g = let(where(r2_v > 0.0, 1.0, 0.0) * exp(nks * r) / r)
            acc[i] += qj * g
            if qa is not None and ub_j is not None:
                ub_j[i] = qa[i] * g
        if acc_b is not None and ub_j is not None:
            acc_b[j] += lt.reduce_sum(ub_j[ir] for ir in _F.loop(_PW))


@kernel
def grid_bin_particles_kernel(
    coords: _FCrd, origin: _A[_F[_nd], _T], inv_h: _Sc, nb: np.int32,
    nb_m1_f: _Sc, cell_of_pt: _A[_F[_np], np.int32], *, ndim: Const[int] = 3,
):
    """Map ``(ndim, n)`` coordinates to lexicographic grid cell indices."""
    for i in cell_of_pt.dom:
        c = _bin_axis(coords, origin, 0, i, inv_h, nb_m1_f)
        if ndim >= 2:
            c = c * nb + _bin_axis(coords, origin, 1, i, inv_h, nb_m1_f)
        if ndim >= 3:
            c = c * nb + _bin_axis(coords, origin, 2, i, inv_h, nb_m1_f)
        cell_of_pt[i] = c


@kernel
def gather_coords_perm_kernel(
    coords_in: _FCrd, perm: _A[_F[_np], _F[_np]], coords_out: _FCrd,
):
    """Reorder ``(ndim, n)`` SoA coordinate channels by permutation ``perm``."""
    for p in perm.dom:
        src_i = let(perm[p])
        for d in coords_in.dom:
            coords_out[d, p] = coords_in[d, src_i]


@kernel
def b3_gather_src_kernel(
    src_act: _A[_F[_nb], _F[_ms], _T], box_ids: _A[_F[_npr], _F[_nb]],
    perm_gather: _A[_F[_ms], _F[_ms]], refl_signs: _A[_F[_ms], _T],
    x_buf: _A[_F[_npr], _F[_ms], _T],
):
    """Gather, permute, and sign-flip active source modes into ``x_buf``."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in perm_gather.dom:
            x_buf[p, m] = src_act[b, perm_gather[m]] * refl_signs[m]


@kernel
def b3_scatter_add_kernel(
    y_buf: _A[_F[_npr], _F[_mo], _T], box_ids: _A[_F[_npr], Distinct[_F[_nb]]],
    col_perm: _A[_F[_mo], _F[_mo]], col_signs: _A[_F[_mo], _T],
    u_grid: _A[_F[_nb], _F[_mo], _T],
):
    """Permuted, sign-weighted scatter-add into distinct boxes of ``u_grid``."""
    for p in box_ids.dom:
        b = let(box_ids[p])
        for m in col_perm.dom:
            u_grid[b, m] += y_buf[p, col_perm[m]] * col_signs[m]


b3_gather_src_signed_kernel = b3_gather_src_kernel
b3_scatter_add_signed_kernel = b3_scatter_add_perm_kernel = b3_scatter_add_kernel


@kernel
def octant_decode_kernel(
    oct_all: _A[_F[_npa], _F[_nb], _F[_noc], _T],
    oct_node_idx: _A[_F[_nq], _F[_noc]],
    oct_par_signs: _A[_F[_nq], _F[_npa], _T], out: _A[_F[_nb], _F[_nq], _T],
):
    """Fused ``2^d``-parity octant butterfly decode in one write pass."""
    for b in out.dom:
        for k in out.dom[0]:
            oi = let(oct_node_idx[k])
            out[b, k] = lt.reduce_sum(
                oct_all[p, b, oi] * oct_par_signs[k, p] for p in oct_all.dom
            )


@kernel
def direct_eval_tiled_kernel(
    s_coords: _A[_F[_nd], _F[_nst], _F[_PW], _T], sq: _A[_F[_nst], _F[_PW], _T],
    t_coords: _FTCr, neg_kappa_scaled: _Sc, scale: _Sc, out: _FTT, *,
    ndim: Const[int] = 3, is_yukawa: Const[bool] = False, n_sq: Const[int] = 0,
    is_f64: Const[bool] = True,
):
    """Tiled SIMD direct summation for Laplace and Yukawa (1D--3D, FP32/FP64)."""
    mode = 0 if not is_yukawa else (1 if n_sq > 0 else 2)
    for ta in out.dom:
        acc, tx, ty, tz, rb, pb = _tile_load(t_coords, ta, ndim)
        for tb in sq.dom:
            _tile_src(
                tx, ty, tz, s_coords, sq, tb, rb, pb, acc, neg_kappa_scaled,
                ndim=ndim, mode=mode, is_f64=is_f64, n_sq=n_sq,
            )
        for i1 in _F.loop(_PW):
            out[ta, i1] = scale * acc[i1]


@kernel
def p2p_tiled_kernel(
    coords: _FTCr, q: _FTT, nbr_tile: _A[_F[_ntt], _tile_nbrs_fn, _F[_ntt]],
    neg_kappa_scaled: _Sc, scale: _Sc, u: _FTT, *, ndim: Const[int] = 3,
    kernel_mode: Const[int] = 0, is_f64: Const[bool] = True, n_sq: Const[int] = 6,
):
    """Unified tiled SIMD List-1 P2P (0=Laplace, 1=Yukawa-SS, 2=Yukawa-exact)."""
    for ta in u.dom:
        acc, tx, ty, tz, rb, pb = _tile_load(coords, ta, ndim)
        for c in nbr_tile.dom[ta]:
            _tile_src(
                tx, ty, tz, coords, q, let(nbr_tile[ta, c]), rb, pb, acc,
                neg_kappa_scaled, ndim=ndim, mode=kernel_mode,
                is_f64=is_f64, n_sq=n_sq,
            )
        for i1 in _F.loop(_PW):
            u[ta, i1] = scale * acc[i1]


@kernel
def p2p_newton_pair_kernel(
    coords: _FTCr, q: _FTT, ta_ids: _A[_F[_npr], Distinct[_F[_ntt]]],
    tb_ids: _A[_F[_npr], Distinct[_F[_ntt]]], neg_kappa_scaled: _Sc, u_a: _FTT,
    u_b: _FTT, *, ndim: Const[int] = 3, kernel_mode: Const[int] = 0,
    is_f64: Const[bool] = True, n_sq: Const[int] = 6,
):
    """Race-free Newton's-3rd-law tile-pair P2P (0=Lap, 1=Yuk-SS, 2=Yuk-ex)."""
    for p in ta_ids.dom:
        ta, tb = let(ta_ids[p]), let(tb_ids[p])
        acc_a, tx, ty, tz, rb, pb = _tile_load(coords, ta, ndim)
        acc_b, qa, ub_j = (lt.scratch((_F[_PW],), dtype=_T) for _ in range(3))
        for i0 in _F.loop(_PW):
            acc_a[i0], acc_b[i0], qa[i0] = u_a[ta, i0], u_b[tb, i0], q[ta, i0]
        _tile_src(
            tx, ty, tz, coords, q, tb, rb, pb, acc_a, neg_kappa_scaled, ndim=ndim,
            mode=kernel_mode, is_f64=is_f64, n_sq=n_sq, qa=qa, ub_j=ub_j,
            acc_b=acc_b,
        )
        for i1 in _F.loop(_PW):
            u_a[ta, i1], u_b[tb, i1] = acc_a[i1], acc_b[i1]


@kernel
def p2m_schmidt_3d_kernel(
    cx: _FLf, cy: _FLf, cz: _FLf, x: _FLfP, y: _FLfP, z: _FLfP, q: _FLfP,
    a_mat: _FOrd2, b_mat: _FOrd2, sec_c: _A[_F[_no], _T],
    miller_c: _A[_F[_nml], _T], sh_cos_idx: _FShI, sh_sin_idx: _FShI,
    inv_b: _Sc, kappa: _Sc, mp_out: _FLfSh, *, is_yukawa: Const[bool] = False,
):
    """Unified 3D Laplace/Yukawa Schmidt solid-harmonic ``P2M`` on SoA leaves."""
    for b in cx.dom:
        _c._emit_schmidt_leaf_body(
            b, b, cx, cy, cz, inv_b, x, y, z, q, a_mat, b_mat, sec_c, sh_cos_idx,
            sh_sin_idx, mp_out, miller_c=miller_c, kappa=kappa,
            is_yukawa=is_yukawa, n_ord1=_no1, n_mil=_nml, dt=_T,
        )


@kernel
def l2p_schmidt_3d_kernel(
    cx: _FLf, cy: _FLf, cz: _FLf, x: _FLfP, y: _FLfP, z: _FLfP, loc_in: _FLfSh,
    a_mat: _FOrd2, b_mat: _FOrd2, sec_c: _A[_F[_no], _T],
    miller_c: _A[_F[_nml], _T], sh_cos_idx: _FShI, sh_sin_idx: _FShI,
    inv_b: _Sc, kappa: _Sc, u_out: _FLfP, *, is_yukawa: Const[bool] = False,
):
    """Unified 3D Laplace/Yukawa Schmidt solid-harmonic ``L2P`` on SoA leaves."""
    for b in cx.dom:
        _c._emit_schmidt_leaf_body(
            b, b, cx, cy, cz, inv_b, x, y, z, loc_in, a_mat, b_mat, sec_c,
            sh_cos_idx, sh_sin_idx, u_out, miller_c=miller_c, kappa=kappa,
            is_yukawa=is_yukawa, is_l2p=True, n_ord1=_no1, n_mil=_nml, dt=_T,
        )


_FN_SPECS: dict[str, tuple[Any, str, int | None]] = {
    "grid_bin": (grid_bin_particles_kernel, "i", None),
    "gather_coords": (gather_coords_perm_kernel, "p", None),
    "b3_gather": (b3_gather_src_kernel, "p", None),
    "b3_gather_signed": (b3_gather_src_kernel, "p", None),
    "b3_scatter_add": (b3_scatter_add_kernel, "p", None),
    "b3_scatter_add_signed": (b3_scatter_add_kernel, "p", None),
    "b3_scatter_add_perm": (b3_scatter_add_kernel, "p", None),
    "octant_decode": (octant_decode_kernel, "b", None),
    "direct_eval": (direct_eval_tiled_kernel, "ta", None),
    **{f"{p}_{s}": (k, a, m) for p, k, a in (
        ("p2p", p2p_tiled_kernel, "ta"), ("p2p_newton", p2p_newton_pair_kernel, "p")
    ) for m, s in enumerate(("laplace", "yukawa_ss", "yukawa_exact"))},
    **{f"{p}_{s}": (k, "b", None) for p, k in (
        ("p2m", p2m_schmidt_3d_kernel), ("l2p", l2p_schmidt_3d_kernel)
    ) for s in ("laplace", "yukawa")},
}
_FAST_NATIVE_KERNELS: dict[str, Any] = {k: v[0] for k, v in _FN_SPECS.items()}


def _specialize_fn(
    kind: str, dtype_str: str, ndim: int, is_yukawa: bool, n_sq: int
) -> Any:
    if kind not in _FN_SPECS:
        raise ValueError(f"Unknown fast_native kernel kind: {kind!r}")
    base, _, mode = _FN_SPECS[kind]
    dt = np.dtype(dtype_str)
    kw: dict[str, Any] = {"T_fn": dt}
    if kind in ("grid_bin", "direct_eval") or mode is not None:
        kw["ndim"] = int(ndim)
        if mode is not None:
            kw.update(kernel_mode=mode, is_f64=(dt == np.float64), n_sq=int(n_sq))
        elif kind == "direct_eval":
            kw.update(
                is_yukawa=bool(is_yukawa),
                n_sq=int(n_sq) if is_yukawa else 0, is_f64=(dt == np.float64),
            )
    elif kind[:4] in ("p2m_", "l2p_"):
        kw["is_yukawa"] = kind.endswith("yukawa")
    return base.specialize(**kw)


def _cfg_fn(
    sched: lt.Schedule, k: Any, kind: str, ndim: int, target: str, parallel: bool
) -> lt.Schedule:
    s = sched
    if kind in ("grid_bin", "direct_eval") or _FN_SPECS[kind][2] is not None:
        s = s.assume(k.ndim_fn >= int(ndim))
    elif kind[:4] in ("p2m_", "l2p_"):
        yuk = kind.endswith("yukawa")
        cond = (
            (k.n_ord1_fn == k.n_ord_fn + 1) & (k.n_ord_fn >= 1)
            & (k.n_mil_fn >= (k.n_ord_fn if yuk else 1))
        )
        if target == "opencl":
            cond = cond & (k.n_ord_fn <= 34)
            cond = (cond & (k.n_mil_fn <= 128)) if yuk else cond
        s = s.assume(cond)
    return _c._finish_schedule(s, _FN_SPECS[kind][1], target, parallel)


@lru_cache(maxsize=128)
def fast_native_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c", ndim: int = 3,
    is_yukawa: bool = False, n_sq: int = 6, parallel: bool = True,
) -> lt.Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    k = _specialize_fn(kind, dtype_str, ndim, is_yukawa, n_sq)
    return _cfg_fn(lt.Schedule(k, target=target), k, kind, ndim, target, parallel)


@lru_cache(maxsize=128)
def native_c_fast_native_kernel(
    kind: str, dtype_str: str = "<f8", *, ndim: int = 3,
    is_yukawa: bool = False, n_sq: int = 6, parallel: bool = True,
) -> _ncb.NativeCKernel:
    """Compile and cache one Native-C fast-native Loopty kernel."""
    k = _specialize_fn(kind, dtype_str, ndim, is_yukawa, n_sq)
    return _ncb.compile_native_c_kernel(
        k, lambda s: _cfg_fn(s, k, kind, ndim, "c", parallel)
    ).auto_checking_once()


@lru_cache(maxsize=256)
def slice_box_ids_3d(
    nb: int, x0: int, x1: int, y0: int, y1: int, z0: int, z1: int
) -> np.ndarray:
    """Return read-only distinct ``int32`` flat box ids for a 3D sub-cube slice."""
    gx, gy, gz = np.mgrid[x0:x1, y0:y1, z0:z1]
    ids = np.ascontiguousarray(((gx * nb + gy) * nb + gz).ravel(), np.int32)
    ids.setflags(write=False)
    return ids


@lru_cache(maxsize=64)
def schmidt_2d_tables(order: int) -> tuple[np.ndarray, ...]:
    """Return read-only ``(a_mat, b_mat, sec_shift, sh_cos_idx, sh_sin_idx)``."""
    t = schmidt_adaptive_tables(order)
    return t["a_mat"], t["b_mat"], t["sec_shift"], t["sh_cos"], t["sh_sin"]


__all__ = [
    "P2P_TILE_WIDTH", "b3_gather_src_kernel", "b3_gather_src_signed_kernel",
    "b3_scatter_add_kernel", "b3_scatter_add_perm_kernel",
    "b3_scatter_add_signed_kernel", "compute_miller_start",
    "direct_eval_tiled_kernel", "fast_native_schedule",
    "gather_coords_perm_kernel", "grid_bin_particles_kernel",
    "l2p_schmidt_3d_kernel", "miller_cf_coefficients",
    "native_c_fast_native_kernel", "octant_decode_kernel",
    "p2m_schmidt_3d_kernel", "p2p_newton_pair_kernel", "p2p_tiled_kernel",
    "schmidt_2d_tables", "select_yukawa_squaring_steps", "slice_box_ids_3d",
]
