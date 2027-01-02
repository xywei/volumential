# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportInvalidTypeArguments=false
"""Dim-generic Loopty kernels for Wave-13 proxy-volume, orbit, and List-1 P2P."""

from __future__ import annotations

from typing import Any

from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.ir.dim_generic import (
    unroll_axes,
    unroll_dim,
    unroll_prod,
    unroll_sum,
)
from loopty.math import cos, exp, log, rint, sin, sqrt, where

from volumential._runtime.device import (
    require_pyopencl as _require_pyopencl,  # noqa: F401
)


(
    n_pts, n_boxes, n_chunks, n_modes, n_pairs, n_m, n_k, n_n, n_blk,
    n_rhs, q_ord, tile_m, blk, deg_p1, n_out,
) = dims(
    "n_pts n_boxes n_chunks n_modes n_pairs n_m n_k n_n n_blk "
    "n_rhs q_ord tile_m blk deg_p1 n_out"
)
bpts, cnbr = Ragged("bpts"), Ragged("cnbr")
T_val = DType("T_val", default=Real, kind="floating")

def _horner_row(u: Any, poly: Any, row: int, deg: int) -> Any:
    v = poly[row, deg - 1]
    for d in range(deg - 2, -1, -1):
        v = v * u + poly[row, d]
    return v

def _estrin_row(z: Any, z2: Any, poly: Any, row: int, deg: int) -> Any:
    if deg <= 2:
        return poly[row, 0] if deg <= 1 else poly[row, 0] + z * poly[row, 1]
    le, lo = deg - 1 - ((deg - 1) & 1), deg - 1 - (1 - ((deg - 1) & 1))
    ve, vo = poly[row, le], poly[row, lo]
    for d in range(le - 2, -1, -2):
        ve = ve * z2 + poly[row, d]
    for d in range(lo - 2, 0, -2):
        vo = vo * z2 + poly[row, d]
    return ve + z * vo

def _cheb_tuple(xi: Any, q: int) -> tuple[Any, ...]:
    vs: list[Any] = [let(1.0 + 0.0 * xi)]
    if q > 1:
        vs.append(let(xi))
    for k in range(2, q):
        vs.append(let(2.0 * xi * vs[k - 1] - vs[k - 2]))
    return tuple(vs)

def _select_cheb(vals: tuple[Any, ...], idx: Any) -> Any:
    res = vals[0]
    for k in range(1, len(vals)):
        res = where(idx == k, vals[k], res)
    return res

def _tab_prod(tabs: Any, pid: Any, modes: Any, m: Any, dim: int) -> Any:
    return unroll_prod(dim, lambda a: tabs[a, pid, modes[a, m]])

def _cheb_prod(ts: tuple[Any, ...], modes: Any, m: Any, dim: int) -> Any:
    return unroll_prod(dim, lambda a: _select_cheb(ts[a], modes[a, m]))

def _r2_nd(pts: Any, tc: Any, lt: Any, sx: tuple[Any, ...], dim: int) -> Any:
    def _sq(a: int) -> Any:
        da = pts[a, tc, lt] - sx[a]
        return da * da
    return unroll_sum(dim, _sq)

def _box_center_axes(box_centers: Any, b: Any, dim: int) -> tuple[Any, ...]:
    return unroll_axes(dim, lambda a: box_centers[a, b])

def _cheb_axes(
    pts: Any, pid: Any, cs: tuple[Any, ...], inv_half_h: Any, q_ord: int, dim: int
) -> tuple[Any, ...]:
    return unroll_axes(
        dim, lambda a: _cheb_tuple(let((pts[a, pid] - cs[a]) * inv_half_h), q_ord)
    )

def _pt_axes(pts: Any, sc: Any, ls: Any, dim: int) -> tuple[Any, ...]:
    return unroll_axes(dim, lambda a: pts[a, sc, ls])

def _spos_axes(spos: Any, dim: int) -> tuple[Any, ...]:
    return unroll_axes(dim, lambda a: spos[a])

def _needs_poly(dim: int, kernel_id: int, use_poly: int, is_micro: bool) -> bool:
    return (
        bool(is_micro)
        or (dim == 2 and kernel_id in (1, 2))
        or (dim == 3 and use_poly == 1 and kernel_id in (1, 2))
    )

def _pair_vals(
    r2_expr: Any, poly: Any, params: Any, dim: int, kid: int, deg: int,
    n_sq: int, use_rr: int, use_poly: int, is_micro: bool,
) -> tuple[Any, Any]:
    param, p1, rm2, p3 = params[0], params[1], params[2], params[3]
    i2p, c1, c2 = params[4], params[5], params[6]
    psc, er2, one, zero = params[7], params[8], params[9], params[10]
    t0, t1 = scratch((1,), T_val), scratch((1,), T_val)
    t0[0] = r2_expr
    if is_micro and poly is not None:
        inb = (t0[0] > er2) & (t0[0] < rm2)
        if dim == 2:
            t1[0] = where(inb, t0[0] * p1, one)
            v = psc * log(t1[0]) * _horner_row(t1[0], poly, 0, deg) + (
                _horner_row(t1[0], poly, 1, deg)
            )
            return where(inb, v, zero), zero
        t1[0], t2 = sqrt(where(inb, t0[0], one)), scratch((1,), T_val)
        t2[0] = where(t0[0] < rm2, t1[0] * p1, one)
        hv = _horner_row(t2[0], poly, 0, deg)
        return (where(inb, hv, zero) if dim == 1
                else where(inb, psc * hv, zero) / t1[0]), zero
    if dim == 1:
        nz = t0[0] > er2
        t1[0], me = sqrt(where(nz, t0[0], one)), where(nz, one, zero)
        if kid == 0:
            return me * psc * t1[0], zero
        if kid == 1:
            return me * p1 * exp(-param * t1[0]), zero
        t2 = scratch((1,), T_val)
        t2[0] = param * t1[0]
        return me * (-p1) * sin(t2[0]), me * p1 * cos(t2[0])
    if dim == 2:
        if kid == 0 or poly is None:
            nz = t0[0] > er2
            return where(nz, psc, zero) * log(where(nz, t0[0], one)), zero
        t2, t3 = scratch((1,), T_val), scratch((1,), T_val)
        t1[0] = t0[0] * p1
        ok = (t0[0] > er2) & (t1[0] <= one)
        t2[0] = where(ok, t1[0], one)
        t3[0] = _horner_row(t2[0], poly, 0, deg)
        vr = _horner_row(t2[0], poly, 1, deg)
        kre = where(ok, psc * log(t2[0]) * t3[0] + vr, zero)
        return kre, where(ok, p3 * t3[0], zero) if kid == 2 else zero
    if use_poly == 1 and kid == 1 and poly is not None:
        ok = (t0[0] > er2) & (t0[0] <= rm2)
        t2, t3, t4 = (scratch((1,), T_val) for _ in range(3))
        t1[0] = sqrt(where(ok, t0[0], one))
        t2[0] = where(ok, t1[0] * p3 - one, zero)
        t3[0] = t2[0] * t2[0]
        t4[0] = _estrin_row(t2[0], t3[0], poly, 0, deg)
        for _ in range(n_sq):
            t4[0] = t4[0] * t4[0]
        return (where(ok, psc, zero) / t1[0]) * t4[0], zero
    if use_poly == 1 and kid == 2 and poly is not None:
        ok = (t0[0] > er2) & (t0[0] <= rm2)
        t2, t3, t4, t5 = (scratch((1,), T_val) for _ in range(4))
        t1[0], me = sqrt(where(ok, t0[0], one)), where(ok, psc, zero)
        t4[0] = me / t1[0]
        if use_rr == 0:
            t5[0], t2[0] = me, where(ok, t0[0] * p3 - one, zero)
        else:
            u = where(ok, t1[0] * param, zero)
            mr = rint(u * i2p)
            t3[0] = (u - mr * c1) - mr * c2
            t5[0], t2[0] = t4[0] * t3[0], (t3[0] * t3[0]) * p3 - one
        t3[0] = t2[0] * t2[0]
        return (t4[0] * _estrin_row(t2[0], t3[0], poly, 0, deg),
                t5[0] * _estrin_row(t2[0], t3[0], poly, 1, deg))
    nz, t2 = t0[0] > er2, scratch((1,), T_val)
    t1[0] = sqrt(where(nz, t0[0], one))
    t2[0] = where(nz, psc, zero) / t1[0]
    if kid == 0:
        return t2[0], zero
    if kid == 1:
        return t2[0] * exp(-param * t1[0]), zero
    t3 = scratch((1,), T_val)
    t3[0] = param * t1[0]
    return t2[0] * cos(t3[0]), t2[0] * sin(t3[0])

@kernel
def unified_anterpolate_kernel(
    pts: Arr[Fin[3], Fin[n_pts], T_val], weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    box_centers: Arr[Fin[3], Fin[n_boxes], T_val],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]], inv_half_h: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    *, dim: Const[int] = 3, q_ord: Const[int] = 4,
):
    """Dim-generic 1D/2D/3D point-to-Chebyshev-mode anterpolation."""
    for b in q_out.dom:
        cs = _box_center_axes(box_centers, b, dim)
        for m in q_out.dom[b]:
            q_out[b, m] = reduce_sum(
                weights[b, lp] * _cheb_prod(
                    _cheb_axes(pts, box_pids[b, lp], cs, inv_half_h, q_ord, dim),
                    modes, m, dim,
                ) for lp in weights.dom[b]
            )

@kernel
def unified_interpolate_kernel(
    pts: Arr[Fin[3], Fin[n_pts], T_val], weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    box_centers: Arr[Fin[3], Fin[n_boxes], T_val],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]], inv_half_h: T_val,
    k_smooth_zero: T_val, u_modes_t: Arr[Fin[n_modes], Fin[n_boxes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val],
    *, dim: Const[int] = 3, q_ord: Const[int] = 4,
):
    """Dim-generic 1D/2D/3D Chebyshev-mode-to-point interpolation."""
    for b in pot_out.dom:
        cs = _box_center_axes(box_centers, b, dim)
        for lp in pot_out.dom[b]:
            ts = _cheb_axes(pts, box_pids[b, lp], cs, inv_half_h, q_ord, dim)
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes_t[m, b] * _cheb_prod(ts, modes, m, dim)
                for m in u_modes_t.dom
            )

@kernel
def unified_cheb_table_1d_kernel(
    pts_ax: Arr[Fin[n_pts], T_val], box_c_ax: Arr[Fin[n_boxes], T_val],
    pt_box: Arr[Fin[n_pts], Fin[n_boxes]], inv_half_h: T_val, one: T_val,
    two: T_val, t_out: Arr[Fin[n_pts], Fin[q_ord], T_val], *, q_ord: Const[int] = 4,
):
    """Evaluate 1D Chebyshev basis ``T_0..T_{q-1}`` once per point."""
    for i in t_out.dom:
        xi = (pts_ax[i] - box_c_ax[pt_box[i]]) * inv_half_h
        t_out[i, 0] = one
        if q_ord > 1:
            t_out[i, 1] = xi
        for k in range(2, q_ord):
            t_out[i, k] = two * xi * t_out[i, k - 1] - t_out[i, k - 2]

@kernel
def unified_anterpolate_tab_c_kernel(
    tabs: Arr[Fin[3], Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]], zero: T_val,
    q_out: Arr[Fin[n_boxes], Fin[n_modes], T_val], *, dim: Const[int] = 3,
):
    """Dim-generic tabulated Native-C 1D/2D/3D modal anterpolation."""
    for b in q_out.dom:
        for m0 in q_out.dom[b]:
            q_out[b, m0] = zero
        for lp in weights.dom[b]:
            pid, wp = box_pids[b, lp], weights[b, lp]
            for m in q_out.dom[b]:
                q_out[b, m] += wp * _tab_prod(tabs, pid, modes, m, dim)

@kernel
def unified_interpolate_tab_c_kernel(
    tabs: Arr[Fin[3], Fin[n_pts], Fin[q_ord], T_val],
    weights: Arr[Fin[n_boxes], bpts, T_val],
    box_pids: Arr[Fin[n_boxes], bpts, Fin[n_pts]],
    modes: Arr[Fin[3], Fin[n_modes], Fin[q_ord]], k_smooth_zero: T_val,
    u_modes: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    pot_out: Arr[Fin[n_boxes], bpts, T_val], *, dim: Const[int] = 3,
):
    """Dim-generic tabulated Native-C 1D/2D/3D modal interpolation."""
    for b in pot_out.dom:
        for lp in pot_out.dom[b]:
            pid = box_pids[b, lp]
            pot_out[b, lp] = -k_smooth_zero * weights[b, lp] + reduce_sum(
                u_modes[b, m] * _tab_prod(tabs, pid, modes, m, dim)
                for m in u_modes.dom[b]
            )

@kernel
def unified_orbit_gather_kernel(
    q_in: Arr[Fin[n_boxes], Fin[n_modes], T_val],
    sbox_idx: Arr[Fin[n_pairs], Fin[n_boxes]],
    perm: Arr[Fin[n_modes], Fin[n_modes]], sgn: Arr[Fin[n_modes], T_val],
    x_pack: Arr[Fin[n_pairs], Fin[n_modes], T_val],
):
    """Gather, permute, and sign-flip source modes for a :math:`B_d` orbit."""
    for p in x_pack.dom:
        sb = sbox_idx[p]
        for m in x_pack.dom[p]:
            x_pack[p, m] = sgn[m] * q_in[sb, perm[m]]

@kernel
def unified_orbit_scatter_kernel(
    y_pack: Arr[Fin[n_pairs], Fin[n_modes], T_val],
    tbox_idx: Arr[Fin[n_pairs], Distinct[Fin[n_boxes]]],
    inv_perm: Arr[Fin[n_modes], Fin[n_modes]], inv_sgn: Arr[Fin[n_modes], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Unpermute, sign-flip, and accumulate target modes for a :math:`B_d` orbit."""
    for p in y_pack.dom:
        tb = tbox_idx[p]
        for m in y_pack.dom[p]:
            u_out[tb, m] += inv_sgn[m] * y_pack[p, inv_perm[m]]

@kernel
def unified_dense_gemm_kernel(
    mat_a: Arr[Fin[n_m], Fin[n_k], T_val], mat_b: Arr[Fin[n_k], Fin[n_n], T_val],
    mat_c: Arr[Fin[n_m], Fin[n_n], T_val],
):
    """Portable 2D dense matrix multiplication ``C = A @ B``."""
    for m in mat_c.dom:
        for n in mat_c.dom[m]:
            mat_c[m, n] = reduce_sum(mat_a[m, k] * mat_b[k, n] for k in mat_b.dom)

@kernel
def unified_tiled_gemm_c_kernel(
    n_gn: Nat, mat_a: Arr[Fin[n_blk], Fin[tile_m], Fin[n_k], T_val],
    mat_b: Arr[Fin[n_k], Fin[n_n], T_val],
    mat_c: Arr[Fin[n_blk], Fin[tile_m], Fin[n_n], T_val],
    *, tile_m: Const[int] = 2, tile_n: Const[int] = 4,
):
    """Register-tiled AVX-512 GEMM for batched :math:`B_d` smooth List 1."""
    for g in mat_c.dom:
        for gn in Fin[n_gn]:
            if gn * tile_n + tile_n <= n_n:
                acc = scratch((tile_m, tile_n), T_val)
                for mi0 in acc.dom:
                    for ni0 in acc.dom[mi0]:
                        acc[mi0, ni0] = 0.0
                for k in mat_b.dom:
                    for mi in acc.dom:
                        av = mat_a[g, mi, k]
                        for ni in acc.dom[mi]:
                            acc[mi, ni] += av * mat_b[k, gn * tile_n + ni]
                for mi1 in acc.dom:
                    for ni1 in acc.dom[mi1]:
                        mat_c[g, mi1, gn * tile_n + ni1] = acc[mi1, ni1]

@kernel
def unified_p2p_ocl_kernel(
    pts: Arr[Fin[3], Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    params: Arr[Fin[11], T_val],
    pot: Arr[Fin[n_out], Fin[n_chunks], Fin[blk], T_val],
    poly: Arr[Fin[2], Fin[deg_p1], T_val] | None = None,
    *, dim: Const[int] = 3, kernel_id: Const[int] = 0, deg_p1: Const[int] = 4,
    n_sq: Const[int] = 0, use_range_reduce: Const[int] = 0,
    use_poly: Const[int] = 0, is_micro: Const[bool] = False, n_out: Const[int] = 1,
):
    """Portable 1D/2D/3D chunked micro-core & direct List-1 P2P (GPU/OpenCL)."""
    zero = params[10]
    for tc in pot.dom[0]:
        for lt in pot.dom[0, tc]:
            if not is_micro:
                pot[0, tc, lt] = zero
                if n_out == 2:
                    pot[1, tc, lt] = zero
            for kn in cnbrs.dom[tc]:
                sc = cnbrs[tc, kn]
                for ls in cw.dom[sc]:
                    r2 = _r2_nd(pts, tc, lt, _pt_axes(pts, sc, ls, dim), dim)
                    kre, kim = _pair_vals(
                        r2, poly, params, dim, kernel_id, deg_p1, n_sq,
                        use_range_reduce, use_poly, is_micro,
                    )
                    sw = cw[sc, ls]
                    pot[0, tc, lt] += sw * kre
                    if (not is_micro) and n_out == 2:
                        pot[1, tc, lt] += sw * kim

@kernel
def unified_p2p_c_kernel(
    pts: Arr[Fin[3], Fin[n_chunks], Fin[blk], T_val],
    cw: Arr[Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    cnbrs: Arr[Fin[n_chunks], cnbr, Fin[n_chunks]],
    params: Arr[Fin[11], T_val],
    pot: Arr[Fin[n_out], Fin[n_chunks], Fin[n_rhs], Fin[blk], T_val],
    poly: Arr[Fin[2], Fin[deg_p1], T_val] | None = None,
    *, dim: Const[int] = 3, blk: Const[int] = 4, kernel_id: Const[int] = 0,
    deg_p1: Const[int] = 4, n_sq: Const[int] = 0, use_range_reduce: Const[int] = 0,
    use_poly: Const[int] = 0, is_micro: Const[bool] = False, n_out: Const[int] = 1,
):
    """Unified single/multi-RHS AVX-512 SIMD micro-core & direct List-1 P2P."""
    zero = params[10]
    for tc in pot.dom[0]:
        if not is_micro:
            for r0 in pot.dom[0, tc]:
                for lt0 in pot.dom[0, tc, r0]:
                    pot[0, tc, r0, lt0] = zero
                    if n_out == 2:
                        pot[1, tc, r0, lt0] = zero
        if poly is not None:
            pbuf = scratch((2, deg_p1), T_val)
            for d0 in pbuf.dom[0]:
                pbuf[0, d0], pbuf[1, d0] = poly[0, d0], poly[1, d0]
        for kn in cnbrs.dom[tc]:
            sc = cnbrs[tc, kn]
            for ls in pts.dom[0, sc]:
                spos = scratch((3,), T_val)
                for a in unroll_dim(dim):
                    spos[a] = pts[a, sc, ls]
                k_re, k_im = scratch((blk,), T_val), scratch((blk,), T_val)
                for lt in k_re.dom:
                    r2 = _r2_nd(pts, tc, lt, _spos_axes(spos, dim), dim)
                    kre, kim = _pair_vals(
                        r2, pbuf if poly is not None else None, params, dim,
                        kernel_id, deg_p1, n_sq, use_range_reduce, use_poly,
                        is_micro,
                    )
                    k_re[lt] = kre
                    if (not is_micro) and n_out == 2:
                        k_im[lt] = kim
                for ri in pot.dom[0, tc]:
                    wv = scratch((1,), T_val)
                    wv[0] = cw[sc, ri, ls]
                    for lt2 in k_re.dom:
                        pot[0, tc, ri, lt2] += k_re[lt2] * wv[0]
                        if (not is_micro) and n_out == 2:
                            pot[1, tc, ri, lt2] += k_im[lt2] * wv[0]

for _d in (1, 2, 3):
    _mc = unified_p2p_c_kernel.specialize(dim=_d, is_micro=True, n_out=1, poly=True)
    globals().update({
        f"unified_anterpolate_{_d}d_kernel":
            unified_anterpolate_kernel.specialize(dim=_d),
        f"unified_interpolate_{_d}d_kernel":
            unified_interpolate_kernel.specialize(dim=_d),
        f"unified_anterpolate_{_d}d_tab_c_kernel":
            unified_anterpolate_tab_c_kernel.specialize(dim=_d),
        f"unified_interpolate_{_d}d_tab_c_kernel":
            unified_interpolate_tab_c_kernel.specialize(dim=_d),
        f"unified_microcore_short_{_d}d_kernel":
            unified_p2p_ocl_kernel.specialize(
                dim=_d, is_micro=True, n_out=1, poly=True
            ),
        f"unified_microcore_short_{_d}d_simd_c_kernel": _mc,
        **({f"unified_microcore_short_{_d}d_mrhs_c_kernel": _mc} if _d >= 2 else {}),
    })
for _nm, _kw, _m in (
    ("1d", {"dim": 1, "poly": None}, False),
    ("2d_laplace", {"dim": 2, "kernel_id": 0, "poly": None}, False),
    ("2d_poly", {"dim": 2, "kernel_id": 1, "poly": True}, True),
    ("3d", {"dim": 3, "use_poly": 0, "poly": None}, True),
    ("3d_yukawa_poly",
     {"dim": 3, "kernel_id": 1, "use_poly": 1, "poly": True}, True),
    ("3d_helmholtz_poly",
     {"dim": 3, "kernel_id": 2, "use_poly": 1, "n_out": 2, "poly": True}, True),
):
    _ck = unified_p2p_c_kernel.specialize(**_kw)
    globals().update({
        f"unified_direct_p2p_{_nm}_kernel": unified_p2p_ocl_kernel.specialize(**_kw),
        f"unified_direct_p2p_{_nm}_simd_c_kernel": _ck,
        **({f"unified_direct_p2p_{_nm}_mrhs_c_kernel": _ck} if _m else {}),
    })
del _d, _mc, _nm, _kw, _m, _ck
