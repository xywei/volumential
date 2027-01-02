# SPDX-License-Identifier: MIT
"""O(p^3) rotate-shift-rotate (RSR) octant M2M/L2L operators for ExpM2L."""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import gammaln

from volumential.fmm import pde_recurrence as _pr
from volumential.fmm.exp_m2l import harmonics as _h
from volumential.fmm.taylor_m2l._native_c._mirrors import _HostObj
from volumential.fmm.taylor_m2l.basis._polynomial import _freeze
from volumential.fmm.taylor_m2l.rsr_m2m import _cyclic_ops as _co
from volumential.fmm.taylor_m2l.rsr_m2m._wigner import _wigner_dy_block_cached


#: Order threshold where :math:`O(p^3)` RSR M2M/L2L beats ``"dense_wh"``.
AUTO_EXP_RSR_ORDER_THRESHOLD: int = 10
_EXP_RSR_BETA_DIAG: float = math.acos(1.0 / math.sqrt(3.0))
_EXP_RSR_R_DIAG: float = math.sqrt(3.0) / 4.0
_GPU_2D_NAMES = (
    "sh_of_nch", "mask_nch", "deg_of_sh", "ch_of_sh", "sz_sign_nch", "half_pow_n",
    "tz_ev_gpu_2d", "tz_od_gpu_2d", "tz_l2l_ev_gpu_2d", "tz_l2l_od_gpu_2d",
    "c_gpu_2d", "ct_gpu_2d",
)


def _qkb(val: float) -> float:
    return 0.0 if (g := float(val)) == 0.0 else float(f"{g:.12g}")


def resolve_exp_m2m_mode(
    m2m_mode: str, order: int, *, backend: str = "loopty-c", device: Any = None,
    dtype: Any = np.float64, kappa: float = 0.0,
) -> Literal["dense_wh", "rotate_shift_rotate"]:
    """Resolve *m2m_mode* to ``'dense_wh'`` or ``'rotate_shift_rotate'``."""
    norm = str(m2m_mode).strip().lower()
    if norm in ("dense_wh", "rotate_shift_rotate"):
        return norm  # type: ignore[return-value]
    if norm != "auto":
        raise ValueError(
            f"unknown m2m_mode={m2m_mode!r}; "
            "expected 'auto', 'dense_wh', or 'rotate_shift_rotate'"
        )
    if (p := int(order)) < AUTO_EXP_RSR_ORDER_THRESHOLD:
        return "dense_wh"
    cl = sys.modules.get("pyopencl")
    if (
        str(backend).strip().lower() == "opencl" and device is not None
        and cl is not None
        and (int(getattr(device, "type", 0)) & int(cl.device_type.GPU))
    ):
        if float(kappa) > 0.0:
            return "dense_wh"
        from volumential.fmm._exp_m2l_native_c import _select_gpu_cyclic_deg_cap

        dt, lmem = np.dtype(dtype), int(getattr(device, "local_mem_size", 49152))
        caps = _select_gpu_cyclic_deg_cap(p, dt)
        if caps is None or 8 * caps[0] * caps[1] * dt.itemsize > lmem // 2:
            return "dense_wh"
    return "rotate_shift_rotate"


class ExpRSROperators(_HostObj):
    """Immutable :math:`O(p^3)` Rotate--:math:`z`-Shift--Rotate M2M/L2L tables."""

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of unique :math:`O(p^3)` FP64 RSR operator tables."""
        ks = (
            ("c_vals", "tz_vals", "sz_sign", "half_pow") if self.is_cyclic
            else ("dy_vals", "z_m2m_vals", "rz_cos", "rz_sin", "s_inv", "dk_signs")
        )
        return sum(int(getattr(self, k).nbytes) for k in ks)


@lru_cache(maxsize=128)
def _wigner_dy_exp_block_cached(
    ell: int, beta_key: float
) -> tuple[np.ndarray, np.ndarray]:
    dc, ds = _wigner_dy_block_cached(ell, beta_key)
    if ell == 0:
        return dc, ds
    ss = np.where(np.arange(1, ell + 1) & 1, -1.0, 1.0)
    sc = np.concatenate(([1.0], ss))
    d_c = np.ascontiguousarray(sc[:, None] * dc * sc[None, :], np.float64)
    d_s = np.ascontiguousarray(ss[:, None] * ds * ss[None, :], np.float64)
    _freeze(d_c, d_s)
    return d_c, d_s


def _pack_csr_blocks_exp(
    n_rows: int, blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *, drop_zeros: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not drop_zeros:
        return _co._pack_block_diag_csr(n_rows, blocks)
    return _co._pack_block_diag_csr(n_rows, [
        (np.array([int(r)], np.int32), np.ascontiguousarray(ca[nz], np.int32),
         np.ascontiguousarray(vr[nz][None], np.float64))
        for r_ids, c_ids, mat in blocks for ca in (np.asarray(c_ids, np.int32),)
        for i_r, r in enumerate(r_ids) for vr in (np.asarray(mat[i_r], np.float64),)
        for nz in (vr != 0.0,) if np.any(nz)
    ])


def _precompute_yukawa_gaunt_basis(
    p: int, gamma_c: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = 2 * p + 1
    u_gl, w_gl = leggauss(q)
    p_nu = np.ascontiguousarray(legvander(u_gl, q - 1).T, np.float64)
    hat_i = np.ascontiguousarray(_pr.reduced_spherical_bessel_i(
        q - 1, np.array([2.0 * gamma_c * _EXP_RSR_R_DIAG], np.float64)
    )[0])
    ldf = np.zeros(q, np.float64)
    if q > 1:
        ldf[1:] = np.cumsum(np.log(2.0 * np.arange(1, q, dtype=np.float64) + 1.0))
    return u_gl, w_gl, p_nu, hat_i, ldf


def _binomial_z_shift_block(
    p: int, m: int, log_shift: float, *, include_half_pow: bool
) -> np.ndarray:
    nv = np.arange(m, p + 1, dtype=np.float64)
    lg = 0.5 * (gammaln(nv - m + 1.0) + gammaln(nv + m + 1.0))
    dn = nv[:, None] - nv[None, :]
    lo = dn >= 0.0
    z_m = np.ascontiguousarray(np.where(lo, np.exp(
        (-nv[None, :] * math.log(2.0) if include_half_pow else 0.0)
        + np.where(dn > 0.0, dn * log_shift, 0.0) + lg[:, None] - lg[None, :]
        - gammaln(np.where(lo, dn + 1.0, 1.0))
    ), 0.0), np.float64)
    _freeze(z_m)
    return z_m


def _compute_exp_z_shift_block(
    p: int, m: int, gamma_c: float,
    yukawa_basis: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    n_m, log2, log_r0 = p - m + 1, math.log(2.0), math.log(_EXP_RSR_R_DIAG)
    if gamma_c == 0.0:
        return _binomial_z_shift_block(p, m, log_r0, include_half_pow=True)
    u_gl, w_gl, p_nu, hat_i, ldf = (
        _precompute_yukawa_gaunt_basis(p, gamma_c)
        if yukawa_basis is None else yukawa_basis
    )
    pt, nu_i = _co._p_tilde_table(p, m, u_gl), np.arange(2 * p + 1, dtype=np.int32)
    nu_f = nu_i.astype(np.float64)
    nu_b = np.exp(nu_f * (log2 + log_r0) - ldf + np.log(2.0 * nu_f + 1.0)) * hat_i
    gp = np.power(gamma_c, np.arange(4 * p + 1, dtype=np.float64))
    nv = np.arange(m, p + 1, dtype=np.int32)
    np_c, nc_r = nv[:, None], nv[None, :]
    lsc = (
        -np_c.astype(np.float64) * log2 + ldf[np_c] - ldf[nc_r]
        + 0.5 * np.log((2.0 * nc_r + 1.0) / (2.0 * np_c + 1.0))
    )
    sc_m, abs_nb = np.exp(lsc), np.abs(nu_b)
    z_m, gc = np.empty((n_m, n_m)), np.ones((n_m, n_m))
    for i_p in range(n_m):
        np_ = m + i_p
        gr = (pt * (pt[i_p] * w_gl)[None, :]) @ p_nu.T
        pw = nu_i[None, :] + nv[:, None] - np_
        ok = (
            (nu_i[None, :] >= np.abs(np_ - nv)[:, None])
            & (nu_i[None, :] <= (np_ + nv)[:, None]) & ((pw & 1) == 0)
        )
        tm = gr * np.where(ok, gp[np.clip(pw, 0, 4 * p)], 0.0)
        sg = tm @ nu_b
        z_m[i_p] = sc_m[i_p] * sg
        gc[i_p] = (np.abs(tm) @ abs_nb) / np.maximum(np.abs(sg), 1e-300)
    a_sh = 2.0 * gamma_c * _EXP_RSR_R_DIAG
    if a_sh > 4.0 and bool(np.any(gc > 1e2)):
        u2, w2 = leggauss(max(2 * p + 4, math.ceil(2.0 * p + 2.0 * a_sh + 20.0)))
        pt2, we = _co._p_tilde_table(p, m, u2), np.exp(a_sh * (u2 - 1.0)) * w2
        ig = (pt2 * we[None, :]) @ pt2.T
        qc = ((np.abs(pt2) * we[None, :]) @ np.abs(pt2).T) / np.maximum(
            np.abs(ig), 1e-300
        )
        zq = np.exp(np.clip(
            lsc + a_sh + (nc_r - np_c) * math.log(gamma_c), -700.0, 700.0
        )) * ig
        z_m = np.where((gc > 1e2) & (qc < gc) & np.isfinite(zq), zq, z_m)
    if not np.all(np.isfinite(z_m)):
        raise ValueError(
            "Yukawa RSR axial z-shift is non-finite; kappa*b_child is too large"
        )
    z_m = np.ascontiguousarray(z_m, np.float64)
    _freeze(z_m)
    return z_m


def _build_cyclic_gpu_2d_tables(
    p: int, c_offs: np.ndarray, c_cols: np.ndarray, c_vals: np.ndarray,
    tz_offs: np.ndarray, tz_cols: np.ndarray, tz_vals: np.ndarray,
    sz_par: np.ndarray, sz_sign: np.ndarray, mode_ell: np.ndarray,
) -> tuple[np.ndarray, ...]:
    nd, nc, n_sh = p + 1, 2 * p + 1, (p + 1) ** 2
    sh_n, mask, sz_n = (
        np.zeros((nd, nc), np.int32), np.zeros((nd, nc)), np.ones((nd, nc))
    )
    deg = np.ascontiguousarray(mode_ell, np.int32)
    idx = np.arange(n_sh, dtype=np.int32)
    ch = (idx - deg * deg).astype(np.int32)
    sh_n[deg, ch], mask[deg, ch], sz_n[deg, ch] = idx, 1.0, sz_sign
    c2 = np.zeros((nc, nd, nc))
    te, to = np.zeros((nd, nd, nc)), np.zeros((nd, nd, nc))
    rc = np.repeat(idx, np.diff(c_offs))
    c2[ch[c_cols], deg[rc], ch[rc]] = c_vals
    rt = np.repeat(idx, np.diff(tz_offs))
    odd = sz_par[rt] != 0
    te[deg[tz_cols[~odd]], deg[rt[~odd]], ch[rt[~odd]]] = tz_vals[~odd]
    to[deg[tz_cols[odd]], deg[rt[odd]], ch[rt[odd]]] = tz_vals[odd]
    out = (
        sh_n, mask, deg, ch, sz_n, np.power(0.5, np.arange(nd, dtype=float)),
        te, to, np.ascontiguousarray(np.swapaxes(te, 0, 1)),
        np.ascontiguousarray(np.swapaxes(to, 0, 1)),
        c2, np.ascontiguousarray(np.swapaxes(c2, 0, 2)),
    )
    _freeze(*out)
    return out


def _build_cyclic_c_prime_csr(
    p: int, pars: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_sh, w_zy = (p + 1) ** 2, _h.build_wigner_axis_rotations(p)[0]
    cb, ctb = [], []
    for ell in range(p + 1):
        b, w = ell * ell, 2 * ell + 1
        blk, pe = w_zy[b : b + w, b : b + w], pars[b : b + w]
        rp = ((pe >> 2) & 1) | ((pe & 1) << 1) | (((pe >> 1) & 1) << 2)
        for sec in range(8):
            if (cl := np.flatnonzero(rp == sec)).size == 0:
                continue
            rl = np.flatnonzero(pe == sec)
            ri, ci = (b + rl).astype(np.int32), (b + cl).astype(np.int32)
            sub = np.ascontiguousarray(blk[np.ix_(rl, cl)], np.float64)
            cb.append((ri, ci, sub))
            ctb.append((ci, ri, np.ascontiguousarray(sub.T)))
    return (*_pack_csr_blocks_exp(n_sh, cb), *_pack_csr_blocks_exp(n_sh, ctb))


def _put_csr(
    fields: dict[str, Any], pfxs: tuple[str, ...], arrs: tuple[np.ndarray, ...]
) -> None:
    for i, pfx in enumerate(pfxs):
        fields[f"{pfx}_offs"], fields[f"{pfx}_cols"], fields[f"{pfx}_vals"] = (
            arrs[3 * i : 3 * i + 3]
        )


def _pack_z_shift_blocks(
    p: int, n_sh: int, z_blocks: list[np.ndarray], eo_mask: np.ndarray,
    *, drop_zeros: bool,
) -> tuple[np.ndarray, ...]:
    mb, eb, ob = [], [], []
    for m, z_m in enumerate(z_blocks):
        for cs in (0,) if m == 0 else (0, 1):
            loc = 0 if m == 0 else 2 * m - 1 + cs
            ids = np.array([el * el + loc for el in range(m, p + 1)], np.int32)
            mb.append((ids, ids, z_m))
            ev = eo_mask[ids] == 0
            for mask, dst in ((ev, eb), (~ev, ob)):
                if np.any(mask):
                    dst.append((ids, ids[mask], np.ascontiguousarray(z_m[mask].T)))
    return (
        *_pack_csr_blocks_exp(n_sh, mb, drop_zeros=drop_zeros),
        *_pack_csr_blocks_exp(n_sh, eb, drop_zeros=drop_zeros),
        *_pack_csr_blocks_exp(n_sh, ob, drop_zeros=drop_zeros),
    )


@lru_cache(maxsize=128)
def _build_exp_rsr_ops_cached(
    order: int, kappa_b_child_key: float
) -> ExpRSROperators:
    p, gc = int(order), float(kappa_b_child_key)
    n_sh, cyc, pars = (p + 1) ** 2, gc == 0.0, _h._sh_mode_parities(p)
    mell = np.repeat(np.arange(p + 1, dtype=np.int32), 2 * np.arange(p + 1) + 1)
    fd: dict[str, Any] = {
        "order": p, "n_sh": n_sh, "kappa_b_child": gc, "is_cyclic": cyc,
    }
    if cyc:
        cp = _build_cyclic_c_prime_csr(p, pars)
        sz_p = np.ascontiguousarray((pars >> 2) & 1, np.int32)
        sz_s = np.where(sz_p != 0, -1.0, 1.0).astype(np.float64)
        hp = np.power(0.5, mell.astype(np.float64))
        zb = [
            _binomial_z_shift_block(p, m, math.log(0.25), include_half_pow=False)
            for m in range(p + 1)
        ]
        tz = _pack_z_shift_blocks(p, n_sh, zb, sz_p, drop_zeros=True)
        gpu = _build_cyclic_gpu_2d_tables(
            p, cp[0], cp[1], cp[2], tz[0], tz[1], tz[2], sz_p, sz_s, mell
        )
        _freeze(sz_p, sz_s, hp)
        _put_csr(fd, ("c", "ct"), cp)
        _put_csr(fd, ("tz", "tz_l2l_ev", "tz_l2l_od"), tz)
        return ExpRSROperators(
            **fd, z_blocks_by_m=tuple(zb), sz_par=sz_p, sz_sign=sz_s, half_pow=hp,
            **dict(zip(_GPU_2D_NAMES, gpu, strict=True)),
        )
    bk, dyf, dyt = float(f"{-_EXP_RSR_BETA_DIAG:.15g}"), [], []
    rc, rs, rp = np.ones(n_sh), np.zeros(n_sh), np.arange(n_sh, dtype=np.int32)
    for ell in range(p + 1):
        b = ell * ell
        dc, ds = _wigner_dy_exp_block_cached(ell, bk)
        ci = np.array([b] + [b + 2 * m - 1 for m in range(1, ell + 1)], np.int32)
        dyf.append((ci, ci, dc))
        dyt.append((ci, ci, dc.T))
        if ell > 0:
            ms = np.arange(1, ell + 1, dtype=np.int32)
            ic, is_ = b + 2 * ms - 1, b + 2 * ms
            dyf.append((is_, is_, ds))
            dyt.append((is_, is_, ds.T))
            ca, sa = np.cos(ms * (math.pi / 4.0)), np.sin(ms * (math.pi / 4.0))
            rc[ic], rs[ic], rp[ic] = ca, -sa, is_
            rc[is_], rs[is_], rp[is_] = ca, sa, ic
    s_inv = np.where((mell & 1) != 0, -1.0, 1.0).astype(np.float64)
    dk = np.array([
        np.where((np.bitwise_count(k & pars) & 1) != 0, -1.0, 1.0) for k in range(4)
    ], np.float64)
    yb = _precompute_yukawa_gaunt_basis(p, gc)
    zb = [_compute_exp_z_shift_block(p, m, gc, yb) for m in range(p + 1)]
    z_eo = np.ascontiguousarray(mell & 1, np.int32)
    _freeze(rc, rs, rp, s_inv, dk, z_eo)
    _put_csr(
        fd, ("dy", "dy_t"),
        (*_pack_csr_blocks_exp(n_sh, dyf), *_pack_csr_blocks_exp(n_sh, dyt)),
    )
    _put_csr(
        fd, ("z_m2m", "z_l2l_ev", "z_l2l_od"),
        _pack_z_shift_blocks(p, n_sh, zb, z_eo, drop_zeros=False),
    )
    return ExpRSROperators(
        **fd, z_m2m_row_eo=z_eo, rz_cos=rc, rz_sin=rs, rz_partner=rp,
        s_inv=s_inv, dk_signs=dk, z_blocks_by_m=tuple(zb),
    )


def build_exp_rsr_m2m_operators(
    order: int, *, kappa_b_child: float = 0.0
) -> ExpRSROperators:
    """Return cached :math:`O(p^3)` RSR M2M/L2L operators (Laplace or Yukawa)."""
    return _build_exp_rsr_ops_cached(int(order), _qkb(kappa_b_child))


def _apply_csr_batched(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    return _co._apply_csr_batch(
        offs, cols, vals, x.reshape(-1, x.shape[-1])
    ).reshape(x.shape)


def _csr_op(
    ops: ExpRSROperators, pfx: str, x: np.ndarray, *, ax1: bool = False
) -> np.ndarray:
    o, c = getattr(ops, f"{pfx}_offs"), getattr(ops, f"{pfx}_cols")
    v = getattr(ops, f"{pfx}_vals").astype(x.dtype, copy=False)
    if ax1:
        return np.moveaxis(_apply_csr_batched(o, c, v, np.moveaxis(x, 1, -1)), -1, 1)
    return _apply_csr_batched(o, c, v, x)


def _apply_rz(
    ops: ExpRSROperators, x: np.ndarray, *, inv: bool = False
) -> np.ndarray:
    c, s = ops.rz_cos[None, :, None], ops.rz_sin[None, :, None]
    xp = x[:, ops.rz_partner, :]
    return c * x + s * xp if inv else c * x - s * xp


def apply_exp_rsr_m2m_numpy(
    ops: ExpRSROperators, mp_child: np.ndarray, child_ids: np.ndarray,
    child_valid: np.ndarray, parent_local_ids: np.ndarray, mp_parent: np.ndarray,
) -> None:
    """Reference NumPy execution of :math:`O(p^3)` RSR M2M."""
    if (n_par := int(child_ids.shape[0])) == 0:
        return
    dt, n_sh = mp_parent.dtype, ops.n_sh
    if ops.is_cyclic:
        sz = ops.sz_sign.astype(dt, copy=False)
        hp = ops.half_pow.astype(dt, copy=False)[None]
        tv = ops.tz_vals.astype(dt, copy=False)

        def _col(vp: np.ndarray, vn: np.ndarray) -> np.ndarray:
            return _csr_op(ops, "c", _co._apply_axial_eo_batch(
                ops.tz_offs, ops.tz_cols, tv, ops.sz_par, sz, vp, vn
            ))

        b4 = [_col(
            mp_child[child_ids[:, s]] * child_valid[:, s : s + 1] * hp,
            mp_child[child_ids[:, s + 4]] * child_valid[:, s + 4 : s + 5] * hp,
        ) for s in range(4)]
        mp_parent[parent_local_ids] += _col(_col(b4[0], b4[2]), _col(b4[1], b4[3]))
        return
    eo_in = np.zeros((n_par, n_sh, 8), dt)
    for k in range(4):
        dk_k = ops.dk_signs[k][None]
        mp = mp_child[child_ids[:, k]] * child_valid[:, k : k + 1] * dk_k
        mn = (
            mp_child[child_ids[:, k ^ 7]] * child_valid[:, (k ^ 7) : (k ^ 7) + 1]
            * (dk_k * ops.s_inv[None])
        )
        eo_in[:, :, k], eo_in[:, :, k + 4] = mp + mn, mp - mn
    er = _csr_op(ops, "dy_t", _apply_rz(ops, eo_in), ax1=True)
    zo = np.where(
        ops.z_m2m_row_eo[None, :, None] == 0,
        _csr_op(ops, "z_m2m", er[:, :, :4], ax1=True),
        _csr_op(ops, "z_m2m", er[:, :, 4:], ax1=True),
    )
    prz = _apply_rz(ops, _csr_op(ops, "dy", zo, ax1=True), inv=True)
    mp_parent[parent_local_ids] += np.sum(prz * ops.dk_signs.T[None], axis=2)


def apply_exp_rsr_l2l_numpy(
    ops: ExpRSROperators, loc_parent: np.ndarray, parent_local_ids: np.ndarray,
    active_child_parent: np.ndarray, active_child_oct: np.ndarray,
    active_child_dst: np.ndarray, loc_child: np.ndarray,
) -> None:
    """Reference NumPy execution of exact-transpose :math:`O(p^3)` RSR L2L."""
    if (n_par := int(parent_local_ids.size)) == 0 or active_child_dst.size == 0:
        return
    dt, n_sh = loc_child.dtype, ops.n_sh
    if ops.is_cyclic:
        sz = ops.sz_sign.astype(dt, copy=False)
        hp = ops.half_pow.astype(dt, copy=False)[None]
        ev = ops.tz_l2l_ev_vals.astype(dt, copy=False)
        od = ops.tz_l2l_od_vals.astype(dt, copy=False)

        def _exp(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return _co._apply_axial_tr_eo_batch(
                ops.tz_l2l_ev_offs, ops.tz_l2l_ev_cols, ev, ops.tz_l2l_od_offs,
                ops.tz_l2l_od_cols, od, sz, _csr_op(ops, "ct", u),
            )

        b20, b21 = _exp(loc_parent[parent_local_ids])
        u0, u2 = _exp(b20)
        u1, u3 = _exp(b21)
        b8 = np.empty((8, n_par, n_sh), dt)
        for s, bs in enumerate((u0, u1, u2, u3)):
            up, un = _exp(bs)
            b8[s], b8[s + 4] = up * hp, un * hp
        loc_child[active_child_dst] += b8[active_child_oct, active_child_parent]
        return
    lp = loc_parent[parent_local_ids][:, :, None] * ops.dk_signs.T[None]
    pr = _csr_op(ops, "dy_t", _apply_rz(ops, lp), ax1=True)
    er = np.concatenate((
        _csr_op(ops, "z_l2l_ev", pr, ax1=True),
        _csr_op(ops, "z_l2l_od", pr, ax1=True),
    ), axis=2)
    erz = _apply_rz(ops, _csr_op(ops, "dy", er, ax1=True), inv=True)
    os_ = np.empty((8, n_sh), dt)
    os_[:4] = ops.dk_signs.astype(dt, copy=False)
    os_[7:3:-1] = (ops.dk_signs * ops.s_inv[None]).astype(dt, copy=False)
    oc = np.asarray(active_child_oct, np.intp)
    pi = np.asarray(active_child_parent, np.intp)
    kk, sg = np.where(oc < 4, oc, oc ^ 7), np.where(oc < 4, 1.0, -1.0).astype(dt)
    loc_child[active_child_dst] += os_[oc] * (
        erz[pi, :, kk] + sg[:, None] * erz[pi, :, kk + 4]
    )


@lru_cache(maxsize=64)
def _build_octant_m2m_cached(order: int, kappa_b_child_key: float) -> np.ndarray:
    ops = _build_exp_rsr_ops_cached(int(order), float(kappa_b_child_key))
    eye = np.eye(ops.n_sh, dtype=np.float64)
    if ops.is_cyclic:
        cur = (eye * ops.half_pow[:, None]).T
        for _ in range(3):
            cur = _csr_op(ops, "c", _csr_op(ops, "tz", cur))
        return np.ascontiguousarray(cur.T, np.float64)
    cur = _apply_rz(ops, eye[None])
    for pfx in ("dy_t", "z_m2m", "dy"):
        cur = _csr_op(ops, pfx, cur, ax1=True)
    return np.ascontiguousarray(_apply_rz(ops, cur, inv=True)[0], np.float64)


def build_octant_m2m_matrix(order: int, *, kappa_b_child: float = 0.0) -> np.ndarray:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix."""
    return _build_octant_m2m_cached(int(order), _qkb(kappa_b_child))
