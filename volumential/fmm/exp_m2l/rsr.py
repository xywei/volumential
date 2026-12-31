# SPDX-License-Identifier: MIT
"""O(p^3) rotate-shift-rotate (RSR) octant M2M/L2L operators for ExpM2L."""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential.fmm import pde_recurrence as _pr
from volumential.fmm.exp_m2l import harmonics as _h
from volumential.fmm.taylor_m2l.rsr_m2m import _cyclic_ops as _co
from volumential.fmm.taylor_m2l.rsr_m2m._wigner import _wigner_dy_block_cached


#: Order threshold where :math:`O(p^3)` RSR M2M/L2L beats ``"dense_wh"``.
AUTO_EXP_RSR_ORDER_THRESHOLD: int = 10
_EXP_RSR_BETA_DIAG: float = math.acos(1.0 / math.sqrt(3.0))
_EXP_RSR_R_DIAG: float = math.sqrt(3.0) / 4.0


def _freeze(*arrs: np.ndarray) -> None:
    """Mark all provided NumPy arrays read-only in-place."""
    for a in arrs:
        a.setflags(write=False)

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
    if (p_int := int(order)) < AUTO_EXP_RSR_ORDER_THRESHOLD:
        return "dense_wh"
    cl_mod = sys.modules.get("pyopencl")
    if (
        str(backend).strip().lower() == "opencl" and device is not None
        and cl_mod is not None
        and (int(getattr(device, "type", 0)) & int(cl_mod.device_type.GPU))
    ):
        if float(kappa) > 0.0:
            return "dense_wh"
        from volumential.fmm._exp_m2l_native_c import _select_gpu_cyclic_deg_cap

        dt, lmem = np.dtype(dtype), int(getattr(device, "local_mem_size", 48 * 1024))
        caps = _select_gpu_cyclic_deg_cap(p_int, dt)
        if caps is None or 8 * caps[0] * caps[1] * dt.itemsize > lmem // 2:
            return "dense_wh"
    return "rotate_shift_rotate"

class ExpRSROperators:
    """Immutable :math:`O(p^3)` Rotate--:math:`z`-Shift--Rotate M2M/L2L tables."""

    def __init__(self, **fields: Any) -> None:
        object.__setattr__(self, "__dict__", dict(fields))
    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"ExpRSROperators is immutable (cannot set {name!r})")
    def __getattr__(self, name: str) -> Any:
        raise AttributeError(name)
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
    """Return half-size orthogonal Wigner :math:`R_y(\\beta)` blocks for Ferrers."""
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
    """Pack dense ``(row_ids, col_ids, mat)`` blocks into CSR arrays."""
    if not drop_zeros:
        return _co._pack_block_diag_csr(n_rows, blocks)
    filt = [
        (np.array([int(r)], np.int32), np.ascontiguousarray(ca[nz], np.int32),
         np.ascontiguousarray(vr[nz][None], np.float64))
        for r_ids, c_ids, mat in blocks for ca in (np.asarray(c_ids, np.int32),)
        for i_r, r in enumerate(r_ids) for vr in (np.asarray(mat[i_r], np.float64),)
        for nz in (vr != 0.0,) if np.any(nz)
    ]
    return _co._pack_block_diag_csr(n_rows, filt)


def _precompute_yukawa_gaunt_basis(
    p: int, gamma_c: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute shared GL nodes, :math:`P_\\nu`, :math:`\\hat{i}_\\nu`, ``ldf``."""
    q = 2 * p + 1
    u_gl, w_gl = leggauss(q)
    p_nu = np.ascontiguousarray(legvander(u_gl, q - 1).T, np.float64)
    a = np.array([2.0 * gamma_c * _EXP_RSR_R_DIAG], dtype=np.float64)
    hat_i = np.ascontiguousarray(_pr.reduced_spherical_bessel_i(q - 1, a)[0])
    ldf = np.zeros(q, dtype=np.float64)
    if q > 1:
        ldf[1:] = np.cumsum(np.log(2.0 * np.arange(1, q, dtype=np.float64) + 1.0))
    return u_gl, w_gl, p_nu, hat_i, ldf


def _binomial_z_shift_block(
    p: int, m: int, log_shift: float, *, include_half_pow: bool
) -> np.ndarray:
    """Closed-form lower-triangular Laplace axial ``z``-shift block for *m*."""
    n_m, log2 = p - m + 1, math.log(2.0)
    z_m = np.zeros((n_m, n_m), dtype=np.float64)
    lg = [
        0.5 * (math.lgamma(n - m + 1) + math.lgamma(n + m + 1))
        for n in range(m, p + 1)
    ]
    for i_p in range(n_m):
        for i_c in range(i_p + 1):
            dn = i_p - i_c
            z_m[i_p, i_c] = math.exp(
                (-(m + i_c) * log2 if include_half_pow else 0.0)
                + (dn * log_shift if dn > 0 else 0.0)
                + lg[i_p] - lg[i_c] - math.lgamma(dn + 1)
            )
    _freeze(z_m)
    return z_m


def _compute_exp_z_shift_block(
    p: int, m: int, gamma_c: float,
    yukawa_basis: tuple[np.ndarray, ...] | None = None,
) -> np.ndarray:
    """Compute exact axial :math:`z`-shift M2M block ``Z_m(+r_0)``."""
    n_m, log2, log_r0 = p - m + 1, math.log(2.0), math.log(_EXP_RSR_R_DIAG)
    if gamma_c == 0.0:
        return _binomial_z_shift_block(p, m, log_r0, include_half_pow=True)
    u_gl, w_gl, p_nu, hat_i, ldf = (
        _precompute_yukawa_gaunt_basis(p, gamma_c)
        if yukawa_basis is None else yukawa_basis
    )
    pt, nu_i = _co._p_tilde_table(p, m, u_gl), np.arange(2 * p + 1, dtype=np.int32)
    nu_f = nu_i.astype(np.float64)
    nu_base = np.exp(nu_f * (log2 + log_r0) - ldf + np.log(2.0 * nu_f + 1.0)) * hat_i
    g_pows = np.power(gamma_c, np.arange(4 * p + 1, dtype=np.float64))
    nv = np.arange(m, p + 1, dtype=np.int32)
    np_col, nc_row = nv[:, None], nv[None, :]
    log_sc = (
        -np_col.astype(np.float64) * log2 + ldf[np_col] - ldf[nc_row]
        + 0.5 * np.log((2.0 * nc_row + 1.0) / (2.0 * np_col + 1.0))
    )
    sc_mat, abs_nb = np.exp(log_sc), np.abs(nu_base)
    z_m, g_cond = np.empty((n_m, n_m)), np.ones((n_m, n_m))
    for i_p in range(n_m):
        np_ = m + i_p
        g_row = (pt * (pt[i_p] * w_gl)[None, :]) @ p_nu.T
        pw = nu_i[None, :] + nv[:, None] - np_
        ok = (
            (nu_i[None, :] >= np.abs(np_ - nv)[:, None])
            & (nu_i[None, :] <= (np_ + nv)[:, None]) & ((pw & 1) == 0)
        )
        terms = g_row * np.where(ok, g_pows[np.clip(pw, 0, 4 * p)], 0.0)
        signed = terms @ nu_base
        z_m[i_p] = sc_mat[i_p] * signed
        g_cond[i_p] = (np.abs(terms) @ abs_nb) / np.maximum(np.abs(signed), 1e-300)
    a_sh = 2.0 * gamma_c * _EXP_RSR_R_DIAG
    if a_sh > 4.0 and bool(np.any(g_cond > 1e2)):
        u2, w2 = leggauss(max(2 * p + 4, math.ceil(2.0 * p + 2.0 * a_sh + 20.0)))
        pt2, we = _co._p_tilde_table(p, m, u2), np.exp(a_sh * (u2 - 1.0)) * w2
        integ = (pt2 * we[None, :]) @ pt2.T
        qc = ((np.abs(pt2) * we[None, :]) @ np.abs(pt2).T) / np.maximum(
            np.abs(integ), 1e-300
        )
        ex = log_sc + a_sh + (nc_row - np_col) * math.log(gamma_c)
        z_q = np.exp(np.clip(ex, -700.0, 700.0)) * integ
        z_m = np.where((g_cond > 1e2) & (qc < g_cond) & np.isfinite(z_q), z_q, z_m)
    if not np.all(np.isfinite(z_m)):
        raise ValueError(
            "Yukawa RSR axial z-shift is non-finite; kappa*b_child is too large"
        )
    z_m = np.ascontiguousarray(z_m, dtype=np.float64)
    _freeze(z_m)
    return z_m


def _build_cyclic_gpu_2d_tables(
    p: int, c_offs: np.ndarray, c_cols: np.ndarray, c_vals: np.ndarray,
    tz_offs: np.ndarray, tz_cols: np.ndarray, tz_vals: np.ndarray,
    sz_par: np.ndarray, sz_sign: np.ndarray, mode_ell: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Pack cyclic ``C'`` and ``T_z(+1/4)`` into ``(n_deg, n_ch)`` GPU tables."""
    nd, nc, n_sh = p + 1, 2 * p + 1, (p + 1) ** 2
    sh_nch, mask, sz_nch = (
        np.zeros((nd, nc), np.int32), np.zeros((nd, nc)), np.ones((nd, nc))
    )
    deg, ch = np.ascontiguousarray(mode_ell, np.int32), np.empty(n_sh, np.int32)
    for ell in range(nd):
        b, w = ell * ell, 2 * ell + 1
        sh_nch[ell, :w] = np.arange(b, b + w, dtype=np.int32)
        mask[ell, :w], sz_nch[ell, :w] = 1.0, sz_sign[b : b + w]
        ch[b : b + w] = np.arange(w, dtype=np.int32)
    c2 = np.zeros((nc, nd, nc))
    te, to = np.zeros((nd, nd, nc)), np.zeros((nd, nd, nc))
    for r in range(n_sh):
        ell, co = int(deg[r]), int(ch[r])
        for j in range(int(c_offs[r]), int(c_offs[r + 1])):
            c2[int(ch[int(c_cols[j])]), ell, co] = c_vals[j]
        tgt = to if int(sz_par[r]) else te
        for j in range(int(tz_offs[r]), int(tz_offs[r + 1])):
            tgt[int(deg[int(tz_cols[j])]), ell, co] = tz_vals[j]
    out = (
        sh_nch, mask, deg, ch, sz_nch, np.power(0.5, np.arange(nd, dtype=float)),
        te, to, np.ascontiguousarray(np.swapaxes(te, 0, 1)),
        np.ascontiguousarray(np.swapaxes(to, 0, 1)),
        c2, np.ascontiguousarray(np.swapaxes(c2, 0, 2)),
    )
    _freeze(*out)
    return out


def _build_cyclic_c_prime_csr(
    p: int, pars: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact :math:`B_3` 4-sector quarter-blocked cyclic ``C'`` CSR tables."""
    n_sh, w_z2y = (p + 1) ** 2, _h.build_wigner_axis_rotations(p)[0]
    c_blk, ct_blk = [], []
    for ell in range(p + 1):
        b, w = ell * ell, 2 * ell + 1
        blk, p_ell = w_z2y[b : b + w, b : b + w], pars[b : b + w]
        r_par = ((p_ell >> 2) & 1) | ((p_ell & 1) << 1) | (((p_ell >> 1) & 1) << 2)
        for sec in range(8):
            if (cl := np.flatnonzero(r_par == sec)).size == 0:
                continue
            rl = np.flatnonzero(p_ell == sec)
            r_ids, c_ids = (b + rl).astype(np.int32), (b + cl).astype(np.int32)
            sub = np.ascontiguousarray(blk[np.ix_(rl, cl)], np.float64)
            c_blk.append((r_ids, c_ids, sub))
            ct_blk.append((c_ids, r_ids, np.ascontiguousarray(sub.T)))
    return (*_pack_csr_blocks_exp(n_sh, c_blk), *_pack_csr_blocks_exp(n_sh, ct_blk))


_CSR_PFX = (
    "dy_t", "dy", "z_m2m", "z_l2l_ev", "z_l2l_od",
    "c", "ct", "tz", "tz_l2l_ev", "tz_l2l_od",
)
_GPU_2D_NAMES = (
    "sh_of_nch", "mask_nch", "deg_of_sh", "ch_of_sh", "sz_sign_nch", "half_pow_n",
    "tz_ev_gpu_2d", "tz_od_gpu_2d", "tz_l2l_ev_gpu_2d", "tz_l2l_od_gpu_2d",
    "c_gpu_2d", "ct_gpu_2d",
)


def _put_csr(
    fields: dict[str, Any], pfxs: tuple[str, ...], arrs: tuple[np.ndarray, ...]
) -> None:
    """Store packed ``(offs, cols, vals)`` CSR triples into *fields*."""
    for i, pfx in enumerate(pfxs):
        fields[f"{pfx}_offs"], fields[f"{pfx}_cols"], fields[f"{pfx}_vals"] = (
            arrs[3 * i : 3 * i + 3]
        )
def _empty_rsr_defaults(n_sh: int) -> dict[str, np.ndarray]:
    """Return read-only empty placeholder arrays for unused RSR branch fields."""
    ei, ef = np.zeros(0, np.int32), np.zeros(0, np.float64)
    eo, e2f = np.zeros(n_sh + 1, np.int32), np.zeros((1, n_sh), np.float64)
    e2i = np.zeros((1, n_sh), np.int32)
    _freeze(ei, ef, eo, e2f, e2i)
    out: dict[str, np.ndarray] = {"sh_of_nch": e2i}
    for pfx in _CSR_PFX:
        out[f"{pfx}_offs"], out[f"{pfx}_cols"], out[f"{pfx}_vals"] = eo, ei, ef
    out.update(dict.fromkeys((
        "z_m2m_row_eo", "rz_partner", "sz_par", "deg_of_sh", "ch_of_sh",
    ), ei))
    out.update(dict.fromkeys((
        "rz_cos", "rz_sin", "s_inv", "sz_sign", "half_pow", "half_pow_n",
    ), ef))
    out.update(dict.fromkeys((
        "dk_signs", _GPU_2D_NAMES[1], _GPU_2D_NAMES[4], *_GPU_2D_NAMES[6:],
    ), e2f))
    return out
def _pack_z_shift_blocks(
    p: int, n_sh: int, z_blocks: list[np.ndarray], eo_mask: np.ndarray,
    *, drop_zeros: bool,
) -> tuple[np.ndarray, ...]:
    """Pack per-``m`` axial shift blocks into M2M and even/odd L2L CSR triples."""
    m2m_b, ev_b, od_b = [], [], []
    for m, z_m in enumerate(z_blocks):
        for cs in (0,) if m == 0 else (0, 1):
            loc = 0 if m == 0 else 2 * m - 1 + cs
            ids = np.array([el * el + loc for el in range(m, p + 1)], np.int32)
            m2m_b.append((ids, ids, z_m))
            ev = eo_mask[ids] == 0
            for mask, dst in ((ev, ev_b), (~ev, od_b)):
                if np.any(mask):
                    dst.append((ids, ids[mask], np.ascontiguousarray(z_m[mask].T)))
    return (
        *_pack_csr_blocks_exp(n_sh, m2m_b, drop_zeros=drop_zeros),
        *_pack_csr_blocks_exp(n_sh, ev_b, drop_zeros=drop_zeros),
        *_pack_csr_blocks_exp(n_sh, od_b, drop_zeros=drop_zeros),
    )


@lru_cache(maxsize=128)
def _build_exp_rsr_ops_cached(
    order: int, kappa_b_child_key: float
) -> ExpRSROperators:
    """Build and cache :class:`ExpRSROperators` for *order* and *kappa_b_child*."""
    p, gamma_c = int(order), float(kappa_b_child_key)
    n_sh, is_cyclic, pars = (p + 1) ** 2, gamma_c == 0.0, _h._sh_mode_parities(p)
    mode_ell = np.repeat(np.arange(p + 1, dtype=np.int32), 2 * np.arange(p + 1) + 1)
    fields: dict[str, Any] = {
        **_empty_rsr_defaults(n_sh), "order": p, "n_sh": n_sh,
        "kappa_b_child": gamma_c, "is_cyclic": is_cyclic,
    }
    if is_cyclic:
        cp = _build_cyclic_c_prime_csr(p, pars)
        sz_par = np.ascontiguousarray((pars >> 2) & 1, np.int32)
        sz_sign = np.where(sz_par != 0, -1.0, 1.0).astype(np.float64)
        half_pow = np.power(0.5, mode_ell.astype(np.float64))
        zb = [
            _binomial_z_shift_block(p, m, math.log(0.25), include_half_pow=False)
            for m in range(p + 1)
        ]
        tz = _pack_z_shift_blocks(p, n_sh, zb, sz_par, drop_zeros=True)
        gpu = _build_cyclic_gpu_2d_tables(
            p, cp[0], cp[1], cp[2], tz[0], tz[1], tz[2], sz_par, sz_sign, mode_ell
        )
        _freeze(sz_par, sz_sign, half_pow)
        _put_csr(fields, ("c", "ct"), cp)
        _put_csr(fields, ("tz", "tz_l2l_ev", "tz_l2l_od"), tz)
        fields.update(
            z_blocks_by_m=tuple(zb), sz_par=sz_par, sz_sign=sz_sign,
            half_pow=half_pow, **dict(zip(_GPU_2D_NAMES, gpu, strict=True)),
        )
        return ExpRSROperators(**fields)

    beta_key, dy_fwd, dy_tr = float(f"{-_EXP_RSR_BETA_DIAG:.15g}"), [], []
    rz_cos, rz_sin = np.ones(n_sh, np.float64), np.zeros(n_sh, np.float64)
    rz_partner = np.arange(n_sh, dtype=np.int32)
    for ell in range(p + 1):
        b = ell * ell
        dc, ds = _wigner_dy_exp_block_cached(ell, beta_key)
        c_ids = np.array([b] + [b + 2 * m - 1 for m in range(1, ell + 1)], np.int32)
        dy_fwd.append((c_ids, c_ids, dc))
        dy_tr.append((c_ids, c_ids, dc.T))
        if ell > 0:
            ms = np.arange(1, ell + 1, dtype=np.int32)
            ic, is_ = b + 2 * ms - 1, b + 2 * ms
            dy_fwd.append((is_, is_, ds))
            dy_tr.append((is_, is_, ds.T))
            ca, sa = np.cos(ms * (math.pi / 4.0)), np.sin(ms * (math.pi / 4.0))
            rz_cos[ic], rz_sin[ic], rz_partner[ic] = ca, -sa, is_
            rz_cos[is_], rz_sin[is_], rz_partner[is_] = ca, sa, ic
    s_inv = np.where((mode_ell & 1) != 0, -1.0, 1.0).astype(np.float64)
    dk_signs = np.array([
        np.where((np.bitwise_count(k & pars) & 1) != 0, -1.0, 1.0) for k in range(4)
    ], dtype=np.float64)
    yb = _precompute_yukawa_gaunt_basis(p, gamma_c)
    zb = [_compute_exp_z_shift_block(p, m, gamma_c, yb) for m in range(p + 1)]
    z_eo = np.ascontiguousarray(mode_ell & 1, np.int32)
    _freeze(rz_cos, rz_sin, rz_partner, s_inv, dk_signs, z_eo)
    _put_csr(
        fields, ("dy", "dy_t"),
        (*_pack_csr_blocks_exp(n_sh, dy_fwd), *_pack_csr_blocks_exp(n_sh, dy_tr)),
    )
    _put_csr(
        fields, ("z_m2m", "z_l2l_ev", "z_l2l_od"),
        _pack_z_shift_blocks(p, n_sh, zb, z_eo, drop_zeros=False),
    )
    fields.update(
        z_m2m_row_eo=z_eo, rz_cos=rz_cos, rz_sin=rz_sin, rz_partner=rz_partner,
        s_inv=s_inv, dk_signs=dk_signs, z_blocks_by_m=tuple(zb),
    )
    return ExpRSROperators(**fields)


def build_exp_rsr_m2m_operators(
    order: int, *, kappa_b_child: float = 0.0
) -> ExpRSROperators:
    """Return cached :math:`O(p^3)` RSR M2M/L2L operators (Laplace or Yukawa)."""
    g = float(kappa_b_child)
    return _build_exp_rsr_ops_cached(
        int(order), 0.0 if g == 0.0 else float(f"{g:.12g}")
    )
def _apply_csr_batched(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Apply CSR operator ``(n_sh, n_sh)`` to ``x`` along axis ``-1``."""
    return _co._apply_csr_batch(
        offs, cols, vals, x.reshape(-1, x.shape[-1])
    ).reshape(x.shape)
def _csr_op(
    ops: ExpRSROperators, pfx: str, x: np.ndarray, *, ax1: bool = False
) -> np.ndarray:
    """Apply named CSR triple *pfx* from *ops* to *x* along last or axis 1."""
    o, c = getattr(ops, f"{pfx}_offs"), getattr(ops, f"{pfx}_cols")
    v = getattr(ops, f"{pfx}_vals").astype(x.dtype, copy=False)
    if ax1:
        return np.moveaxis(_apply_csr_batched(o, c, v, np.moveaxis(x, 1, -1)), -1, 1)
    return _apply_csr_batched(o, c, v, x)
def _apply_rz(
    ops: ExpRSROperators, x: np.ndarray, *, inv: bool = False, ax1: bool = False
) -> np.ndarray:
    """Apply :math:`R_z(\\pm \\pi/4)` along axis ``1`` (if *ax1*) or ``-1``."""
    c, s, pt = ops.rz_cos, ops.rz_sin, ops.rz_partner
    c, s, xp = (
        (c[None, :, None], s[None, :, None], x[:, pt, :]) if ax1
        else (c, s, x[..., pt])
    )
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
        tz_v = ops.tz_vals.astype(dt, copy=False)

        def _col(vp: np.ndarray, vn: np.ndarray) -> np.ndarray:
            return _csr_op(ops, "c", _co._apply_axial_eo_batch(
                ops.tz_offs, ops.tz_cols, tz_v, ops.sz_par, sz, vp, vn
            ))

        b4 = [
            _col(
                mp_child[child_ids[:, s]] * child_valid[:, s : s + 1] * hp,
                mp_child[child_ids[:, s + 4]] * child_valid[:, s + 4 : s + 5] * hp,
            ) for s in range(4)
        ]
        mp_parent[parent_local_ids] += _col(_col(b4[0], b4[2]), _col(b4[1], b4[3]))
        return
    eo_in = np.zeros((n_par, n_sh, 8), dtype=dt)
    for k in range(4):
        mp = mp_child[child_ids[:, k]] * child_valid[:, k : k + 1]
        mn = mp_child[child_ids[:, k ^ 7]] * child_valid[:, (k ^ 7) : (k ^ 7) + 1]
        s_dk = ops.dk_signs[k][None]
        p_s, n_s = mp * s_dk, mn * (s_dk * ops.s_inv[None])
        eo_in[:, :, k], eo_in[:, :, k + 4] = p_s + n_s, p_s - n_s
    eo_rot = _csr_op(ops, "dy_t", _apply_rz(ops, eo_in, ax1=True), ax1=True)
    z_out = np.zeros((n_par, n_sh, 4), dtype=dt)
    for r in range(n_sh):
        s0, s1 = int(ops.z_m2m_offs[r]), int(ops.z_m2m_offs[r + 1])
        if s1 > s0:
            eo = int(ops.z_m2m_row_eo[r])
            z_out[:, r, :] = np.einsum(
                "k,pkd->pd", ops.z_m2m_vals[s0:s1],
                eo_rot[:, ops.z_m2m_cols[s0:s1], 4 * eo : 4 * eo + 4],
            )
    par_rz = _apply_rz(ops, _csr_op(ops, "dy", z_out, ax1=True), inv=True, ax1=True)
    mp_parent[parent_local_ids] += np.sum(par_rz * ops.dk_signs.T[None], axis=2)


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
        ev_v = ops.tz_l2l_ev_vals.astype(dt, copy=False)
        od_v = ops.tz_l2l_od_vals.astype(dt, copy=False)

        def _exp(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return _co._apply_axial_tr_eo_batch(
                ops.tz_l2l_ev_offs, ops.tz_l2l_ev_cols, ev_v,
                ops.tz_l2l_od_offs, ops.tz_l2l_od_cols, od_v, sz,
                _csr_op(ops, "ct", u),
            )

        b2_0, b2_1 = _exp(loc_parent[parent_local_ids])
        u0, u2 = _exp(b2_0)
        u1, u3 = _exp(b2_1)
        b8 = np.empty((8, n_par, n_sh), dtype=dt)
        for s, bs in enumerate((u0, u1, u2, u3)):
            up, un = _exp(bs)
            b8[s], b8[s + 4] = up * hp, un * hp
        loc_child[active_child_dst] += b8[active_child_oct, active_child_parent]
        return
    lp_dk = loc_parent[parent_local_ids][:, :, None] * ops.dk_signs.T[None]
    par_rot = _csr_op(ops, "dy_t", _apply_rz(ops, lp_dk, ax1=True), ax1=True)
    eo_rot = np.concatenate((
        _csr_op(ops, "z_l2l_ev", par_rot, ax1=True),
        _csr_op(ops, "z_l2l_od", par_rot, ax1=True),
    ), axis=2)
    eo_rz = _apply_rz(ops, _csr_op(ops, "dy", eo_rot, ax1=True), inv=True, ax1=True)
    oct_s = np.empty((8, n_sh), dtype=dt)
    oct_s[:4] = ops.dk_signs.astype(dt, copy=False)
    oct_s[7:3:-1] = (ops.dk_signs * ops.s_inv[None]).astype(dt, copy=False)
    oc = np.asarray(active_child_oct, np.intp)
    pi = np.asarray(active_child_parent, np.intp)
    kk, sgn = np.where(oc < 4, oc, oc ^ 7), np.where(oc < 4, 1.0, -1.0).astype(dt)
    loc_child[active_child_dst] += oct_s[oc] * (
        eo_rz[pi, :, kk] + sgn[:, None] * eo_rz[pi, :, kk + 4]
    )


@lru_cache(maxsize=64)
def _build_octant_m2m_cached(order: int, kappa_b_child_key: float) -> np.ndarray:
    """Cached canonical ``(+,+,+)`` child-to-parent M2M matrix."""
    ops = _build_exp_rsr_ops_cached(int(order), float(kappa_b_child_key))
    eye = np.eye(ops.n_sh, dtype=np.float64)
    if ops.is_cyclic:
        cur = (eye * ops.half_pow[:, None]).T
        for _ in range(3):
            cur = _csr_op(ops, "c", _csr_op(ops, "tz", cur))
        return np.ascontiguousarray(cur.T, np.float64)
    cur = _apply_rz(ops, eye[None], ax1=True)
    for pfx in ("dy_t", "z_m2m", "dy"):
        cur = _csr_op(ops, pfx, cur, ax1=True)
    return np.ascontiguousarray(
        _apply_rz(ops, cur, inv=True, ax1=True)[0], np.float64
    )
def build_octant_m2m_matrix(order: int, *, kappa_b_child: float = 0.0) -> np.ndarray:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix."""
    g = float(kappa_b_child)
    return _build_octant_m2m_cached(
        int(order), 0.0 if g == 0.0 else float(f"{g:.12g}")
    )
