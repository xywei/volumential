# SPDX-License-Identifier: MIT
"""O(p^3) cyclic 8 -> 4 -> 2 -> 1 axial-collapse M2M/L2L operators."""

from __future__ import annotations

import math
from dataclasses import make_dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import sph_harm_y

from volumential.fmm.taylor_m2l.basis import _cache_put, _freeze
from volumential.fmm.taylor_m2l.rsr_m2m import _so3_basis as _sb, _wigner as _wg


_RSR_CACHE: dict[tuple[Any, ...], Any] = {}
_RSR_CSR_NAMES = (
    "wm", "wm_t", "wp", "wp_t",
    "t1_m2m", "t1_l2l_ev", "t1_l2l_od",
    "t2_m2m", "t2_l2l_ev", "t2_l2l_od",
    "t3_m2m", "t3_l2l_ev", "t3_l2l_od",
)
class RSROperators(make_dataclass("_RSROperatorsBase", [
    ("basis_parent", _sb.SO3BasisSpec), ("basis_child", _sb.SO3BasisSpec),
    ("basis_mid", _sb.SO3BasisSpec), ("order_mid", int), ("pad_mid", int),
    *((f"{n}_{s}", np.ndarray)
      for n in _RSR_CSR_NAMES for s in ("offs", "cols", "vals")),
    *((n, np.ndarray) for n in ("ch_sz", "mid_sz", "mid_pz", "par_pz")),
    *((n, tuple[np.ndarray, ...]) for n in (
        "z_blocks_by_m", "w_mid_blocks_by_l",
        "t1_blocks_by_m", "t2_blocks_by_m", "t3_blocks_by_m",
    )),
], frozen=True)):
    """Compact :math:`O(p^3)` Cyclic Axial-Collapse (``C · T_z``) tables."""

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all unique :math:`O(p^3)` cyclic RSR tables in FP64."""
        tot = sum(a.nbytes for a in (
            self.wm_vals, self.t1_m2m_vals, self.t2_m2m_vals,
            self.ch_sz, self.mid_sz, self.mid_pz, self.par_pz,
        ))
        if self.basis_mid.order != self.basis_parent.order:
            tot += self.wp_vals.nbytes + self.t3_m2m_vals.nbytes
        return int(tot)

def _pack_block_diag_csr(
    n_rows: int, blocks: list[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rc = [np.empty(0, np.int32) for _ in range(n_rows)]
    rv = [np.empty(0, float) for _ in range(n_rows)]
    for r_ids, c_ids, mat in blocks:
        ca = np.asarray(c_ids, np.int32)
        for i_r, r_idx in enumerate(r_ids):
            rc[int(r_idx)] = ca
            rv[int(r_idx)] = np.ascontiguousarray(mat[i_r], float)
    offs = np.zeros(n_rows + 1, np.int32)
    np.cumsum([int(a.size) for a in rc], out=offs[1:])
    cols, vals = (
        np.ascontiguousarray(np.concatenate(x) if offs[-1] else np.zeros(0), dt)
        for x, dt in ((rc, np.int32), (rv, float))
    )
    _freeze(offs, cols, vals)
    return offs, cols, vals

def _build_cyclic_w_csr_pair(basis: _sb.SO3BasisSpec) -> tuple[Any, Any, Any]:
    _, w_z2x, _, _ = _wg._build_so3_axis_swaps_cached(basis.order, basis.pde_order)
    pars, fwd, tr, dense_l, b1 = basis.parities, [], [], [], (basis.order + 1) ** 2
    for br, ml in _sb._so3_branches(basis.order, basis.pde_order):
        boff = 0 if br == 0 else b1
        for ell in range(ml + 1):
            s0, sz = boff + ell * ell, 2 * ell + 1
            blk, pb = w_z2x[s0 : s0 + sz, s0 : s0 + sz], pars[s0 : s0 + sz]
            clean = np.zeros((sz, sz))
            for pi in range(8):
                if (cl := np.where(pb == pi)[0]).size == 0:
                    continue
                po = ((pi >> 1) & 1) | (((pi >> 2) & 1) << 1) | ((pi & 1) << 2)
                rl = np.where(pb == po)[0]
                sub = np.ascontiguousarray(blk[np.ix_(rl, cl)], float)
                clean[np.ix_(rl, cl)] = sub
                ri, ci = (s0 + rl).astype(np.int32), (s0 + cl).astype(np.int32)
                fwd.append((ri, ci, sub))
                tr.append((ci, ri, np.ascontiguousarray(sub.T)))
            if br == 0:
                _freeze(clean)
                dense_l.append(clean)
    return (
        _pack_block_diag_csr(basis.n_modes, fwd),
        _pack_block_diag_csr(basis.n_modes, tr), tuple(dense_l),
    )

def _p_tilde_table(max_l: int, m: int, t_arr: np.ndarray) -> np.ndarray:
    if max_l < m:
        return np.zeros((0, t_arr.size))
    th = np.arccos(np.clip(t_arr, -1.0, 1.0))
    zp, s2p = np.zeros_like(th), math.sqrt(2.0 * math.pi)
    return np.vstack([
        s2p * sph_harm_y(ell, m, th, zp).real for ell in range(m, max_l + 1)
    ])

def _mode_indices_for_m_cs(basis: _sb.SO3BasisSpec, m: int, cs: int) -> list[int]:
    loc, b1 = (0 if m == 0 else (2 * m - 1 + cs)), (basis.order + 1) ** 2
    return [
        (0 if br == 0 else b1) + ell * ell + loc
        for br, ml in _sb._so3_branches(basis.order, basis.pde_order)
        for ell in range(m, ml + 1)
    ]

def _compute_axial_z_shift_block_for_m(
    bo: _sb.SO3BasisSpec, bi: _sb.SO3BasisSpec, m: int, *,
    r_scale: float, z_shift: float,
) -> np.ndarray:
    p_o, p_i = bo.order, bi.order
    in_sp, out_sp = (
        [(el, br) for br, ml in _sb._so3_branches(b.order, b.pde_order)
         for el in range(m, ml + 1)] for b in (bi, bo)
    )
    if not in_sp or not out_sp:
        return np.zeros((len(out_sp), len(in_sp)))
    t_gl, w_gl = leggauss(max(p_o, p_i) + 12)
    radii = _sb._SHIFT_RADII_ORDER4 if bi.pde_order == 4 else _sb._SHIFT_RADII
    pt_i, rhs = _p_tilde_table(p_i, m, t_gl), np.zeros((len(in_sp), len(out_sp)))
    st = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 0.0))
    for rad in radii:
        rv = np.array([rad])
        rho_o, z_o = r_scale * rad * st, r_scale * rad * t_gl + z_shift
        r_o = np.sqrt(rho_o * rho_o + z_o * z_o)
        pt_o = _p_tilde_table(p_o, m, z_o / np.maximum(r_o, 1e-300))
        vi = np.vstack([
            float(_sb._eval_basis_radial(bi, el, br, rv)[0]) * pt_i[el - m]
            for el, br in in_sp
        ])
        vo = np.vstack([
            _sb._eval_basis_radial(bo, el, br, r_o) * pt_o[el - m]
            for el, br in out_sp
        ])
        rhs += (vi * w_gl[None]) @ vo.T
    is_o4 = bi.pde_order == 4
    ginvs = _sb._radial_gram_inverses(bi, np.array(radii), is_o4)
    z_l2l, n_b0 = np.empty_like(rhs), p_i - m + 1
    for ii in range(n_b0):
        g = ginvs[m + ii]
        if is_o4 and (m + ii) <= p_i - 2:
            sol = g @ np.vstack([rhs[ii], rhs[n_b0 + ii]])
            z_l2l[ii], z_l2l[n_b0 + ii] = sol[0], sol[1]
        else:
            z_l2l[ii] = float(g[0, 0]) * rhs[ii]
    if bi.kind in ("laplace", "biharmonic"):
        for ii, (ei, bi_) in enumerate(in_sp):
            for io, (eo, bo_) in enumerate(out_sp):
                if ei + 2 * bi_ > eo + 2 * bo_ or (bi_ == 1 and bo_ == 0):
                    z_l2l[ii, io] = 0.0
    z_m2m = np.ascontiguousarray(z_l2l.T, float)
    _freeze(z_m2m)
    return z_m2m

def _pack_axial_shift_csr_triple(
    bo: _sb.SO3BasisSpec, bi: _sb.SO3BasisSpec, *, r_scale: float, z_shift: float,
) -> tuple[Any, ...]:
    blocks_m, m2m_b, ev_b, od_b = [], [], [], []
    out_pz, is_lap = (bo.parities >> 2) & 1, (bi.kind == "laplace")

    def _add_eo(rids: Any, oids: Any, zm_c: Any, m_ev: Any, m_od: Any) -> None:
        for msk, dst in ((m_ev, ev_b), (m_od, od_b)):
            if np.any(msk):
                dst.append((rids, oids[msk], np.ascontiguousarray(zm_c[msk].T)))

    for m in range(min(bo.order, bi.order) + 1):
        zm = _compute_axial_z_shift_block_for_m(
            bo, bi, m, r_scale=r_scale, z_shift=z_shift
        )
        blocks_m.append(zm)
        for cs in (0,) if m == 0 else (0, 1):
            oids = np.array(_mode_indices_for_m_cs(bo, m, cs), np.int32)
            iids = np.array(_mode_indices_for_m_cs(bi, m, cs), np.int32)
            ev_m = out_pz[oids] == 0
            if is_lap:
                for io, rid in enumerate(oids):
                    if (nc := min(io + 1, iids.size)) > 0:
                        m2m_b.append((
                            np.array([rid], np.int32), iids[:nc],
                            zm[io : io + 1, :nc],
                        ))
                for ii, cid in enumerate(iids):
                    ge = bo.mode_ell[oids] >= (m + ii)
                    _add_eo(
                        np.array([cid], np.int32), oids, zm[:, ii : ii + 1],
                        ev_m & ge, (~ev_m) & ge,
                    )
            else:
                m2m_b.append((oids, iids, zm))
                _add_eo(iids, oids, zm, ev_m, ~ev_m)
    return (
        _pack_block_diag_csr(bo.n_modes, m2m_b),
        _pack_block_diag_csr(bi.n_modes, ev_b),
        _pack_block_diag_csr(bi.n_modes, od_b), tuple(blocks_m),
    )

def _cyclic_mid_padding(kind: str, param_parent: float) -> int:
    if kind in ("laplace", "biharmonic") or abs(param_parent) <= 1e-14:
        return 0
    return min(8, max(4, math.ceil(0.5 * abs(param_parent))))

def build_rsr_m2m_operators(
    order_parent: int, order_child: int | None = None, *,
    kind: str = "laplace", param_child: float = 0.0,
) -> RSROperators:
    """Return cached :math:`O(p^3)` cyclic :class:`RSROperators`."""
    pp = int(order_parent)
    pc = pp if order_child is None else int(order_child)
    kn, pck = str(kind).strip().lower(), _sb._quantize_param(param_child)
    if (hit := _RSR_CACHE.get(key := (pp, pc, kn, pck))) is not None:
        return hit
    pp_k = _sb._quantize_param(2.0 * pck)
    pad = _cyclic_mid_padding(kn, pp_k)
    om = max(pp, pc) + pad
    bc = _sb.build_so3_basis(pc, kind=kn, param_b=pck)
    bp = _sb.build_so3_basis(pp, kind=kn, param_b=pp_k)
    bm = bp if om == pp else _sb.build_so3_basis(om, kind=kn, param_b=pp_k)
    wm, wm_t, w_ml = _build_cyclic_w_csr_pair(bm)
    same = bm.order == bp.order and bm.pde_order == bp.pde_order
    wp, wp_t = (wm, wm_t) if same else _build_cyclic_w_csr_pair(bp)[:2]
    sh = _sb.AXIAL_OCTANT_SHIFT
    t1, t2 = (
        _pack_axial_shift_csr_triple(bm, bc, r_scale=0.5, z_shift=sh),
        _pack_axial_shift_csr_triple(bm, bm, r_scale=1.0, z_shift=sh),
    )
    t3 = t2 if same else _pack_axial_shift_csr_triple(
        bp, bm, r_scale=1.0, z_shift=sh
    )
    ch_pz, mid_pz, par_pz = (
        ((b.parities >> 2) & 1).astype(np.int32) for b in (bc, bm, bp)
    )
    ch_sz, mid_sz = (np.where(z != 0, -1.0, 1.0) for z in (ch_pz, mid_pz))
    _freeze(ch_sz, mid_sz, mid_pz, par_pz)
    ckw = {
        f"{nm}_{sf}": arr for nm, tri in zip(
            _RSR_CSR_NAMES, (wm, wm_t, wp, wp_t, *t1[:3], *t2[:3], *t3[:3]),
            strict=True,
        ) for sf, arr in zip(("offs", "cols", "vals"), tri, strict=True)
    }
    res = RSROperators(
        basis_parent=bp, basis_child=bc, basis_mid=bm, order_mid=om, pad_mid=pad,
        ch_sz=ch_sz, mid_sz=mid_sz, mid_pz=mid_pz, par_pz=par_pz,
        z_blocks_by_m=t1[3], w_mid_blocks_by_l=w_ml,
        t1_blocks_by_m=t1[3], t2_blocks_by_m=t2[3], t3_blocks_by_m=t3[3], **ckw,
    )
    return _cache_put(_RSR_CACHE, key, res, maxsize=128)

def _csr(ops: RSROperators, nm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return tuple(getattr(ops, f"{nm}_{s}") for s in ("offs", "cols", "vals"))  # type: ignore[return-value]

def _apply_csr_batch(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, x: np.ndarray,
    *, row_pz: Any = None, x_odd: Any = None,
) -> np.ndarray:
    n_out = int(offs.size) - 1
    out = np.zeros((x.shape[0], n_out), dtype=x.dtype)
    for r in range(n_out):
        if (s1 := int(offs[r + 1])) > (s0 := int(offs[r])):
            src = x_odd if (row_pz is not None and int(row_pz[r]) != 0) else x
            out[:, r] = src[:, cols[s0:s1]] @ vals[s0:s1]
    return out

def build_rsr_dense_octant_m2m(ops: RSROperators) -> np.ndarray:
    """Materialize the exact dense canonical ``(+, +, +)`` orthant M2M matrix."""
    x = np.eye(ops.basis_child.n_modes, dtype=float)
    for nm in ("t1_m2m", "wm_t", "t2_m2m", "wm_t", "t3_m2m", "wp_t"):
        x = _apply_csr_batch(*_csr(ops, nm), x)
    return np.ascontiguousarray(x.T, float)

def _apply_axial_eo_batch(
    offs: Any, cols: Any, vals: Any, row_pz: Any, sz_in: Any, up: Any, un: Any,
) -> np.ndarray:
    return _apply_csr_batch(
        offs, cols, vals, up + un * sz_in[None],
        row_pz=row_pz, x_odd=up - un * sz_in[None],
    )

def _apply_axial_tr_eo_batch(
    eo: Any, ec: Any, ev: Any, oo: Any, oc: Any, ov: Any, sz: Any, v: Any,
) -> tuple[np.ndarray, np.ndarray]:
    ye, yo = _apply_csr_batch(eo, ec, ev, v), _apply_csr_batch(oo, oc, ov, v)
    return ye + yo, (ye - yo) * sz[None]

def apply_rsr_m2m_numpy(
    ops: RSROperators, mp_child: np.ndarray, child_ids: np.ndarray,
    child_valid: np.ndarray, parent_local_ids: np.ndarray, mp_parent: np.ndarray,
) -> None:
    """Reference NumPy execution of cyclic ``8 -> 4 -> 2 -> 1`` RSR M2M."""
    if not child_ids.shape[0]:
        return

    def _eo(t: str, w: str, pz: Any, sz: Any, a: Any, b: Any) -> Any:
        return _apply_csr_batch(
            *_csr(ops, w), _apply_axial_eo_batch(*_csr(ops, t), pz, sz, a, b)
        )
    def _ch(oc: int) -> Any:
        return mp_child[child_ids[:, oc]] * child_valid[:, oc : oc + 1]

    ux = [
        _eo("t2_m2m", "wm_t", ops.mid_pz, ops.mid_sz, *[
            _eo("t1_m2m", "wm_t", ops.mid_pz, ops.ch_sz, _ch(o), _ch(o | 4))
            for sy in (0, 1) for o in (sx | (sy << 1),)
        ]) for sx in (0, 1)
    ]
    mp_parent[parent_local_ids] += _eo("t3_m2m", "wp_t", ops.par_pz, ops.mid_sz, *ux)

def apply_rsr_l2l_numpy(
    ops: RSROperators, loc_parent: np.ndarray, parent_local_ids: np.ndarray,
    active_child_parent: np.ndarray, active_child_oct: np.ndarray,
    active_child_dst: np.ndarray, loc_child: np.ndarray,
) -> None:
    """Reference NumPy execution of exact-transpose cyclic RSR L2L."""
    if not parent_local_ids.size or not active_child_dst.size:
        return

    def _sp(t: str, w: str, sz: Any, x: Any) -> tuple[np.ndarray, np.ndarray]:
        wx = _apply_csr_batch(*_csr(ops, w), x)
        return _apply_axial_tr_eo_batch(
            *_csr(ops, f"{t}_l2l_ev"), *_csr(ops, f"{t}_l2l_od"), sz, wx
        )

    oct_v: list[np.ndarray] = [np.empty((0, 0), loc_child.dtype)] * 8
    v0 = loc_parent[parent_local_ids]
    for sx, vx in enumerate(_sp("t3", "wp", ops.mid_sz, v0)):
        for sy, vy in enumerate(_sp("t2", "wm", ops.mid_sz, vx)):
            oc = sx | (sy << 1)
            oct_v[oc], oct_v[oc | 4] = _sp("t1", "wm", ops.ch_sz, vy)
    for ci in range(int(active_child_dst.size)):
        dst, oc_i = int(active_child_dst[ci]), int(active_child_oct[ci])
        loc_child[dst] += oct_v[oc_i][int(active_child_parent[ci])]
