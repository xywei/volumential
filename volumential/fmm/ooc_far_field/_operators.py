# SPDX-License-Identifier: MIT
"""Brick-local List-2 cone CSRs, Exp/Taylor M2L operators, and OpenCL ring."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.out_of_core import (
    INT32_MAX,
    VRAMBudgetExceeded,
    _event_elapsed_ms,
    create_three_opencl_queues,
)


EngineKind = Literal["exp_m2l", "taylor_m2l"]


def _n_modes_for_order(order: int, dim: int, pde_order: int = 2) -> int:
    if (p := int(order)) < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    if dim == 2:
        return (2 * p + 1) + (0 if pde_order == 2 else max(0, 2 * (p - 2) + 1))
    if dim == 3:
        return (p + 1) ** 2 + (0 if pde_order == 2 else max(0, (p - 1) ** 2))
    raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")


@dataclass
class _ConeCSRChunk:
    """Chunk-local ``int32`` CSR for one directional List-2 cone."""

    starts: np.ndarray
    sbox: np.ndarray
    cid: np.ndarray
    n_pairs: int


def _c(arr: Any, dt: np.dtype[Any]) -> np.ndarray:
    return np.ascontiguousarray(arr, dt)


def _ctup(seq: Any, dt: np.dtype[Any]) -> tuple[np.ndarray, ...]:
    return tuple(_c(a, dt) for a in seq)


def _ring_slices(rule: Any, dim: int, n_lam: int) -> tuple[list[slice], ...]:
    return tuple(
        [slice(int(ix[0]), int(ix[-1]) + 1) if ix.size else slice(0, 0)
         for ix in (np.flatnonzero(rule.ring_of_mode_by_axis[a] == j)
                    for j in range(n_lam))] for a in range(dim)
    )


def _scatter_sparse(
    shape: tuple[int, int], val: np.ndarray, col: np.ndarray, dt: np.dtype[Any]
) -> np.ndarray:
    dense = np.zeros(shape, dtype=dt)
    for k in range(val.shape[0]):
        if (rows := np.flatnonzero(val[k] != 0.0)).size:
            dense[rows, col[k, rows]] += val[k, rows].astype(dt)
    return dense


def _build_brick_list2_cone_csrs(
    tgt_coords: np.ndarray, src_coords: np.ndarray, *,
    dim: int, level: int, engine_kind: EngineKind = "exp_m2l",
) -> tuple[_ConeCSRChunk, ...]:
    """Build exact chunk-local ``int32`` 2d-cone List-2 CSR for a level brick."""
    _ = level
    n_t, n_s, n_c = int(tgt_coords.shape[0]), int(src_coords.shape[0]), 2 * dim
    i32 = np.dtype(np.int32)
    z, e = np.zeros(n_t + 1, i32), np.empty(0, i32)
    if n_t == 0 or n_s == 0:
        return tuple(_ConeCSRChunk(z, e, e, 0) for _ in range(n_c))
    if engine_kind == "exp_m2l" and dim == 3:
        from volumential.fmm.exp_m2l import canonical_list2_cone_tables

        _, cone_lut, cid_lut = canonical_list2_cone_tables()
    else:
        from volumential.fmm.taylor_m2l.operators import (
            canonical_list2_cone_tables as t_cones,
        )

        _, cone_lut, cid_lut = t_cones(dim=dim)
    from volumential._runtime.traversal import _list2_offset_table

    lo = src_coords.min(axis=0)
    span = (src_coords.max(axis=0) - lo + 1).astype(np.int64)
    sgrid = np.full(tuple(int(x) for x in span), -1, i32)
    sgrid[tuple((src_coords - lo[None]).T)] = np.arange(n_s, dtype=i32)
    off_tbl, t_par = _list2_offset_table(dim), np.zeros(n_t, i32)
    for ax in range(dim):
        t_par |= (tgt_coords[:, ax] & 1).astype(i32) << ax
    acc: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = [
        [] for _ in range(n_c)
    ]
    rel_t = tgt_coords - lo[None]
    for pidx in range(1 << dim):
        if not (t_ix := np.flatnonzero(t_par == pidx).astype(i32)).size:
            continue
        off = off_tbl[pidx]
        cand = rel_t[t_ix, None] + off.astype(np.int64)[None]
        ti, sl = np.nonzero(np.all((cand >= 0) & (cand < span[None, None]), 2))
        if not ti.size or not bool(
            np.any(f := (sh := sgrid[tuple(cand[ti, sl].T)]) >= 0)
        ):
            continue
        d = -off[sl[f]]
        pk = (d[:, 0] + 3) * 7 + (d[:, 1] + 3)
        pk = pk * 7 + (d[:, 2] + 3) if dim == 3 else pk
        tf, sf, cnf, cif = t_ix[ti[f]], sh[f], cone_lut[pk], cid_lut[pk]
        for cid in range(n_c):
            if bool(np.any(cm := cnf == cid)):
                acc[cid].append((tf[cm], sf[cm], cif[cm]))
    out = []
    for cid, parts in enumerate(acc):
        if not parts:
            out.append(_ConeCSRChunk(z.copy(), e, e, 0))
            continue
        ct, cs, cc = (np.concatenate(xs) for xs in zip(*parts, strict=True))
        if ct.size > INT32_MAX:
            raise OverflowError(f"cone {cid} pairs ({ct.size}) > INT32_MAX")
        ot = np.argsort(ct, kind="stable")
        st = np.concatenate(([0], np.cumsum(np.bincount(ct[ot], minlength=n_t))))
        out.append(
            _ConeCSRChunk(_c(st, i32), _c(cs[ot], i32), _c(cc[ot], i32), cs.size)
        )
    return tuple(out)


def _walsh_hadamard_signs(dim: int, dtype: np.dtype[Any]) -> np.ndarray:
    n = 1 << int(dim)
    return np.array(
        [[-1.0 if ((k & c).bit_count() & 1) else 1.0 for c in range(n)]
         for k in range(n)], dtype=dtype,
    )


class _HierarchicalLevelOperators:
    """Cached exact per-level FMM operators for ``exp_m2l`` or ``taylor_m2l``."""

    def __init__(
        self, *, engine_kind: EngineKind, dim: int, kernel_type: str, kappa: float,
        order: int, tol: float, root_extent: float, quad_order: int,
        dtype: np.dtype[Any], use_native_c: bool,
    ) -> None:
        self.engine_kind, self.dim = engine_kind, int(dim)
        self.n_orth, self.kernel_type = 1 << self.dim, str(kernel_type).lower()
        self.kappa, self.order, self.tol = float(kappa), int(order), float(tol)
        self.root_extent, self.quad_order = float(root_extent), int(quad_order)
        self.dtype = np.dtype(dtype)
        self.use_native_c = bool(use_native_c and native_c_available())
        if self.engine_kind == "exp_m2l" and self.dim != 3:
            raise ValueError("engine_kind='exp_m2l' supports dim=3 only")
        if self.kernel_type not in ("laplace", "yukawa"):
            raise ValueError(f"unsupported kernel_type={kernel_type!r}")
        self.n_modes = _n_modes_for_order(self.order, self.dim, pde_order=2)
        self.wh_signs = _walsh_hadamard_signs(self.dim, self.dtype)
        self._taylor_pk: Any = None
        self._p2m_l2p: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m: dict[int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]] = {}
        self._m2l_ops: dict[int, dict[str, Any]] = {}

    def _get_taylor_pk(self) -> Any:
        if self._taylor_pk is None:
            from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel

            self._taylor_pk = parse_taylor_kernel(
                kernel_type=self.kernel_type, kappa=self.kappa, dim=self.dim
            )
        return self._taylor_pk

    def get_p2m_l2p(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(p2m_mat, l2p_mat)`` for *level*."""
        if (cached := self._p2m_l2p.get(level)) is not None:
            return cached
        xi = 0.5 * leggauss(self.quad_order)[0]
        mg = np.meshgrid(*([xi] * self.dim), indexing="ij")
        g = np.stack([a.ravel() for a in mg])
        b_l = self.root_extent * (0.5**level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

            mat = eval_regular_solid_harmonics(
                self.order, g[0], g[1], g[2], kappa_b=self.kappa * b_l
            )
        else:
            from volumential.fmm.taylor_m2l import basis as tb

            pk = self._get_taylor_pk()
            bas = tb.build_taylor_basis(
                self.order, pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l), dim=self.dim,
            )
            mat = tb.eval_taylor_basis(bas, *(g[a] for a in range(self.dim)))
        res = (_c(mat, self.dtype), _c(mat.T, self.dtype))
        self._p2m_l2p[level] = res
        return res

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        if (cached := self._m2m.get(child_level)) is not None:
            return cached
        b_c = self.root_extent * (0.5**child_level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm import exp_m2l as em

            m = em.build_octant_m2m_matrix(
                self.order, kappa_b_child=self.kappa * b_c
            )
            pars = np.asarray(em._sh_mode_parities(self.order), np.int32)
        else:
            from volumential.fmm.taylor_m2l import basis as tb

            pk = self._get_taylor_pk()
            sb = pk.sigma_at_extent(b_c)
            kw = {"pde_order": pk.pde_order, "dim": self.dim}
            m = tb.build_taylor_octant_m2m(self.order, sigma_child=sb, **kw)
            b = tb.build_taylor_basis(self.order, sigma_b=sb, **kw)
            pars = np.asarray(b.parities, np.int32)
        grps = [
            np.flatnonzero(pars == g).astype(np.int32) for g in range(self.n_orth)
        ]
        res = (_c(m, self.dtype), pars, grps)
        self._m2m[child_level] = res
        return res

    def apply_p2m(self, leaf_weights: np.ndarray, level: int) -> np.ndarray:
        """Apply exact P2M: ``(n_boxes, q^d) -> (n_boxes, n_modes)``."""
        return _c(leaf_weights @ self.get_p2m_l2p(level)[0], self.dtype)

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply exact L2P: ``(n_boxes, n_modes) -> (n_boxes, q^d)``."""
        return _c(leaf_locals @ self.get_p2m_l2p(level)[1], self.dtype)

    def apply_m2m_uniform_morton(
        self, mp_child: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Exact 8x Walsh--Hadamard M2M on Morton-ordered full children."""
        n_o, n_p = self.n_orth, int(mp_child.shape[0]) // self.n_orth
        t_m, _, grps = self._get_m2m_data(child_level)
        wh = np.einsum(
            "kc,pcm->pkm", self.wh_signs,
            mp_child.reshape((n_p, n_o, self.n_modes))[:, ::-1, :], optimize=True,
        )
        out = np.zeros((n_p, self.n_modes), dtype=self.dtype)
        for go, rows in enumerate(grps):
            if rows.size:
                out[:, rows] = sum(
                    wh[:, gi ^ go, cols] @ t_m[np.ix_(rows, cols)].T
                    for gi, cols in enumerate(grps) if cols.size
                )
        return out

    def apply_l2l_uniform_morton(
        self, loc_parent: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Exact adjoint 8x Walsh--Hadamard L2L onto Morton-ordered children."""
        n_o, n_p = self.n_orth, int(loc_parent.shape[0])
        t_m, _, grps = self._get_m2m_data(child_level)
        wh = np.zeros((n_p, n_o, self.n_modes), dtype=self.dtype)
        for gi, cols in enumerate(grps):
            for go, rows in enumerate(grps):
                if cols.size and rows.size:
                    blk = t_m[np.ix_(rows, cols)]
                    wh[:, gi ^ go, cols] = loc_parent[:, rows] @ blk
        ch = np.einsum("kc,pkm->pcm", self.wh_signs, wh, optimize=True)
        return _c(ch[:, ::-1, :].reshape((n_p * n_o, self.n_modes)), self.dtype)

    def _get_m2l_ops(self, level: int) -> dict[str, Any]:
        if (cached := self._m2l_ops.get(level)) is not None:
            return cached
        dt, b_l = self.dtype, self.root_extent * (0.5**level)
        if self.engine_kind == "exp_m2l":
            from volumential.fmm import exp_m2l as em

            rule = em.build_exp_m2l_quadrature(self.tol, kappa_b=self.kappa * b_l)
            m2e = em.build_m2e_e2l_operators(self.order, rule)
            wz2y, wz2x, wy2z, wx2z = em.build_wigner_axis_rotations(self.order)
            n_lam, n_ch, n_sh = int(m2e.n_lam), int(m2e.n_ch), int(m2e.n_sh)
            r_ev = np.zeros((n_lam, n_ch, n_sh), dt)
            r_od = np.zeros_like(r_ev)
            for buf, k, col, val in (
                (r_ev, m2e.k_rad_even, m2e.rad_even_col, m2e.rad_even_val),
                (r_od, m2e.k_rad_odd, m2e.rad_odd_col, m2e.rad_odd_val),
            ):
                for ch in range(n_ch):
                    for r in range(k):
                        buf[:, ch, int(col[ch, r])] += val[ch, :, r].astype(dt)
            i32 = np.int32
            r_p = _c((r_ev + r_od).reshape((n_lam * n_ch, n_sh)).T, dt)
            r_n = _c((r_ev - r_od).reshape((n_lam * n_ch, n_sh)).T, dt)
            data: dict[str, Any] = {
                "inv_b": 1.0 / (4.0 * math.pi * b_l), "rule": rule, "m2e": m2e,
                "w_fwd": (None, _c(wz2y, dt), _c(wz2x, dt)),
                "w_inv": (None, _c(wy2z, dt), _c(wx2z, dt)),
                "rad_pos": r_p, "rad_neg": r_n, "rad_e2l": _c(m2e.rad_e2l_val, dt),
                "ch_re": np.asarray(m2e.ch_re_idx, i32),
                "ch_im": np.asarray(m2e.ch_im_idx, i32),
                "ch_is_im": np.asarray(m2e.ch_is_imag, i32),
                "sh_to_ch": np.asarray(m2e.sh_to_ch, i32),
                "sh_z_par": np.asarray(m2e.sh_z_par, dt),
                "az_re": _ctup(m2e.az_m2e_re_by_axis, dt),
                "az_im": _ctup(m2e.az_m2e_im_by_axis, dt),
                "az_e2l": _ctup(m2e.az_e2l_by_axis, dt),
                "phi_re": _ctup(rule.shift_re_by_cone, dt),
                "phi_im": _ctup(rule.shift_im_by_cone, dt),
                "rslices": _ring_slices(rule, 3, n_lam),
            }
        else:
            from volumential.fmm.taylor_m2l import basis as tb, operators as to

            ops = to.build_monomial_exp_operators(
                self.order, kind=self.kernel_type, tol=self.tol,
                box_extent=b_l, kappa=self.kappa, dim=self.dim,
            )
            pk = self._get_taylor_pk()
            sw = tb.build_taylor_axis_swaps(
                self.order, pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l), dim=self.dim,
            )
            n_m, n_g, n_r = int(ops.n_m), int(ops.n_gamma), int(ops.n_rad_slots)
            n_f, n_mod = n_g * n_r * 2 * n_m, int(ops.basis.n_modes)
            c2f = _scatter_sparse((n_f, n_mod), ops.c2f_val, ops.c2f_col, dt)
            f2c = _scatter_sparse((n_mod, n_f), ops.f2c_val, ops.f2c_col, dt)
            rule, n_lam = ops.rule, int(ops.rule.n_lam)
            lam_r = np.asarray(ops.lam_rho, np.float64)
            r_pow = np.arange(n_r - 1, -1, -1, dtype=np.int64)
            m_arr = np.arange(n_m, dtype=np.int64)
            deg = 2 * r_pow[:, None] + m_arr[None]
            val = (deg <= self.order) & (m_arr[None] < 2 if self.dim < 3 else True)
            lam_jsm = np.where(
                val[None], lam_r[:, None, None] ** np.where(val, deg, 0)[None], 0.0
            )
            ev_m = np.arange(0, n_m, 2, dtype=np.int32)
            od_m = np.arange(1, n_m, 2, dtype=np.int32)
            ev_ch = np.concatenate([ev_m, n_m + ev_m[ev_m > 0]]).astype(np.int32)
            od_ch = np.concatenate([od_m, n_m + od_m]).astype(np.int32)
            t2e_r, t2e_i, e2t_r, e2t_i = [], [], [], []
            for ax in range(self.dim):
                phi = np.asarray(rule.phi_mode_by_axis[ax], np.float64)
                wm = np.asarray(rule.weight_mode_by_axis[ax], np.float64)[:, None]
                for chs, dst in ((ev_ch, t2e_r), (od_ch, t2e_i)):
                    dst.append(
                        _c(np.column_stack([
                            np.cos(int(c) * phi) if c < n_m
                            else np.sin(int(c - n_m) * phi) for c in chs
                        ]), dt) if chs.size else np.empty((phi.size, 0), dt)
                    )
                ang = phi[:, None] * m_arr
                e2t_r.append(_c(wm * np.cos(ang), dt))
                e2t_i.append(_c(wm * np.sin(ang), dt))
            c_offs, _, _ = to.canonical_list2_cone_tables(dim=self.dim)
            phi_re, phi_im = [], []
            for cid in range(2 * self.dim):
                ax, offs = to.CONE_AXIS[cid], c_offs[cid]
                du, dv, dp = (
                    (offs[:, 0], offs[:, 1], offs[:, 2]) if self.dim == 3
                    else (offs[:, 0], np.zeros_like(offs[:, 0]), offs[:, 1])
                )
                lm = np.asarray(rule.lam_mode_by_axis[ax], np.float64)
                sm = np.asarray(rule.s_mode_by_axis[ax], np.float64)
                pm = np.asarray(rule.phi_mode_by_axis[ax], np.float64)
                dec = np.exp(-dp[:, None] * sm[None])
                ph = lm[None] * (du[:, None] * np.cos(pm) + dv[:, None] * np.sin(pm))
                phi_re.append(_c(dec * np.cos(ph), dt))
                phi_im.append(_c(dec * np.sin(ph), dt))
            wf = (None, *(_c(sw[i], dt) for i in range(self.dim - 1)))
            wi = (None, *(_c(sw[i].T, dt) for i in range(self.dim - 1)))
            data = {
                "ops": ops, "n_gamma": n_g, "n_rad": n_r, "n_m": n_m, "n_lam": n_lam,
                "n_f": n_f, "w_fwd": wf, "w_inv": wi, "c2f_t": _c(c2f.T, dt),
                "f2c_t": _c(f2c.T, dt), "lam_jsm": _c(lam_jsm, dt),
                "s_r": _c(ops.s_rho, dt),
                "lam_ch": _c(np.concatenate([lam_jsm, lam_jsm], 2), dt),
                "ev_m": ev_m, "od_m": od_m, "ev_ch": ev_ch, "od_ch": od_ch,
                "t2e_re": tuple(t2e_r), "t2e_im": tuple(t2e_i),
                "e2t_re": tuple(e2t_r), "e2t_im": tuple(e2t_i),
                "rslices": _ring_slices(rule, self.dim, n_lam),
                "phi_re": tuple(phi_re), "phi_im": tuple(phi_im),
                "g_scale": float(ops.global_scale),
                "mono_c": float(ops.monopole_const),
                "mono_bn": float(ops.monopole_b_norm),
            }
        self._m2l_ops[level] = data
        return data

    _get_exp_ops = _get_taylor_ops = _get_m2l_ops

    def _run_e2e(
        self, w_re: np.ndarray, w_im: np.ndarray, phi_re: np.ndarray,
        phi_im: np.ndarray, csr: _ConeCSRChunk, n_tgt: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        vr = np.zeros((n_tgt, int(w_re.shape[1])), dtype=self.dtype)
        vi = np.zeros_like(vr)
        if not csr.n_pairs or not n_tgt:
            return vr, vi
        if self.use_native_c:
            from volumential.fmm._exp_m2l_native_c import _run_exp_e2e_csr_native_c

            _run_exp_e2e_csr_native_c(
                w_re, w_im, phi_re, phi_im, csr.starts, csr.sbox, csr.cid,
                vr, vi, use_fp16_storage=False,
            )
            return vr, vi
        t_ids = np.repeat(np.arange(n_tgt, dtype=np.int32), np.diff(csr.starts))
        for p0 in range(0, csr.n_pairs, 4096):
            sl = slice(p0, min(csr.n_pairs, p0 + 4096))
            ts, ss, cs = t_ids[sl], csr.sbox[sl], csr.cid[sl]
            wr, wi, pr, pi = w_re[ss], w_im[ss], phi_re[cs], phi_im[cs]
            np.add.at(vr, ts, pr * wr - pi * wi)
            np.add.at(vi, ts, pr * wi + pi * wr)
        return vr, vi

    def _m2e_e2e(
        self, cr: np.ndarray, ne: int, rsl: list[slice], ch_re: np.ndarray,
        ch_im: np.ndarray, az_r: np.ndarray, az_i: np.ndarray,
        phi_r: np.ndarray, phi_i: np.ndarray, csr: _ConeCSRChunk, n_t: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        wr = np.zeros((cr.shape[0], ne), self.dtype)
        wm = np.zeros_like(wr)
        for j, sl in enumerate(rsl):
            if sl.start < sl.stop:
                wr[:, sl] = cr[:, j, ch_re] @ az_r[sl].T
                if ch_im.size:
                    wm[:, sl] = cr[:, j, ch_im] @ az_i[sl].T
        return self._run_e2e(wr, wm, phi_r, phi_i, csr, n_t)

    def apply_m2l_brick(
        self, mp_src: np.ndarray, cone_csrs: tuple[_ConeCSRChunk, ...],
        loc_tgt: np.ndarray, level: int,
    ) -> None:
        """Apply exact 2d-cone M2L from ``mp_src`` into ``loc_tgt``."""
        if all(c.n_pairs == 0 for c in cone_csrs) or loc_tgt.shape[0] == 0:
            return
        is_exp, op = self.engine_kind == "exp_m2l", self._get_m2l_ops(level)
        n_s, n_t = int(mp_src.shape[0]), int(loc_tgt.shape[0])
        for ax in range(3 if is_exp else self.dim):
            cp, cn = 2 * ax, 2 * ax + 1
            hp, hn = cone_csrs[cp].n_pairs > 0, cone_csrs[cn].n_pairs > 0
            if not hp and not hn:
                continue
            wf, wi = op["w_fwd"][ax], op["w_inv"][ax]
            mp_f, rsl = mp_src if wf is None else (mp_src @ wf.T), op["rslices"][ax]
            if is_exp:
                n_l, n_c = int(op["m2e"].n_lam), int(op["m2e"].n_ch)
                c_p = (mp_f @ op["rad_pos"]).reshape((n_s, n_l, n_c))
                c_n = (mp_f @ op["rad_neg"]).reshape((n_s, n_l, n_c))
                ne = int(op["rule"].mode_counts_by_axis[ax])
                ch_r, ch_i = op["ch_re"], op["ch_im"]
                az_r, az_i = op["az_re"][ax], op["az_im"][ax]
                drs = [np.zeros((n_t, n_l, n_c), self.dtype) for _ in range(2)]
            else:
                ng, nr, nm, nl = op["n_gamma"], op["n_rad"], op["n_m"], op["n_lam"]
                sr, lj = op["s_r"], op["lam_jsm"]
                fb = (mp_f @ op["c2f_t"]).reshape((n_s, ng, nr, 2 * nm))
                g0 = np.einsum("brc,jrc->bjc", fb[:, 0], op["lam_ch"], optimize=True)
                g1 = np.einsum("brc,jrc->bjc", fb[:, 1], op["lam_ch"], optimize=True)
                c_p, c_n = g0 + sr[None, :, None] * g1, g0 - sr[None, :, None] * g1
                ne = int(op["ops"].rule.mode_counts_by_axis[ax])
                ch_r, ch_i = op["ev_ch"], op["od_ch"]
                az_r, az_i = op["t2e_re"][ax], op["t2e_im"][ax]
                drs = [np.zeros((n_t, 2, nl, nm), self.dtype) for _ in range(2)]
            for idx, (cid, cr, act) in enumerate(((cp, c_p, hp), (cn, c_n, hn))):
                if not act:
                    continue
                vr, vm = self._m2e_e2e(
                    cr, ne, rsl, ch_r, ch_i, az_r, az_i,
                    op["phi_re"][cid], op["phi_im"][cid], cone_csrs[cid], n_t,
                )
                dr = drs[idx]
                if is_exp:
                    re_m, az_e = op["ch_is_im"] == 0, op["az_e2l"][ax]
                    for j, sl in enumerate(rsl):
                        if sl.start < sl.stop:
                            dr[:, j, re_m] = vr[:, sl] @ az_e[sl][:, re_m]
                            dr[:, j, ~re_m] = vm[:, sl] @ az_e[sl][:, ~re_m]
                else:
                    ev_m, od_m = op["ev_m"], op["od_m"]
                    er, ei = op["e2t_re"][ax], op["e2t_im"][ax]
                    for j, sl in enumerate(rsl):
                        if sl.start < sl.stop:
                            dr[:, 0, j, ev_m] = vr[:, sl] @ er[sl][:, ev_m]
                            dr[:, 1, j, ev_m] = vr[:, sl] @ ei[sl][:, ev_m]
                            if od_m.size:
                                dr[:, 0, j, od_m] = vm[:, sl] @ er[sl][:, od_m]
                                dr[:, 1, j, od_m] = vm[:, sl] @ ei[sl][:, od_m]
            if is_exp:
                comb = (
                    drs[0][:, :, op["sh_to_ch"]]
                    + op["sh_z_par"][None, None, :] * drs[1][:, :, op["sh_to_ch"]]
                )
                loc_ax = op["inv_b"] * np.einsum(
                    "bjs,sj->bs", comb, op["rad_e2l"], optimize=True
                )
            else:
                fl = np.empty((n_t, ng, nr, 2, nm), self.dtype)
                fl[:, 0] = np.einsum(
                    "bcjm,jrm->brcm", drs[0] + drs[1], lj, optimize=True
                )
                fl[:, 1] = np.einsum(
                    "bcjm,jrm->brcm",
                    (drs[1] - drs[0]) * sr[None, None, :, None], lj, optimize=True,
                )
                loc_ax = op["g_scale"] * (fl.reshape((n_t, op["n_f"])) @ op["f2c_t"])
            loc_tgt += loc_ax if wi is None else (loc_ax @ wi.T)
        if not is_exp and abs(op["mono_c"]) > 0.0:
            csc = float(op["g_scale"] * op["mono_c"] * (op["mono_bn"] ** 2))
            mp0, ar = mp_src[:, 0], np.arange(n_t, dtype=np.int32)
            for c in cone_csrs:
                if c.n_pairs > 0:
                    ti = np.repeat(ar, np.diff(c.starts))
                    np.add.at(loc_tgt[:, 0], ti, csc * mp0[c.sbox])


def _event_elapsed_ms_ooc(ev: Any) -> float | None:
    return _event_elapsed_ms(ev, wait=True)


def measure_opencl_m2l_ring_overlap(
    queue: Any, *, brick_side: int = 8, n_bricks: int = 12, order: int = 8,
    tol: float = 1e-6, kernel_type: str = "laplace", kappa: float = 0.0,
    root_extent: float = 2.0, level: int = 5, dtype: Any = "float64",
    vram_budget_bytes: int = 2 << 30, n_ring_slots: int = 3,
    pinned_staging: bool = True,
) -> dict[str, Any]:
    """Benchmark 3-queue triple-buffered OpenCL GPU ``H2D || M2L || D2H`` overlap."""
    _ = kernel_type
    import loopty.pipeline.out_of_core as looc
    from loopty import Rows

    import pyopencl as cl
    import pyopencl.array as cla

    from volumential.fmm import exp_m2l as em

    dt, side, r = np.dtype(dtype), int(brick_side), 3
    _, _, qc, qh, qd = create_three_opencl_queues(
        queue, profile=True, fresh_compute_queue=True
    )
    b_l = float(root_extent) * (0.5 ** int(level))
    o = em._upload_level_m2l_ops(
        qc, int(order), b_l, float(kappa), float(tol), dt, {}
    )
    n_sh, n_ch, n_lam = int(o.n_sh), int(o.n_ch), int(o.n_lam)
    inv_b = dt.type(1.0 / (4.0 * math.pi * b_l))
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    s2 = side + 2 * r
    in_o = np.all((fg := np.mgrid[0:s2, 0:s2, 0:s2].reshape(3, -1).T.astype(
        np.int64
    )) >= r, 1) & np.all(fg < r + side, 1)
    own_g, hal_g = fg[in_o], fg[~in_o]
    src_g = np.concatenate([own_g, hal_g], axis=0)
    n_tgt, n_hal, n_src = own_g.shape[0], hal_g.shape[0], src_g.shape[0]
    cone_dev, csr_b = [], 0
    for c in _build_brick_list2_cone_csrs(own_g, src_g, dim=3, level=level):
        st, sb, ci = (cla.to_device(qc, a) for a in (c.starts, c.sbox, c.cid))
        csr_b += int(c.starts.nbytes + c.sbox.nbytes + c.cid.nbytes)
        cone_dev.append((
            Rows(sb, offsets=st) if c.n_pairs else None,
            Rows(ci, offsets=st) if c.n_pairs else None, c.n_pairs,
        ))
    m_cnts = [int(o.rule.mode_counts_by_axis[ax]) for ax in range(3)]
    op_b = csr_b + dt.itemsize * (n_src + n_tgt) * (
        2 * n_lam * n_ch + n_sh + 2 * max(m_cnts)
    )
    if op_b >= int(vram_budget_bytes):
        raise VRAMBudgetExceeded(f"operator/scratch {op_b} >= {vram_budget_bytes}")
    c_p, c_n = (cla.empty(qc, (n_src, n_lam, n_ch), dt) for _ in range(2))
    d_p, d_n = (cla.empty(qc, (n_tgt, n_lam, n_ch), dt) for _ in range(2))
    rot_s, loc_r = cla.empty(qc, (n_src, n_sh), dt), cla.empty(qc, (n_tgt, n_sh), dt)
    wv = [
        tuple(cla.empty(qc, (n, m), dt) for n in (n_src, n_src, n_tgt, n_tgt))
        for m in m_cnts
    ]
    rm = tuple(
        Rows(o.ring_mode_idx_dev[a], offsets=o.ring_starts_dev[a]) for a in range(3)
    )
    w_fwd, w_inv = (None, o.w_z2y_dev, o.w_z2x_dev), (None, o.w_y2z_dev, o.w_x2z_dev)
    rad_kw = {
        "rad_even_val": o.rad_even_val_dev, "rad_even_col": o.rad_even_col_dev,
        "rad_odd_val": o.rad_odd_val_dev, "rad_odd_col": o.rad_odd_col_dev,
        "c_pos": c_p, "c_neg": c_n,
    }
    e2l_kw = {
        "d_pos": d_p, "d_neg": d_n, "rad_adj": o.rad_e2l_val_dev,
        "sh_to_ch": o.sh_to_ch_dev, "sh_z_par": o.sh_z_par_dev, "inv_box_ext": inv_b,
    }
    comp_e, rec = [], [False]
    w_ow = em._exp_wigner_rotate_overwrite_schedule
    w_ac = em._exp_wigner_rotate_acc_schedule

    class _M2LRunner:
        target = "opencl"

        def launch(
            self, q: Any, *, mp_dev: Any, loc_dev: Any, wait_for: Any = None
        ) -> Any:
            ev = cl.enqueue_marker(q, wait_for=list(wait_for or ()) or None)

            def _r(sc: Any, n0: int, n1: int, kw: dict[str, Any]) -> None:
                nonlocal ev
                ev = em._launch_2d(sc, q, "auto", n0, n1, spec_3, kw, wait_for=[ev])
                if rec[0]:
                    comp_e.append(ev)

            def _z(b: Any) -> None:
                nonlocal ev
                ev = cl.enqueue_fill_buffer(
                    q, b.data, np.uint8(0), 0, b.nbytes, wait_for=[ev]
                )

            written = False
            for ax in range(3):
                cp, cn = 2 * ax, 2 * ax + 1
                hp, hn = cone_dev[cp][2] > 0, cone_dev[cn][2] > 0
                if not hp and not hn:
                    continue
                mp_f = mp_dev
                if ax > 0:
                    _r(w_ow, n_sh, n_src, {
                        "inp": mp_dev, "w_val": w_fwd[ax], "w_col": o.w_col_dev,
                        "out": rot_s,
                    })
                    mp_f = rot_s
                _r(em.exp_m2e_radial_schedule, n_ch, n_src, {"mpole": mp_f} | rad_kw)
                ne, (wr, wi, vr, vi) = m_cnts[ax], wv[ax]
                for cid, cr, dr, act in ((cp, c_p, d_p, hp), (cn, c_n, d_n, hn)):
                    if not act:
                        _z(dr)
                        continue
                    _r(em.exp_m2e_azimuthal_schedule, ne, n_src, {
                        "c_ring": cr, "ring_of_mode": o.ring_of_mode_dev[ax],
                        "ch_re_idx": o.ch_re_idx_dev, "ch_im_idx": o.ch_im_idx_dev,
                        "az_re": o.az_m2e_re_dev[ax], "az_im": o.az_m2e_im_dev[ax],
                        "w_re": wr, "w_im": wi,
                    })
                    _r(em.exp_e2e_csr_schedule, ne, n_tgt, {
                        "w_re": wr, "w_im": wi, "phi_re": o.shift_re_dev[cid],
                        "phi_im": o.shift_im_dev[cid], "pair_sbox": cone_dev[cid][0],
                        "pair_cid": cone_dev[cid][1], "v_re": vr, "v_im": vi,
                    })
                    _r(em.exp_e2l_azimuthal_schedule, n_ch, n_tgt, {
                        "v_re": vr, "v_im": vi, "ring_mode_idx": rm[ax],
                        "az_adj": o.az_e2l_dev[ax], "ch_is_imag": o.ch_is_imag_dev,
                        "d_ring": dr,
                    })
                _r(
                    em._exp_e2l_radial_overwrite_schedule, n_sh, n_tgt,
                    e2l_kw | {"loc_out": loc_dev if ax == 0 else loc_r},
                )
                if ax > 0:
                    _r(w_ac if written else w_ow, n_sh, n_tgt, {
                        "inp": loc_r, "w_val": w_inv[ax], "w_col": o.w_col_dev,
                        "out": loc_dev,
                    })
                written = True
            if not written:
                _z(loc_dev)
            return ev

    active = min(int(n_ring_slots), max(1, int(n_bricks)))
    h_in = [
        _c(np.random.default_rng(42 + i).standard_normal((n_src, n_sh)), dt)
        for i in range(active)
    ]
    stm = looc.OutOfCoreStream(
        _M2LRunner(), backend="opencl", queue=qc, h2d_queue=qh, d2h_queue=qd,
        ring_depth=active, max_vram_bytes=int(vram_budget_bytes) - op_b,
        pinned=bool(pinned_staging), profile=True,
    )
    rkw: dict[str, Any] = {
        "inputs": lambda lc: {"mp_dev": h_in[int(lc.chunk_id) % active]},
        "output_specs": {"loc_dev": ((n_sh,), dt)},
        "output_sink": lambda _lc, _hm: None, "zero_outputs": False,
    }
    for is_rec, nb in ((False, 1), (True, int(n_bricks))):
        rec[0] = is_rec
        sp = [looc.ChunkSpec(i, i * n_tgt, (i + 1) * n_tgt) for i in range(nb)]
        tot = nb * n_tgt
        part = looc.ChunkPartition(
            tuple(sp), tot, looc.verify_partition(sp, tot, owner="m2l")
        )
        try:
            st = stm.run(part, **rkw)
        except looc.VRAMBudgetExceeded as exc:
            raise VRAMBudgetExceeded(str(exc)) from exc
    w, h2d, d2h = float(st.wall_ms), float(st.h2d_ms), float(st.d2h_ms)
    c_ms = float(
        sum(t for e in comp_e if (t := _event_elapsed_ms_ooc(e)) is not None)
    ) or float(st.compute_ms)
    tot_p = int(n_bricks) * (n_src + n_tgt) * n_sh * dt.itemsize
    return {
        "brick_side": side, "n_bricks": int(n_bricks), "order": int(order),
        "n_modes": n_sh, "n_owned_per_brick": n_tgt, "n_halo_per_brick": n_hal,
        "list2_halo_ratio": float(n_hal) / float(n_tgt), "n_ring_slots": active,
        "pinned_staging": bool(pinned_staging), "wall_ms": w, "h2d_ms": h2d,
        "compute_ms": c_ms, "d2h_ms": d2h,
        "overlap_eff": (h2d + c_ms + d2h) / max(w, 1e-9),
        "bound_ratio": w / max(c_ms, h2d + d2h, 1e-9),
        "pcie_bandwidth_gbs": (tot_p / 1e9) / max((h2d + d2h) * 1e-3, 1e-9),
        "total_pcie_bytes": tot_p, "peak_vram_bytes": int(st.peak_vram_bytes) + op_b,
        "vram_budget_bytes": int(vram_budget_bytes),
    }
