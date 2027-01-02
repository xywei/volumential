# SPDX-License-Identifier: MIT
"""Uniform and adaptive 2D/3D Laplace/Yukawa/Helmholtz box code."""

from __future__ import annotations

import itertools
import math
import time
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from scipy.special import hankel1, k0

from volumential.fmm.fast_volume_pareto.list1_engine import (
    FastSOGList1Engine,
    _apply_tree_cross_group_sog,
    _apply_tree_same_level_sog,
)
from volumential.fmm.fast_volume_pareto.octree import (
    CrossLevelPairGroup,
    CSRPairGroup,
    VolumeOctree3D,
)
from volumential.fmm.fast_volume_pareto.types import (
    _INV_4PI,
    _MAX_C_SH_P,
    ParetoBackend,
    ParetoKernelKind,
    ParetoVolumeTiming,
    _build_sh_2d_tables,
    _f64,
    _i32,
    _read_vmhwm_mb,
    _reshape_leaf_input,
    _unit_gl_pts_w,
    pareto_native_c_available,
)
from volumential.fmm.list1_sog_table import _validate_kernel_and_param


@lru_cache(maxsize=64)
def _cached_unit_laplace_p2m_l2p(
    order: int, quad_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cached unit-cube Laplace ``(p2m_u, l2p_u)`` matrices for ``(order, q)``."""
    from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

    pts, uw = _unit_gl_pts_w(3, int(quad_order))
    rm = eval_regular_solid_harmonics(
        int(order), pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
    )
    return _f64(uw[:, None] * rm), _f64(rm.T)


def _build_sparse_level_m2l_plan_safe(
    level: int, coords: np.ndarray, ops: Any, work_dtype: np.dtype[Any], *,
    use_merge_shift: bool = True,
) -> Any:
    """Build host 6-cone M2L plan supporting shallow and deep adaptive levels."""
    from volumential.fmm.exp_m2l import canonical_list2_cone_tables
    from volumential.fmm.fast_native_fmm import (
        _build_host_level_m2l_plan,
        _HostDirectCone,
        _HostLevelM2LPlan,
    )

    if level <= 7:
        return _build_host_level_m2l_plan(
            level, coords, 1 << level, ops, work_dtype, use_merge_shift=False
        )
    nl, (_, cl, cidl) = int(coords.shape[0]), canonical_list2_cone_tables()
    lut = {tuple(int(v) for v in c): i for i, c in enumerate(coords)}
    offs: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx, dy, dz in itertools.product(range(-3, 4), repeat=3):
        if max(abs(dx), abs(dy), abs(dz)) >= 2:
            p = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
            offs[int(cl[p])].append((dx, dy, dz, int(cidl[p])))
    cones, ntot = [], 0
    for cid in range(6):
        sts, sb, cids = np.zeros(nl + 1, np.int32), [], []
        for ti, (tx, ty, tz) in enumerate(coords.tolist()):
            px, py, pz = tx >> 1, ty >> 1, tz >> 1
            for dx, dy, dz, c_ in offs[cid]:
                s = (tx - dx, ty - dy, tz - dz)
                if (
                    abs((s[0] >> 1) - px) <= 1 and abs((s[1] >> 1) - py) <= 1
                    and abs((s[2] >> 1) - pz) <= 1 and s in lut
                ):
                    sb.append(lut[s])
                    cids.append(c_)
            sts[ti + 1] = len(sb)
        ntot += len(sb)
        cones.append(_HostDirectCone(sts, _i32(sb), _i32(cids), len(sb)))
    return _HostLevelM2LPlan(
        level, nl, nl, ops, tuple(cones), None, None, None, None, ntot
    )


def _build_sparse_hierarchy_plan_safe(
    parent_level: int, parent_coords: np.ndarray, child_coords: np.ndarray, *,
    order: int, root_extent: float, kappa: float, work_dtype: np.dtype[Any],
    use_rsr: bool = True,
) -> Any:
    """Build pure-host M2M/L2L plan without dense tables past level 7."""
    from volumential.fmm.exp_m2l import build_exp_rsr_m2m_operators
    from volumential.fmm.fast_native_fmm import (
        _build_host_hierarchy_plan,
        _HostHierarchyPlan,
    )

    if parent_level <= 7:
        return _build_host_hierarchy_plan(
            parent_level, parent_coords, child_coords, order=order,
            root_extent=root_extent, kappa=kappa,
            work_dtype=work_dtype, use_rsr=use_rsr,
        )
    nc = int(child_coords.shape[0])
    if nc == 0 or parent_coords.shape[0] == 0:
        return None
    dt = np.dtype(work_dtype)
    plut = {tuple(int(v) for v in c): i for i, c in enumerate(parent_coords)}
    cpar = _i32([plut[tuple(int(v) >> 1 for v in c)] for c in child_coords])
    coct = _i32(
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    )
    up, inv = np.unique(cpar, return_inverse=True)
    npar, cloc = int(up.size), np.arange(nc, dtype=np.int32)
    cids, cval = np.zeros((npar, 8), np.int32), np.zeros((npar, 8), dt)
    cids[inv, coct], cval[inv, coct] = cloc, dt.type(1.0)
    rsr = build_exp_rsr_m2m_operators(
        int(order),
        kappa_b_child=float(kappa) * float(root_extent) * 0.5 ** (parent_level + 1),
    )
    return _HostHierarchyPlan(
        parent_level, parent_level + 1, npar, nc, cids, cval, _i32(up), _i32(inv),
        coct, cloc, np.zeros((1, 1), dt), np.zeros((1, 1, 1), dt),
        np.zeros((1, 1, 1), np.int32), True, rsr,
    )


def _run_rsr_step_impl(
    hp: Any, src: np.ndarray, dst: np.ndarray, use_native: bool, *, upward: bool
) -> None:
    """Execute zero-JIT O(p^3) RSR M2M (upward) or L2L via Loopty or NumPy."""
    if hp.n_parents == 0 or (not upward and hp.n_active_children == 0):
        return
    rsr = hp.rsr_ops
    if use_native and rsr.is_cyclic:
        from loopty import Rows

        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        def _r(v: np.ndarray, o: np.ndarray) -> Any:
            return Rows(v, offsets=o)

        npar, nsh = int(hp.n_parents), int(rsr.n_sh)
        cids = _i32(hp.child_ids_dev).reshape(npar, 8)
        sz_s, sz_p, hp_v = _f64(rsr.sz_sign), _i32(rsr.sz_par), _f64(rsr.half_pow)
        if upward:
            tzo, co = _i32(rsr.tz_offs), _i32(rsr.c_offs)
            tzc, tzv = _r(_i32(rsr.tz_cols), tzo), _r(_f64(rsr.tz_vals), tzo)
            cc, cv = _r(_i32(rsr.c_cols), co), _r(_f64(rsr.c_vals), co)
            kn = native_c_pareto_kernel(
                "exp_rsr_collapse_step", "<f8", parallel=True
            )
            cur = _f64(
                (_f64(hp.child_valid_dev).reshape(npar, 8, 1) * hp_v)
                * src[np.where(cids >= 0, cids, 0)]
            )
            for mh in (4, 2, 1):
                inp = np.ascontiguousarray(np.stack([
                    cur[:, :mh].reshape(mh * npar, nsh),
                    cur[:, mh:].reshape(mh * npar, nsh),
                ]))
                ob = np.empty((1, mh * npar, nsh))
                kn(inp, sz_s, sz_p, tzc, tzv, cc, cv, ob)
                cur = ob[0].reshape(npar, mh, nsh)
            dst[hp.parent_local_ids_dev] += cur[:, 0]
        else:
            cto = _i32(rsr.ct_offs)
            cc, cv = _r(_i32(rsr.ct_cols), cto), _r(_f64(rsr.ct_vals), cto)
            eo, oo = _i32(rsr.tz_l2l_ev_offs), _i32(rsr.tz_l2l_od_offs)
            ec, oc = _i32(rsr.tz_l2l_ev_cols), _i32(rsr.tz_l2l_od_cols)
            ev, ov = _f64(rsr.tz_l2l_ev_vals), _f64(rsr.tz_l2l_od_vals)
            tzto = _i32(eo + oo)
            cl, vl = [], []
            for r in range(nsh):
                for a, b, acc in ((ec, oc, cl), (ev, ov, vl)):
                    for sl in (a[eo[r] : eo[r + 1]], b[oo[r] : oo[r + 1]]):
                        if sl.size:
                            acc.append(sl)
            tzc = _r(_i32(np.concatenate(cl)) if cl else np.zeros(0, np.int32), tzto)
            tzv = _r(_f64(np.concatenate(vl)) if vl else np.zeros(0), tzto)
            kn = native_c_pareto_kernel("exp_rsr_expand_step", "<f8", parallel=True)
            cur = _f64(src[hp.parent_local_ids_dev]).reshape(npar, 1, nsh)
            for mi in (1, 2, 4):
                raw = np.empty((2, mi * npar, nsh))
                kn(cur.reshape(1, mi * npar, nsh), sz_s, sz_p, tzc, tzv, cc, cv, raw)
                cur = np.ascontiguousarray(np.concatenate([
                    raw[0].reshape(npar, mi, nsh), raw[1].reshape(npar, mi, nsh)
                ], 1))
            val = _f64(hp.child_valid_dev).reshape(npar, 8) != 0.0
            dst[cids[val]] += cur[val] * hp_v[None]
        return
    if upward:
        from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

        apply_exp_rsr_m2m_numpy(
            rsr, src, hp.child_ids_dev, hp.child_valid_dev,
            hp.parent_local_ids_dev, dst,
        )
    else:
        from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

        apply_exp_rsr_l2l_numpy(
            rsr, src, hp.parent_local_ids_dev, hp.active_child_parent_dev,
            hp.active_child_oct_dev, hp.active_child_dst_dev, dst,
        )


def _run_level_m2l_impl(
    plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, use_native: bool
) -> None:
    """Execute zero-JIT 6-cone ExpM2L via Loopty Native-C or NumPy."""
    if plan.n_total_pairs == 0 or mp_lev.shape[0] == 0:
        return
    ops = plan.ops
    nb, nsh = int(mp_lev.shape[0]), int(ops.n_sh)
    inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))
    wcol, chim = _i32(ops.w_col_dev), _i32(ops.ch_is_imag_dev)
    rad_e = _f64(ops.rad_e2l_val_dev)
    ps = np.asarray([-1.0 if (math.isqrt(i) & 1) else 1.0 for i in range(nsh)])
    rad_f, shch, shzp = (
        _f64(rad_e * ps[None]), _i32(ops.sh_to_ch_dev), _f64(ops.sh_z_par_dev)
    )
    if use_native:
        from loopty import Rows

        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        k_ww = native_c_pareto_kernel("exp_wigner_rot", "<f8", accumulate=False)
        k_wa = native_c_pareto_kernel("exp_wigner_rot", "<f8", accumulate=True)
        k_m2e = native_c_pareto_kernel("exp_m2e_cone", "<f8")
        k_e2e = native_c_pareto_kernel("exp_e2e_csr", "<f8")
        k_ea = native_c_pareto_kernel("exp_e2l_cone", "<f8", accumulate=True)
        k_ew = native_c_pareto_kernel("exp_e2l_cone", "<f8", accumulate=False)
        rot_t, loc_r = np.empty((nb, nsh)), np.empty((nb, nsh))
    for ax in range(3):
        cp, cn = 2 * ax, 2 * ax + 1
        hp_, hn_ = (
            plan.direct_cones[cp].n_pairs > 0, plan.direct_cones[cn].n_pairs > 0
        )
        if not (hp_ or hn_):
            continue
        ne, rs = int(ops.rule.mode_counts_by_axis[ax]), _i32(ops.ring_starts_dev[ax])
        azm = _f64(np.vstack([ops.az_m2e_re_dev[ax], ops.az_m2e_im_dev[ax]]))
        aze = _f64(ops.az_e2l_dev[ax].T)
        w_in = _f64(ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev)
        w_out = _f64(ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev)
        if use_native:
            if ax == 0:
                mp_f = mp_lev
            else:
                k_ww(mp_lev, w_in, wcol, rot_t)
                mp_f = rot_t
            rm = Rows(np.arange(ne, dtype=np.int32), offsets=rs)
            wr, wi, vr, vi = (np.empty((nb, ne)) for _ in range(4))
            wrote = False
            for cid, csgn, act in ((cp, 1.0, hp_), (cn, -1.0, hn_)):
                if not act:
                    continue
                k_m2e(mp_f, rad_f, shch, shzp, rm, azm, chim, wr, wi, 1.0, csgn)
                cc = plan.direct_cones[cid]
                st = _i32(cc.starts_dev)
                k_e2e(
                    wr, wi, _f64(ops.shift_re_dev[cid]), _f64(ops.shift_im_dev[cid]),
                    Rows(_i32(cc.sbox_dev), offsets=st),
                    Rows(_i32(cc.cid_dev), offsets=st), vr, vi,
                )
                dst, kn = (
                    (loc_lev, k_ea) if ax == 0 else (loc_r, k_ea if wrote else k_ew)
                )
                kn(dst, rad_e, shch, shzp, rm, aze, chim, vr, vi, inv_b, csgn)
                wrote = wrote or (ax != 0)
            if ax != 0 and wrote:
                k_wa(loc_r, w_out, wcol, loc_lev)
            continue
        mp_f = mp_lev if ax == 0 else np.sum(w_in[None] * mp_lev[:, wcol], 1)
        la = np.zeros((nb, nsh))
        nlam, nch, im_m = int(ops.n_lam), int(ops.n_ch), chim != 0
        for cid, csgn, act in ((cp, 1.0, hp_), (cn, -1.0, hn_)):
            if not act:
                continue
            sgn = shzp if csgn < 0.0 else np.ones(nsh)
            wc = np.zeros((nb, ne), np.complex128)
            vc = np.zeros((nb, ne), np.complex128)
            for j in range(nlam):
                m0, m1 = int(rs[j]), int(rs[j + 1])
                ring = np.zeros((nb, nch))
                np.add.at(ring.T, shch, (mp_f * (sgn * rad_f[j])[None]).T)
                wc[:, m0:m1] = (
                    ring[:, ~im_m] @ azm[~im_m, m0:m1]
                    + 1j * (ring[:, im_m] @ azm[im_m, m0:m1])
                )
            cc = plan.direct_cones[cid]
            phi = ops.shift_re_dev[cid] + 1j * ops.shift_im_dev[cid]
            for t in range(nb):
                j0, j1 = int(cc.starts_dev[t]), int(cc.starts_dev[t + 1])
                if j1 > j0:
                    vc[t] = np.sum(
                        wc[cc.sbox_dev[j0:j1]] * phi[cc.cid_dev[j0:j1]], 0
                    )
            for j in range(nlam):
                m0, m1 = int(rs[j]), int(rs[j + 1])
                rg = np.where(
                    im_m[None], vc.imag[:, m0:m1] @ aze[:, m0:m1].T,
                    vc.real[:, m0:m1] @ aze[:, m0:m1].T,
                )
                la += (inv_b * sgn * rad_e[j])[None] * rg[:, shch]
        loc_lev += la if ax == 0 else np.sum(w_out[None] * la[:, wcol], 1)


def _eval_free_space_kernel(
    dim: int, kernel: str, param: float, diff: np.ndarray
) -> np.ndarray:
    """Evaluate free-space 2D/3D Laplace/Yukawa/Helmholtz kernel."""
    r = np.sqrt(np.sum(diff * diff, axis=-1))
    if dim == 3:
        if kernel == "laplace":
            return _INV_4PI / r
        c = -param if kernel == "yukawa" else 1j * param
        return _INV_4PI * np.exp(c * r) / r
    if kernel == "laplace":
        return (-0.5 / math.pi) * np.log(r)
    return (
        (0.5 / math.pi) * k0(param * r)
        if kernel == "yukawa" else 0.25j * hankel1(0, param * r)
    )


def _proxy_shell_points(dim: int, half_w: float, p_side: int) -> np.ndarray:
    """Return proxy points on a 2D square perimeter or 3D cube surface."""
    t = np.linspace(-half_w, half_w, p_side)
    if dim == 2:
        return np.asarray([
            pt for v in t[:-1]
            for pt in ((v, -half_w), (half_w, v), (-v, half_w), (-half_w, -v))
        ], float)
    a, b = (g.ravel() for g in np.meshgrid(t, t, indexing="ij"))
    p, n = np.full_like(a, half_w), np.full_like(a, -half_w)
    pts = np.vstack([
        np.column_stack(c)
        for c in ((p, a, b), (n, a, b), (a, p, b), (a, n, b), (a, b, p), (a, b, n))
    ])
    _, idx = np.unique(np.round(pts, 12), axis=0, return_index=True)
    return _f64(pts[np.sort(idx)])


class _KIFMMFarField:
    """Compact resonance-free KIFMM far-field engine for 2D & 3D Helmholtz."""

    def __init__(
        self, tree: VolumeOctree3D, kernel: str, param: float, tol: float,
        unit_pts: np.ndarray, unit_w: np.ndarray,
    ) -> None:
        self.tree, self.dim, self.kernel, self.param = tree, tree.dim, kernel, param
        dt = np.dtype(np.complex128 if kernel == "helmholtz" else np.float64)
        self.dtype, self.unit_pts, self.unit_w = dt, unit_pts, unit_w
        nd = max(3, min(12, math.ceil(-math.log10(tol))))
        is_h = kernel == "helmholtz"
        ps = (
            max(4, min(14, nd + 2))
            if self.dim == 2 else max(4, min(7, (nd + 3) // 2))
        )
        if is_h and tree.max_level >= 2:
            kh_c = float(param) * tree.root_extent * 0.25
            ps = max(
                ps,
                min(16, math.ceil(1.8 * kh_c) + 4) if self.dim == 2
                else min(9, math.ceil(0.8 * kh_c) + 4),
            )
        eq0 = _proxy_shell_points(self.dim, 0.65, ps)
        self.eq_u = (
            np.vstack([eq0, _proxy_shell_points(self.dim, 0.57, max(3, ps - 1))])
            if is_h else eq0
        )
        self.chk_u = _proxy_shell_points(self.dim, 1.45, ps + int(is_h))
        self.n_eq = int(self.eq_u.shape[0])
        def _ac(a: Any) -> np.ndarray:
            return np.ascontiguousarray(a, dt)

        self._p2m: dict[int, np.ndarray] = {}
        self._l2p: dict[int, np.ndarray] = {}
        self._m2m: dict[int, list[np.ndarray]] = {}
        self._l2l: dict[int, list[np.ndarray]] = {}
        self._loc_pinv: dict[int, np.ndarray] = {}
        self._m2l: dict[int, dict[tuple[int, ...], np.ndarray]] = {}
        ch_offs = list(itertools.product((-0.25, 0.25), repeat=self.dim))
        rc = max(1e-14, 0.01 * tol)
        for lv in range(2, tree.n_levels):
            h = tree.root_extent * (0.5**lv)
            eq, ck = h * self.eq_u, h * self.chk_u
            up = _ac(np.linalg.pinv(self._ev(ck, eq), rcond=rc))
            self._loc_pinv[lv] = _ac(np.linalg.pinv(self._ev(eq, ck), rcond=rc))
            self._p2m[lv] = _ac(
                ((h**self.dim) * unit_w)[:, None]
                * (up @ self._ev(ck, h * unit_pts)).T
            )
            self._l2p[lv] = _ac(self._ev(h * unit_pts, ck).T)
            if lv < tree.max_level:
                ces = [
                    (h * np.asarray(o, float))[None] + (0.5 * h) * self.eq_u
                    for o in ch_offs
                ]
                self._m2m[lv] = [_ac((up @ self._ev(ck, ce)).T) for ce in ces]
                self._l2l[lv] = [_ac(self._ev(ce, ck)) for ce in ces]
        for pl, gl in self._l2l.items():
            cp = self._loc_pinv[pl + 1]
            self._l2l[pl] = [_ac((cp @ g).T) for g in gl]

    def _ev(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Evaluate free-space kernel matrix ``G(x, y)``."""
        return _eval_free_space_kernel(
            self.dim, self.kernel, self.param, x[:, None] - y[None]
        )

    def _get_m2l(self, lev: int, delta: tuple[int, ...]) -> np.ndarray:
        """Return cached M2L operator for offset *delta*."""
        cache = self._m2l.setdefault(lev, {})
        mat = cache.get(delta)
        if mat is None:
            h = self.tree.root_extent * (0.5**lev)
            g = self._ev(
                (h * np.asarray(delta, float))[None] + h * self.eq_u, h * self.eq_u
            )
            mat = cache[delta] = np.ascontiguousarray(
                (self._loc_pinv[lev] @ g).T, self.dtype
            )
        return mat

    def evaluate(
        self, f_2d: np.ndarray, out: np.ndarray,
        same_topos: dict[int, tuple[np.ndarray, Any]],
    ) -> int:
        """Execute upward/List-2/List-3/4/downward KIFMM far-field pass."""
        tr, d, nck = self.tree, self.dim, int(self.chk_u.shape[0])
        wdt = np.result_type(f_2d.dtype, self.dtype)
        mp = np.zeros((tr.n_boxes, self.n_eq), wdt)
        loc = np.zeros((tr.n_boxes, nck), wdt)
        flops, ls = 0, tr.level_starts
        for lv, (lids, _) in same_topos.items():
            if lv >= 2:
                mp[tr.leaf_box_ids[lids]] = f_2d[lids] @ self._p2m[lv]
                flops += 2 * int(lids.size) * f_2d.shape[1] * self.n_eq
        for up in (True, False):
            lvs = range(tr.max_level - 1, 1, -1) if up else range(2, tr.max_level)
            mats, vec = (self._m2m, mp) if up else (self._l2l, loc)
            for pl in lvs:
                ml = mats[pl]
                for pb in range(int(ls[pl]), int(ls[pl + 1])):
                    if tr.box_is_leaf[pb] == 0:
                        for oi, cb in enumerate(tr.box_children[pb]):
                            if cb >= 0:
                                dst, src = (pb, int(cb)) if up else (int(cb), pb)
                                vec[dst] += vec[src] @ ml[oi]
            if not up:
                break
            poffs = list(itertools.product((-1, 0, 1), repeat=d))
            for lv in range(2, tr.n_levels):
                plut = tr._level_lookup[lv - 1]
                for tb in range(int(ls[lv]), int(ls[lv + 1])):
                    pb_i = int(tr.box_parent[tb])
                    pco = tuple(int(x) for x in tr.box_coords[pb_i])
                    tco = tuple(int(x) for x in tr.box_coords[tb])
                    for poff in poffs:
                        pnb = plut.get(tuple(pco[a] + poff[a] for a in range(d)))
                        if pnb is None or tr.box_is_leaf[pnb] == 1:
                            continue
                        for sb in tr.box_children[pnb]:
                            sbi = int(sb)
                            if sbi >= 0:
                                dl = tuple(
                                    tco[a] - int(tr.box_coords[sbi, a])
                                    for a in range(d)
                                )
                                if max(abs(x) for x in dl) > 1:
                                    loc[tb] += mp[sbi] @ self._get_m2l(lv, dl)
                                    flops += 2 * self.n_eq * nck
            if not tr.is_uniform:
                for is_m2p, grp in ((True, tr.list3_m2p), (False, tr.list4_p2l)):
                    for g in range(int(grp.tgt_ids.size)):
                        tid = int(grp.tgt_ids[g])
                        acc = np.zeros(self.n_eq, wdt) if not is_m2p else None
                        for ip in range(
                            int(grp.group_starts[g]), int(grp.group_starts[g + 1])
                        ):
                            sid = int(grp.src_ids[ip])
                            li, bi = (tid, sid) if is_m2p else (sid, tid)
                            lp = (
                                tr.leaf_centers[li][None]
                                + tr.leaf_h[li] * self.unit_pts
                            )
                            ep = tr.box_centers[bi][None] + tr.box_h[bi] * self.eq_u
                            if is_m2p:
                                out[tid] += self._ev(lp, ep) @ mp[sid]
                            else:
                                assert acc is not None
                                wf = (tr.leaf_h[sid] ** d) * self.unit_w * f_2d[sid]
                                acc += self._ev(ep, lp) @ wf
                        if not is_m2p:
                            assert acc is not None
                            loc[tid] += self._loc_pinv[int(tr.box_level[tid])] @ acc
        for lv, (lids, _) in same_topos.items():
            if lv >= 2:
                out[lids] += loc[tr.leaf_box_ids[lids]] @ self._l2p[lv]
                flops += 2 * int(lids.size) * nck * out.shape[1]
        return flops


class FastSOGVolumeFMM:
    """Pareto-optimal uniform & adaptive 2D/3D volume box code."""

    def __init__(
        self, tree: VolumeOctree3D, *, quad_order: int,
        kernel: ParetoKernelKind = "laplace", kappa: float = 0.0,
        tol: float = 1.0e-9, order: int | None = None,
        use_merge_shift: bool = True, backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        kind, param, dtype = _validate_kernel_and_param(kernel, kappa)
        self.tree, self.dim, self.quad_order = tree, tree.dim, int(quad_order)
        self.n_q = self.quad_order**self.dim
        self.kernel, self.dtype = kind, dtype
        self.kappa, self.tol = param, float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves, self.n_dof = tree.n_leaves, tree.n_leaves * self.n_q
        self._unit_pts, self._unit_w = _unit_gl_pts_w(self.dim, self.quad_order)

        need_c = not tree.is_uniform
        self._same_topos = tree.same_level_leaf_topologies()
        if self.kernel == "laplace" and self.dim == 3:
            self._unit_sog: FastSOGList1Engine | None = FastSOGList1Engine(
                self.quad_order, kernel="laplace", kappa=0.0, box_extent=1.0,
                tol=self.tol, cross_level=need_c, dim=self.dim,
            )
            self._sog_by_level = dict.fromkeys(self._same_topos, self._unit_sog)
        else:
            self._unit_sog = None
            alvs = set(self._same_topos)
            if need_c:
                for grp in (
                    tree.cross_list1_c2f, tree.cross_list1_f2c,
                    tree.cross_list34_c2f, tree.cross_list34_f2c,
                ):
                    if grp.n_pairs > 0:
                        alvs.update(int(x) for x in np.unique(grp.pair_coarse_level))
            self._sog_by_level = {
                lv: FastSOGList1Engine(
                    self.quad_order, kernel=self.kernel, kappa=self.kappa,
                    box_extent=tree.root_extent * (0.5**lv), tol=self.tol,
                    cross_level=need_c, dim=self.dim,
                )
                for lv in sorted(alvs)
            }

        self._has_far = tree.max_level >= 2
        self._use_kifmm = self._has_far and (
            self.dim == 2 or self.kernel == "helmholtz"
        )
        self._kifmm: _KIFMMFarField | None = None
        self.order, self.n_sh = 0, 0
        self._m2l_plans: dict[int, Any] = {}
        self._hier_plans: dict[int, Any] = {}
        self._p2m_mats: dict[int, np.ndarray] = {}
        self._l2p_mats_t: dict[int, np.ndarray] = {}
        self._sh_t: tuple[np.ndarray, ...] = ()

        if self._use_kifmm:
            self._kifmm = _KIFMMFarField(
                tree, self.kernel, self.kappa, self.tol,
                self._unit_pts, self._unit_w,
            )
            self.n_sh = self._kifmm.n_eq
        elif self._has_far:
            from volumential.fmm.exp_m2l import (
                eval_regular_solid_harmonics,
                select_exp_m2l_order,
            )
            from volumential.fmm.fast_native_fmm import _get_host_level_m2l_ops
            from volumential.fmm.pde_recurrence.recurrences import (
                laplace_3d_recurrence_tables,
            )

            mkb = self.kappa * tree.root_extent * (0.5 ** min(2, tree.max_level))
            bp = select_exp_m2l_order(
                self.tol if self.tol <= 1e-9 else (0.05 * self.tol), kappa_b=mkb
            )
            if self.tol <= 2e-9:
                bp = max(bp, 27 if self.tol <= 2e-10 else 25)
            if need_c:
                bp = max(
                    bp, min(math.ceil(math.log(0.1 * self.tol) / math.log(0.36)),
                            _MAX_C_SH_P)
                )
            self.order, self.n_sh = int(bp if order is None else order), 0
            self.n_sh = (self.order + 1) ** 2
            wdt, m2lt = np.dtype(np.float64), max(1e-13, 0.25 * self.tol)
            for lv in range(2, tree.n_levels):
                b0, b1 = int(tree.level_starts[lv]), int(tree.level_starts[lv + 1])
                if b1 > b0:
                    ops = _get_host_level_m2l_ops(
                        self.order, tree.root_extent * (0.5**lv),
                        self.kappa, m2lt, wdt,
                    )
                    self._m2l_plans[lv] = _build_sparse_level_m2l_plan_safe(
                        lv, tree.box_coords[b0:b1], ops, wdt,
                        use_merge_shift=use_merge_shift,
                    )
            for pl in range(2, tree.max_level):
                p0, p1 = int(tree.level_starts[pl]), int(tree.level_starts[pl + 1])
                c1 = int(tree.level_starts[pl + 2])
                if p1 > p0 and c1 > p1:
                    hp = _build_sparse_hierarchy_plan_safe(
                        pl, tree.box_coords[p0:p1], tree.box_coords[p1:c1],
                        order=self.order, root_extent=tree.root_extent,
                        kappa=self.kappa, work_dtype=wdt, use_rsr=True,
                    )
                    if hp is not None:
                        self._hier_plans[pl] = hp
            if self.kernel == "laplace":
                p2m_u, l2p_u = _cached_unit_laplace_p2m_l2p(
                    self.order, self.quad_order
                )
                self._p2m_mats = dict.fromkeys(self._same_topos, p2m_u)
                self._l2p_mats_t = dict.fromkeys(self._same_topos, l2p_u)
            else:
                for lv in self._same_topos:
                    hl = tree.root_extent * (0.5**lv)
                    rm = eval_regular_solid_harmonics(
                        self.order, self._unit_pts[:, 0], self._unit_pts[:, 1],
                        self._unit_pts[:, 2], kappa_b=self.kappa * hl,
                    )
                    self._p2m_mats[lv] = _f64(((hl**3) * self._unit_w)[:, None] * rm)
                    self._l2p_mats_t[lv] = _f64(rm.T)
            if need_c:
                anm, bnm, _, secc, subc = laplace_3d_recurrence_tables(self.order)
                self._sh_t = _build_sh_2d_tables(
                    self.order, *(_f64(x) for x in (anm, bnm, secc, subc))
                )
        self.setup_time_s = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _eval_sh_csr_numpy(
        self, grp: CSRPairGroup, sh_arr: np.ndarray, lf_arr: np.ndarray, *,
        is_m2p: bool,
    ) -> None:
        """Pure-NumPy fallback for adaptive List-3 M2P and List-4 P2L."""
        from volumential.fmm.exp_m2l import (
            _scaled_spherical_kn_ratio,
            eval_real_spherical_harmonics,
        )

        tr = self.tree
        for g in range(int(grp.tgt_ids.size)):
            tid = int(grp.tgt_ids[g])
            for ip in range(int(grp.group_starts[g]), int(grp.group_starts[g + 1])):
                sid = int(grp.src_ids[ip])
                lf_i, bx_i = (tid, sid) if is_m2p else (sid, tid)
                bh = float(tr.box_h[bx_i])
                d = (
                    tr.leaf_centers[lf_i][None] + tr.leaf_h[lf_i] * self._unit_pts
                    - tr.box_centers[bx_i][None]
                ) / bh
                ish, r = eval_real_spherical_harmonics(
                    self.order, d[:, 0], d[:, 1], d[:, 2]
                )
                ir = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
                ish, rn1, kb = ish.copy(), ir.copy(), self.kappa * bh
                for n in range(self.order + 1):
                    fac = (
                        rn1 * _scaled_spherical_kn_ratio(n, kb * r)
                        if kb > 0.0 else rn1
                    )
                    ish[..., n * n : (n + 1) ** 2] *= fac[..., None]
                    rn1 = rn1 * ir
                if is_m2p:
                    lf_arr[tid] += (_INV_4PI / bh) * (ish @ sh_arr[sid])
                else:
                    wf = ((tr.leaf_h[sid] ** 3) * _INV_4PI / bh) * self._unit_w
                    sh_arr[tid] += (wf * lf_arr[sid]) @ ish

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 2D/3D volume potential on leaf densities *f_leaves*."""
        f_2d, dt, osh = _reshape_leaf_input(
            f_leaves, self.n_leaves, self.n_q, self.dtype
        )
        if np.iscomplexobj(f_2d) and self.dtype == np.float64:
            u_re = self.solve(np.ascontiguousarray(f_2d.real, np.float64))
            u_im = self.solve(np.ascontiguousarray(f_2d.imag, np.float64))
            return (u_re + 1j * u_im).reshape(osh)
        tt0, tr = time.perf_counter(), self.tree
        out = np.zeros((self.n_leaves, self.n_q), dtype=dt)

        t0 = time.perf_counter()
        flops = _apply_tree_same_level_sog(
            self._same_topos, lambda lv: self._sog_by_level[lv],
            lambda lv: (tr.root_extent * (0.5**lv)) ** 2 if self._unit_sog else 1.0,
            f_2d, out, self.n_leaves, self.backend,
        )
        t_near = time.perf_counter() - t0

        t0 = time.perf_counter()
        if not tr.is_uniform:
            c_grps: tuple[tuple[Literal["c2f", "f2c"], CrossLevelPairGroup], ...] = (
                ("c2f", tr.cross_list1_c2f), ("f2c", tr.cross_list1_f2c),
                ("c2f", tr.cross_list34_c2f), ("f2c", tr.cross_list34_f2c),
            )
            for dn, grp in c_grps:
                flops += _apply_tree_cross_group_sog(
                    dn, grp, tr.root_extent, self._unit_sog,
                    self._sog_by_level, f_2d, out, self.backend,
                )
            p2p = tr.list34_p2p
            if p2p.n_pairs > 0:
                can_c = (
                    self.dim == 3 and self.kernel != "helmholtz"
                    and not np.iscomplexobj(f_2d)
                    and self.backend in ("auto", "c") and pareto_native_c_available()
                )
                if can_c:
                    from loopty import Rows

                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    rs = Rows(_i32(p2p.src_ids), offsets=_i32(p2p.group_starts))
                    native_c_pareto_kernel(
                        "smooth_p2p", "<f8", is_yukawa=(self.kappa > 0.0),
                        parallel=True,
                    )(
                        _i32(p2p.tgt_ids), rs, self._unit_pts, self._unit_w,
                        tr.leaf_centers, tr.leaf_h, float(self.kappa), f_2d, out,
                    )
                else:
                    up = self._unit_pts
                    for g in range(int(p2p.tgt_ids.size)):
                        tl = int(p2p.tgt_ids[g])
                        tp = tr.leaf_centers[tl][None] + tr.leaf_h[tl] * up
                        for ip in range(
                            int(p2p.group_starts[g]), int(p2p.group_starts[g + 1])
                        ):
                            sl = int(p2p.src_ids[ip])
                            sp = tr.leaf_centers[sl][None] + tr.leaf_h[sl] * up
                            wf = (
                                (tr.leaf_h[sl] ** self.dim) * self._unit_w * f_2d[sl]
                            )
                            out[tl] += _eval_free_space_kernel(
                                self.dim, self.kernel, self.kappa,
                                tp[:, None] - sp[None],
                            ) @ wf
                flops += p2p.n_pairs * self.n_q * self.n_q * 12
        t_cross = time.perf_counter() - t0

        t0 = time.perf_counter()
        if self._use_kifmm and self._kifmm is not None:
            flops += self._kifmm.evaluate(f_2d, out, self._same_topos)
        elif self._has_far:
            use_c = self.backend in ("auto", "c") and pareto_native_c_available()
            if self.backend == "c" and not use_c:
                raise RuntimeError("Compiled Loopty Pareto backend unavailable")
            if use_c:
                from loopty import Rows

                from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            def _bmm(
                a: np.ndarray, b: np.ndarray, dst: np.ndarray | None = None
            ) -> np.ndarray:
                if not use_c:
                    if dst is None:
                        return a @ b
                    dst[:] += a @ b
                    return dst
                o = (
                    np.empty((int(a.shape[0]), int(b.shape[1])), float)
                    if dst is None else dst
                )
                native_c_pareto_kernel(
                    "batched_matmul", "<f8", accumulate=(dst is not None),
                    parallel=(a.shape[0] >= 4),
                )(a, b, o)
                return o

            def _hier(arr: np.ndarray, upward: bool) -> None:
                lvs = (
                    range(tr.max_level - 1, 1, -1)
                    if upward else range(2, tr.max_level)
                )
                for pl in lvs:
                    hp = self._hier_plans.get(pl)
                    if hp is None:
                        continue
                    p0, p1 = int(tr.level_starts[pl]), int(tr.level_starts[pl + 1])
                    c0, c1 = p1, int(tr.level_starts[pl + 2])
                    s_s, d_s = (slice(c0, c1), slice(p0, p1)) if upward else (
                        slice(p0, p1), slice(c0, c1)
                    )
                    buf = np.ascontiguousarray(arr[d_s])
                    _run_rsr_step_impl(
                        hp, np.ascontiguousarray(arr[s_s]), buf, use_c, upward=upward
                    )
                    arr[d_s] = buf

            mp = np.zeros((tr.n_boxes, self.n_sh), float)
            loc = np.zeros((tr.n_boxes, self.n_sh), float)
            for lv, (lids, _) in self._same_topos.items():
                if lv >= 2:
                    vsc = (
                        (tr.root_extent * (0.5**lv)) ** 3
                        if self.kernel == "laplace" else 1.0
                    )
                    fs = (
                        f_2d if lids.size == self.n_leaves
                        else np.ascontiguousarray(f_2d[lids])
                    )
                    sub = _bmm(fs, self._p2m_mats[lv])
                    mp[tr.leaf_box_ids[lids]] = sub * vsc if vsc != 1.0 else sub
                    flops += 2 * int(lids.size) * self.n_q * self.n_sh
            _hier(mp, upward=True)
            for lv, plan in self._m2l_plans.items():
                b0, b1 = int(tr.level_starts[lv]), int(tr.level_starts[lv + 1])
                ll = np.zeros((b1 - b0, self.n_sh), float)
                _run_level_m2l_impl(plan, np.ascontiguousarray(mp[b0:b1]), ll, use_c)
                loc[b0:b1] += ll
                flops += int(plan.n_total_pairs) * self.n_sh * 8
            if not tr.is_uniform:
                for is_m2p, kl, gl in (
                    (True, "m2p", tr.list3_m2p), (False, "p2l", tr.list4_p2l)
                ):
                    if gl.n_pairs == 0:
                        continue
                    if use_c:
                        rs = Rows(_i32(gl.src_ids), offsets=_i32(gl.group_starts))
                        kn = native_c_pareto_kernel(
                            f"sh_{kl}", "<f8", is_yukawa=(self.kappa > 0.0),
                            parallel=True,
                        )
                        if is_m2p:
                            kn(
                                _i32(gl.tgt_ids), rs, self._unit_pts,
                                tr.leaf_centers, tr.leaf_h, tr.box_centers,
                                tr.box_h, float(self.kappa), *self._sh_t, mp, out,
                            )
                        else:
                            kn(
                                _i32(gl.tgt_ids), rs, self._unit_pts, self._unit_w,
                                tr.box_centers, tr.box_h, tr.leaf_centers,
                                tr.leaf_h, float(self.kappa), *self._sh_t, loc, f_2d,
                            )
                    else:
                        self._eval_sh_csr_numpy(
                            gl, mp if is_m2p else loc, out if is_m2p else f_2d,
                            is_m2p=is_m2p,
                        )
                    flops += gl.n_pairs * self.n_q * self.n_sh * 4
            del mp
            _hier(loc, upward=False)
            for lv, (lids, _) in self._same_topos.items():
                if lv >= 2:
                    ls = np.ascontiguousarray(loc[tr.leaf_box_ids[lids]])
                    if lids.size == self.n_leaves:
                        _bmm(ls, self._l2p_mats_t[lv], out)
                    else:
                        out[lids] += _bmm(ls, self._l2p_mats_t[lv])
                    flops += 2 * int(lids.size) * self.n_q * self.n_sh
        t_far = time.perf_counter() - t0
        ttot = time.perf_counter() - tt0
        self.last_timing = ParetoVolumeTiming(
            self.setup_time_s, t_near, t_far, t_cross, ttot, flops,
            (flops / max(ttot, 1e-12)) * 1e-9, _read_vmhwm_mb(),
            tr.n_boxes, self.n_leaves, self.n_dof,
        )
        return out.reshape(osh)
