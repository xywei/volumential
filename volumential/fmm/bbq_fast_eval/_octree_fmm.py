# SPDX-License-Identifier: MIT
"""Compiled 3D octree FMM setup and far-field evaluation for Fast BBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._bie_common.dispatch import as_f64, as_i32
from volumential.fmm.bbq_fast_eval._backend import (
    _cached_check_sphere_basis,
    _can_use_compiled,
    _get_bbq_fast_lib,
    _loopty_octree_m2l_apply_mats,
    _select_ball_order,
)
from volumential.fmm.bbq_fast_eval.specs import FastBBQOperatorSpec
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
)


class _CompiledOctreeFarField:
    """Compiled Loopty/AOT spherical-harmonic/Bessel 3D Octree FMM far field."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float = 1e-9, order_fmm: int | None = None, sep_factor: float = 1.95,
        cache_m2l: bool = False, n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        self.cache_m2l, self.n_threads = bool(cache_m2l), int(n_threads)
        ofmm = _select_ball_order(tol) if order_fmm is None else int(order_fmm)
        self.order_fmm, self.n_modes = ofmm, (ofmm + 1) ** 2
        self.use_compiled = _can_use_compiled(surface, ofmm, bool(use_compiled))
        self.sep_factor = float(sep_factor)
        n_p, n_b, nodes, nrms = (
            surface.n_panels, surface.n_b, surface.nodes, surface.normals
        )
        mins, maxs = np.min(nodes, axis=0), np.max(nodes, axis=0)
        ext = (float(np.max(maxs - mins)) or 1.0) * (1.0 + 2e-5)
        orig = 0.5 * (mins + maxs) - 0.5 * ext
        caps = ((24, 0), (44, 2), (450, 3), (1800, 4), (7200, 5))
        lev = next((lv for cap, lv in caps if n_p <= cap), 6)
        self.level, self.enabled = lev, lev >= 2
        self._s_xyz = tuple(as_f64(nodes[:, a]) for a in range(3))
        self._s_nrm = tuple(as_f64(nrms[:, a]) for a in range(3))
        self._s_src6 = (
            *(a.reshape(n_p, n_b) for a in self._s_xyz),
            *(a.reshape(n_p, n_b) for a in self._s_nrm),
        )
        self.panel_to_leaf = np.zeros(n_p, np.int32)
        self.pt_to_leaf = np.zeros(surface.n_nodes, np.int32)
        self.near_panels: list[tuple[int, ...]] = []
        self.far_panels: list[tuple[int, ...]] = []
        self._levels_data: list[dict[str, Any]] = []
        self._chk_dirs, self._chk_wts, self._y_chk_T = (
            _cached_check_sphere_basis(ofmm)
        )
        self._n_chk, self.storage_floats = int(self._chk_dirs.shape[0]), 0
        if not self.enabled:
            self.n_leaves = 1
            lc = as_f64(np.mean(surface.panel_centers, axis=0, keepdims=True))
            self.leaf_centers = lc
            self.leaf_radius = float(np.max(np.linalg.norm(nodes - lc[0], axis=-1)))
            self.near_panels = [
                tuple(j for j in range(n_p) if j != i) for i in range(n_p)
            ]
            self.far_panels = [() for _ in range(n_p)]
            return
        self._build_hierarchy(orig, ext, lev)

    def _build_hierarchy(self, orig: np.ndarray, ext: float, lev: int) -> None:
        """Build octree boxes, interaction lists, M2L groups, and transfers."""
        s = self.surface
        n_p, n_b, nb, side = s.n_panels, s.n_b, 1 << lev, ext / float(1 << lev)
        ijk = np.clip(
            np.floor((s.panel_centers - orig[None]) / side).astype(np.int32),
            0, nb - 1,
        )
        uk, inv = np.unique(
            (ijk[:, 0] * nb + ijk[:, 1]) * nb + ijk[:, 2], return_inverse=True
        )
        self.n_leaves, self.panel_to_leaf = int(uk.size), as_i32(inv)
        self.pt_to_leaf = as_i32(np.repeat(self.panel_to_leaf, n_b))
        ord_p = np.argsort(inv, kind="stable").astype(np.int32)
        lptr = np.zeros(self.n_leaves + 1, np.int32)
        np.cumsum(np.bincount(inv, minlength=self.n_leaves), out=lptr[1:])
        self._leaf_panel_ptr, self._leaf_panels = lptr, as_i32(ord_p)

        def _geom(
            uk_: np.ndarray, nb_: int, sd_: float, pts_l: list[np.ndarray]
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            ijk_ = np.column_stack(
                (uk_ // (nb_ * nb_), (uk_ // nb_) % nb_, uk_ % nb_)
            ).astype(np.int32)
            c_ = as_f64(orig[None] + (ijk_.astype(float) + 0.5) * sd_)
            r_ = np.array([
                float(np.max(np.linalg.norm(p - c_[b], axis=-1)))
                for b, p in enumerate(pts_l)
            ])
            return ijk_, c_, r_, float(max(float(np.max(r_)), 0.5 * sd_))

        cur_pts = [
            s.panel_nodes[ord_p[lptr[b] : lptr[b + 1]]].reshape(-1, 3)
            for b in range(self.n_leaves)
        ]
        cur_ijk, cur_c, cur_r, cur_rad = _geom(uk, nb, side, cur_pts)
        self.leaf_centers, self.leaf_box_radii, self.leaf_radius = (
            cur_c, cur_r, cur_rad
        )
        cur_s, lds = side, {}
        for lv in range(lev, 1, -1):
            lds[lv] = {
                "level": lv, "n_boxes": int(cur_ijk.shape[0]), "ijk": cur_ijk,
                "centers": as_f64(cur_c), "side": float(cur_s),
                "radius": float(cur_rad), "box_radii": as_f64(cur_r),
            }
            if lv > 2:
                pijk, pnb = cur_ijk // 2, 1 << (lv - 1)
                upk, pinv = np.unique(
                    (pijk[:, 0] * pnb + pijk[:, 1]) * pnb + pijk[:, 2],
                    return_inverse=True,
                )
                lds[lv]["parent_of"] = as_i32(pinv)
                octs = (cur_ijk[:, 0] & 1) * 4 + (cur_ijk[:, 1] & 1) * 2
                lds[lv]["octant_of"] = as_i32(octs + (cur_ijk[:, 2] & 1))
                cur_pts = [
                    np.vstack([cur_pts[int(c)] for c in np.flatnonzero(pinv == pb)])
                    for pb in range(int(upk.size))
                ]
                cur_s *= 2.0
                cur_ijk, cur_c, cur_r, cur_rad = _geom(upk, pnb, cur_s, cur_pts)
        coll: dict[int, set[int]] = {}
        for lv in range(2, lev + 1):
            ld = lds[lv]
            nc, cc, rc, rcl = (
                ld["n_boxes"], ld["centers"], ld["box_radii"], float(ld["radius"])
            )
            m2l_p, n_coll = [], {b: set() for b in range(nc)}
            if lv == 2:
                cands: list[Any] = [range(nc) for _ in range(nc)]
            else:
                ch_of: dict[int, list[int]] = {}
                for ci, pi in enumerate(ld["parent_of"]):
                    ch_of.setdefault(int(pi), []).append(ci)
                cands = [
                    [a for pa in coll[int(ld["parent_of"][b])]
                     for a in ch_of.get(pa, ())]
                    for b in range(nc)
                ]
            for b in range(nc):
                for a in cands[b]:
                    thr = self.sep_factor * (rcl + float(rc[a])) + 0.15 * rcl
                    if a != b and float(np.linalg.norm(cc[b] - cc[a])) >= thr:
                        m2l_p.append((b, a))
                    else:
                        n_coll[b].add(a)
            ld["m2l_pairs"], coll = m2l_p, n_coll
        for i in range(n_p):
            ns = sorted(
                int(pid) for bj in coll[int(self.panel_to_leaf[i])]
                for pid in ord_p[lptr[bj] : lptr[bj + 1]] if int(pid) != i
            )
            nlu = set(ns) | {i}
            self.near_panels.append(tuple(ns))
            self.far_panels.append(tuple(j for j in range(n_p) if j not in nlu))
        cmul = 2 if self.spec.is_complex else 1
        for lv in range(2, lev + 1):
            ld = lds[lv]
            ld["proj_r"], ld["proj_i"], ld["use_robin"] = self._build_check_proj(
                ld["radius"]
            )
            self._pack_m2l_groups(ld)
            ld["t_mats_r"] = ld["t_mats_i"] = None
            if self.cache_m2l and ld["n_groups"] > 0:
                self._precompute_m2l_mats(ld)
            if lv > 2:
                m2m, l2l = self._build_octant_transfers(
                    ld["side"], ld["radius"], lds[lv - 1]["radius"]
                )
                ld["m2m_ops"], ld["l2l_ops"] = m2m, l2l
                self.storage_floats += int(m2m.size + l2l.size) * cmul
            self.storage_floats += int(ld["proj_r"].size) * (
                2 if ld["use_robin"] else 1
            )
            self._levels_data.append(ld)

    def _build_check_proj(self, rad: float) -> tuple[np.ndarray, np.ndarray, int]:
        """Build exact orthogonal check-sphere projection ``(N_modes, N_chk)``."""
        uw, yt = self._chk_wts, self._y_chk_T
        if self.spec.family != "helmholtz":
            pr = as_f64(yt * uw[None])
            return pr, np.zeros_like(pr), 0
        from scipy import special as sp

        kr = self.spec.param * rad
        ur, df, pz = (1 if kr >= 2.0 else 0), 1.0, 1.0
        isc = np.empty(self.n_modes, np.complex128)
        for ell in range(self.order_fmm + 1):
            if ell > 0:
                df, pz = df * (2 * ell + 1), pz * kr
            scl = max(pz / df, 1e-300)
            im = (
                float(sp.spherical_jn(ell, kr, derivative=True)) / scl if ur else 0.0
            )
            isc[ell * ell : (ell + 1) ** 2] = 1.0 / complex(
                float(sp.spherical_jn(ell, kr)) / scl, im
            )
        pc = (isc[:, None] * yt) * uw[None]
        return as_f64(pc.real), as_f64(pc.imag), ur

    def _eval_reg_fast(self, pts: np.ndarray, radius: float) -> np.ndarray:
        """Evaluate regular local basis at ``pts`` using compiled backend."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is not None:
            out = np.empty((1, int(pts.shape[0]), self.n_modes))
            lib.eval_reg_basis_balls(
                self.order_fmm, self.spec.kernel_code, float(self.spec.param),
                np.zeros((1, 3)), np.array([float(radius)]),
                (pts[:, 0], pts[:, 1], pts[:, 2]), out, 1,
            )
            return out[0]
        return eval_bbq_regular_basis(
            pts, radius, self.order_fmm,
            family=self.spec.family, param=self.spec.param,
        )[0]

    def _build_octant_transfers(
        self, cside: float, crad: float, prad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the 8 exact octant M2M and L2L translation matrices."""
        up, uw, yt = self._chk_dirs, self._chk_wts, self._y_chk_T
        dt = np.complex128 if self.spec.is_complex else np.float64
        m2m = np.empty((8, self.n_modes, self.n_modes), dt)
        l2l = np.empty((8, self.n_modes, self.n_modes), dt)
        ro, yw = 2.6 * prad, yt * uw[None]
        fam, par = self.spec.family, self.spec.param
        opar = eval_bbq_outgoing_and_grad(
            ro * up, prad, self.order_fmm, family=fam, param=par
        )[0]
        m2mp = yw / np.sum(yw * opar.T, axis=1)[:, None]
        pr, pi, urob = self._build_check_proj(crad)
        l2lp: Any = (pr + 1j * pi) if self.spec.is_complex else pr
        hs = 0.5 * cside
        for oid in range(8):
            sh = np.array([hs if (oid & b) else -hs for b in (4, 2, 1)])
            och = eval_bbq_outgoing_and_grad(
                ro * up - sh[None], crad, self.order_fmm, family=fam, param=par
            )[0]
            m2m[oid] = (m2mp @ och).astype(dt, copy=False)
            rc_: Any = self._eval_reg_fast(sh[None] + crad * up, prad)
            if fam == "helmholtz" and urob:
                eps = 1e-6 * crad
                rp = self._eval_reg_fast(sh[None] + (crad + eps) * up, prad)
                rm = self._eval_reg_fast(sh[None] + (crad - eps) * up, prad)
                rc_ = rc_ + (1j / par) * ((rp - rm) / (2.0 * eps))
            l2l[oid] = (l2lp @ rc_).astype(dt, copy=False)
        return m2m, l2l

    def _pack_m2l_groups(self, ld: dict[str, Any]) -> None:
        """Group level List-2 pairs by unique integer translation offset."""
        nb, ijk, side = ld["n_boxes"], ld["ijk"], ld["side"]
        smap: dict[tuple[int, ...], int] = {}
        shs: list[tuple[float, float, float]] = []
        pt: list[list[tuple[int, int]]] = [[] for _ in range(nb)]
        for tb, sb in ld["m2l_pairs"]:
            key = tuple(int(ijk[tb, a] - ijk[sb, a]) for a in range(3))
            gid = smap.get(key)
            if gid is None:
                gid = smap[key] = len(shs)
                shs.append((key[0] * side, key[1] * side, key[2] * side))
            pt[tb].append((sb, gid))
        tptr, psrc, pgrp = np.zeros(nb + 1, np.int32), [], []
        for b, lst in enumerate(pt):
            psrc.extend(sb for sb, _ in lst)
            pgrp.extend(g for _, g in lst)
            tptr[b + 1] = len(psrc)
        ld["n_groups"] = len(shs)
        ld["group_shifts"] = as_f64(shs if shs else np.zeros((0, 3)))
        ld["tgt_ptr"], ld["pair_src"], ld["pair_grp"] = (
            tptr, as_i32(psrc), as_i32(pgrp)
        )

    def _precompute_m2l_mats(self, ld: dict[str, Any]) -> None:
        """Precompute compact ``(n_groups, n_modes, n_modes)`` M2L matrices."""
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is None or ld["n_groups"] <= 0:
            return
        is_h = self.spec.family == "helmholtz"
        tout = np.empty(
            (int(ld["n_groups"]), self.n_modes, self.n_modes),
            np.complex128 if is_h else np.float64,
        )
        proj = (ld["proj_r"] + 1j * ld["proj_i"]) if is_h else ld["proj_r"]
        if lib.octree_m2l_build_mats(
            self.order_fmm, self.spec.kernel_code, float(self.spec.param),
            float(ld["radius"]), self._chk_dirs, ld["group_shifts"], proj, tout,
            use_robin=int(ld["use_robin"]), n_threads=self.n_threads,
        ) != 0:
            raise MemoryError("Native M2L matrix allocation failed")
        ld["t_mats_r"] = as_f64(tout.real)
        ld["t_mats_i"] = as_f64(tout.imag) if is_h else None
        self.storage_floats += int(tout.size) * (2 if is_h else 1)

    def compute_leaf_locals(
        self, density: np.ndarray, *, n_threads: int = 0
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run ``P2M -> M2M -> M2L -> L2L`` and return ``(loc_re, loc_im)``."""
        is_c = self.spec.is_complex or bool(np.iscomplexobj(density))
        if not self.enabled:
            z = np.zeros((1, self.n_modes))
            return (z, np.zeros_like(z)) if is_c else (z, None)
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        sw = (density.reshape(self.surface.n_nodes) * self.surface.quad_weights)
        sw = sw.reshape(self.surface.n_panels, self.surface.n_b)
        lld = self._levels_data[-1]
        nl, dt = lld["n_boxes"], (np.complex128 if is_c else np.float64)
        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        mleaf = np.zeros((nl, self.n_modes), dt)
        if lib is not None:

            def _p2m(bs: Any, gs: Any, wa: np.ndarray, dst: np.ndarray) -> None:
                lib.octree_p2m(
                    self.order_fmm,
                    (self.spec.kernel_code, float(self.spec.param), bs, gs),
                    lld["centers"], float(lld["radius"]), self._leaf_panel_ptr,
                    self._leaf_panels, self._s_src6, wa, dst, nt,
                )

            if not is_c or self.spec.family == "helmholtz":
                _p2m(
                    bc if is_c else bc.real, gc if is_c else gc.real,
                    sw.astype(dt, copy=False), mleaf,
                )
            else:
                swr, swi, tmp = as_f64(sw.real), as_f64(sw.imag), np.zeros(
                    (nl, self.n_modes)
                )

                def _pr(bs: float, gs: float, wa: np.ndarray) -> np.ndarray:
                    tmp.fill(0.0)
                    _p2m(bs, gs, wa, tmp)
                    return tmp.copy()

                if abs(bc.real) > 0.0 or abs(gc.real) > 0.0:
                    mleaf += _pr(bc.real, gc.real, swr) + 1j * _pr(
                        bc.real, gc.real, swi
                    )
                if abs(bc.imag) > 0.0 or abs(gc.imag) > 0.0:
                    mleaf += -_pr(bc.imag, gc.imag, swi) + 1j * _pr(
                        bc.imag, gc.imag, swr
                    )
        else:
            self._p2m_numpy(lld, sw.astype(dt, copy=False), mleaf)
        mb: dict[int, np.ndarray] = {self.level: mleaf}
        for idx in range(len(self._levels_data) - 1, 0, -1):
            lc, lp = self._levels_data[idx], self._levels_data[idx - 1]
            mp = np.zeros((lp["n_boxes"], self.n_modes), dt)
            for oid in range(8):
                sel = np.flatnonzero(lc["octant_of"] == oid)
                if sel.size:
                    np.add.at(
                        mp, lc["parent_of"][sel],
                        mb[lc["level"]][sel] @ lc["m2m_ops"][oid].T,
                    )
            mb[lp["level"]] = mp
        lcur = np.zeros((self._levels_data[0]["n_boxes"], self.n_modes), dt)
        for idx, ld in enumerate(self._levels_data):
            if idx > 0:
                ln = np.zeros((ld["n_boxes"], self.n_modes), dt)
                for oid in range(8):
                    sel = np.flatnonzero(ld["octant_of"] == oid)
                    if sel.size:
                        ln[sel] = lcur[ld["parent_of"][sel]] @ ld["l2l_ops"][oid].T
                lcur = ln
            if ld["n_groups"] > 0:
                self._apply_level_m2l(ld, mb[ld["level"]], lcur, lib, nt)
        return (
            (as_f64(lcur.real), as_f64(lcur.imag)) if is_c else (as_f64(lcur), None)
        )

    def _apply_level_m2l(
        self, ld: dict[str, Any], mc: np.ndarray, lcur: np.ndarray, lib: Any, nt: int
    ) -> None:
        """Accumulate level M2L translations into ``lcur`` in place."""
        is_c, is_h = bool(np.iscomplexobj(lcur)), self.spec.family == "helmholtz"
        if lib is None:
            self._m2l_numpy(ld, mc, lcur)
            return
        if ld.get("t_mats_r") is not None:
            tp, ps, pg = (as_i32(ld[k]) for k in ("tgt_ptr", "pair_src", "pair_grp"))
            tr, ti = as_f64(ld["t_mats_r"]), ld.get("t_mats_i")
            nb, nm = ld["n_boxes"], self.n_modes
            if not is_c:
                _loopty_octree_m2l_apply_mats(
                    nb, nm, tp, ps, pg, tr, None, as_f64(mc), None,
                    as_f64(lcur), None, nt,
                )
            else:
                lr, li = as_f64(lcur.real), as_f64(lcur.imag)
                if is_h and ti is not None:
                    _loopty_octree_m2l_apply_mats(
                        nb, nm, tp, ps, pg, tr, as_f64(ti),
                        as_f64(mc.real), as_f64(mc.imag), lr, li, nt,
                    )
                else:
                    for mp, lp in ((as_f64(mc.real), lr), (as_f64(mc.imag), li)):
                        _loopty_octree_m2l_apply_mats(
                            nb, nm, tp, ps, pg, tr, None, mp, None, lp, None, nt
                        )
                lcur[:] = lr + 1j * li
            return
        proj = (ld["proj_r"] + 1j * ld["proj_i"]) if is_h else ld["proj_r"]

        def _cm(ma: np.ndarray, la: np.ndarray) -> None:
            if lib.octree_m2l_target_grouped(
                self.order_fmm, self.spec.kernel_code, float(self.spec.param),
                float(ld["radius"]), self._chk_dirs, ld["group_shifts"],
                ld["tgt_ptr"], ld["pair_src"], ld["pair_grp"], ma, proj, la,
                use_robin=int(ld["use_robin"]) if is_h else 0, n_threads=nt,
            ) != 0:
                raise MemoryError("Native grouped M2L allocation failed")

        if not is_c or is_h:
            _cm(mc, lcur)
        else:
            lr, li = as_f64(lcur.real), as_f64(lcur.imag)
            _cm(as_f64(mc.real), lr)
            _cm(as_f64(mc.imag), li)
            lcur[:] = lr + 1j * li

    def _p2m_numpy(
        self, lld: dict[str, Any], swp: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for real or complex octree P2M."""
        is_c = bool(np.iscomplexobj(out))
        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        bd: Any = bc if is_c else bc.real
        gs: Any = gc if is_c else gc.real
        rad, fam, par = float(lld["radius"]), self.spec.family, self.spec.param
        for b in range(lld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = self.surface.panel_nodes[pids].reshape(-1, 3) - lld["centers"][b]
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = swp[pids].reshape(-1)
            val, grd = eval_bbq_regular_basis(
                pts, rad, self.order_fmm, family=fam, param=par
            )
            acc = gs * (val.T @ w) if abs(gs) > 0 else np.zeros(
                self.n_modes, out.dtype
            )
            if abs(bd) > 0.0:
                if grd is None:
                    eps, dn = 1e-6 * rad, np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp = eval_bbq_regular_basis(
                            pts + sh, rad, self.order_fmm, family=fam, param=par
                        )[0]
                        vm = eval_bbq_regular_basis(
                            pts - sh, rad, self.order_fmm, family=fam, param=par
                        )[0]
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grd * nrm[:, None, :], axis=-1)
                acc = acc + bd * (dn.T @ w)
            out[b] = acc

    def _m2l_numpy(
        self, ld: dict[str, Any], mc: np.ndarray, lcur: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for grouped spherical-harmonic M2L."""
        rad, urob = float(ld["radius"]), bool(ld["use_robin"])
        is_c = bool(np.iscomplexobj(lcur))
        proj: Any = (ld["proj_r"] + 1j * ld["proj_i"]) if is_c else ld["proj_r"]
        phis = []
        for g in range(ld["n_groups"]):
            ov, og = eval_bbq_outgoing_and_grad(
                ld["group_shifts"][g][None] + rad * self._chk_dirs, rad,
                self.order_fmm, family=self.spec.family, param=self.spec.param,
            )
            if urob:
                ov = ov + (1j / self.spec.param) * np.sum(
                    og * self._chk_dirs[:, None, :], axis=-1
                )
            phis.append(ov)
        for b in range(ld["n_boxes"]):
            ps, pe = int(ld["tgt_ptr"][b]), int(ld["tgt_ptr"][b + 1])
            if ps < pe:
                acc = sum(
                    phis[int(ld["pair_grp"][k])] @ mc[int(ld["pair_src"][k])]
                    for k in range(ps, pe)
                )
                res = proj @ acc
                lcur[b] += res if is_c else np.real(res)
