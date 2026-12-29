# SPDX-License-Identifier: MIT
"""Compiled 3D octree FMM far-field evaluation for Fast BBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.bbq_fast_eval._backend import (
    _f64p,
    _get_bbq_fast_lib,
    _i32p,
    _loopty_octree_m2l_apply_mats_c128,
    _loopty_octree_m2l_apply_mats_f64,
)
from volumential.fmm.bbq_fast_eval._octree_setup import _CompiledOctreeFarFieldBase
from volumential.fmm.compressed_bbq import (
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
)


class _CompiledOctreeFarField(_CompiledOctreeFarFieldBase):
    """Compiled C99+OpenMP spherical-harmonic/Bessel 3D Octree FMM far field.

    Supports Laplace, Yukawa, and Helmholtz (with resonance-free Robin check-
    sphere projection) for fused ``beta*D + gamma*S`` surface layer potentials.
    Translates well-separated octree List-2+ boxes directly into leaf-box local
    expansions and then either directly into BBQ patch balls (``L2L-to-ball``)
    or directly onto target points.
    """

    def compute_leaf_locals(
        self,
        density: np.ndarray,
        *,
        n_threads: int = 0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Run compiled ``P2M -> M2M -> M2L -> L2L`` and return leaf locals.

        Returns ``(loc_re, loc_im)`` where ``loc_im`` is ``None`` for real
        Laplace/Yukawa operators with real density.
        """
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(density))
        if not self.enabled:
            zeros = np.zeros((1, self.n_modes), dtype=np.float64)
            return (zeros, np.zeros_like(zeros)) if is_cplx else (zeros, None)

        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        sw = density.reshape(self.surface.n_nodes) * self.surface.quad_weights
        leaf_ld = self._levels_data[-1]
        n_leaves = leaf_ld["n_boxes"]

        if not is_cplx:
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            mult_by_lv: dict[int, np.ndarray] = {}
            mult_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)
            if lib is not None:
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(complex(self.spec.beta_dl).real),
                    float(complex(self.spec.gamma_sl).real),
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(mult_leaf),
                    nt,
                )
            else:
                self._p2m_numpy_real(leaf_ld, sw_r, mult_leaf)
            mult_by_lv[self.level] = mult_leaf

            # Upward M2M pass
            for idx in range(len(self._levels_data) - 1, 0, -1):
                ld_c = self._levels_data[idx]
                ld_p = self._levels_data[idx - 1]
                mc = mult_by_lv[ld_c["level"]]
                mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=np.float64)
                par_of = ld_c["parent_of"]
                oct_of = ld_c["octant_of"]
                m2m_ops = ld_c["m2m_ops"]
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size == 0:
                        continue
                    shifted = mc[sel] @ m2m_ops[oct_id].T
                    np.add.at(mp, par_of[sel], shifted)
                mult_by_lv[ld_p["level"]] = mp

            # M2L + downward L2L pass
            loc_cur = np.zeros(
                (self._levels_data[0]["n_boxes"], self.n_modes), dtype=np.float64
            )
            for idx, ld in enumerate(self._levels_data):
                if idx > 0:
                    loc_next = np.zeros(
                        (ld["n_boxes"], self.n_modes), dtype=np.float64
                    )
                    par_of = ld["parent_of"]
                    oct_of = ld["octant_of"]
                    l2l_ops = ld["l2l_ops"]
                    for oct_id in range(8):
                        sel = np.flatnonzero(oct_of == oct_id)
                        if sel.size == 0:
                            continue
                        loc_next[sel] = loc_cur[par_of[sel]] @ l2l_ops[oct_id].T
                    loc_cur = loc_next
                if ld["n_groups"] > 0:
                    mc = mult_by_lv[ld["level"]]
                    if lib is not None and ld.get("t_mats_r") is not None:
                        _loopty_octree_m2l_apply_mats_f64(
                            ld["n_boxes"],
                            self.n_modes,
                            _i32p(ld["tgt_ptr"]),
                            _i32p(ld["pair_src"]),
                            _i32p(ld["pair_grp"]),
                            _f64p(ld["t_mats_r"]),
                            _f64p(mc),
                            _f64p(loc_cur),
                            nt,
                        )
                    elif lib is not None:
                        rc_m2l = lib.octree_m2l_target_grouped_f64(
                            ld["n_boxes"],
                            ld["n_groups"],
                            self._n_chk,
                            self.order_fmm,
                            self.spec.kernel_code,
                            float(self.spec.param),
                            float(ld["radius"]),
                            _f64p(self._chk_dirs),
                            _f64p(ld["group_shifts"]),
                            _i32p(ld["tgt_ptr"]),
                            _i32p(ld["pair_src"]),
                            _i32p(ld["pair_grp"]),
                            _f64p(mc),
                            _f64p(ld["proj_r"]),
                            _f64p(loc_cur),
                            nt,
                        )
                        if rc_m2l != 0:
                            raise MemoryError("Native grouped M2L allocation failed")
                    else:
                        self._m2l_numpy(ld, mc, None, loc_cur, None)
            return loc_cur, None

        # Complex path (Helmholtz or complex CFIE / complex density)
        sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
        sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
        sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
        beta_c = complex(self.spec.beta_dl)
        gamma_c = complex(self.spec.gamma_sl)
        mult_r_lv: dict[int, np.ndarray] = {}
        mult_i_lv: dict[int, np.ndarray] = {}
        mr_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)
        mi_leaf = np.zeros((n_leaves, self.n_modes), dtype=np.float64)

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_p2m_sh_c128(
                n_leaves,
                self.surface.n_b,
                self.order_fmm,
                float(self.spec.param),
                float(beta_c.real),
                float(beta_c.imag),
                float(gamma_c.real),
                float(gamma_c.imag),
                _f64p(leaf_ld["centers"]),
                float(leaf_ld["radius"]),
                _i32p(self._leaf_panel_ptr),
                _i32p(self._leaf_panels),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(self._snx),
                _f64p(self._sny),
                _f64p(self._snz),
                _f64p(sw_r),
                _f64p(sw_i),
                _f64p(mr_leaf),
                _f64p(mi_leaf),
                nt,
            )
        elif lib is not None:
            # Real kernel (Laplace/Yukawa) applied to complex density/coeffs
            # Split into real/imag P2M calls using real kernel
            b_r, b_i = float(beta_c.real), float(beta_c.imag)
            g_r, g_i = float(gamma_c.real), float(gamma_c.imag)
            # Re((b_r + i b_i)(w_r + i w_i)) = b_r w_r - b_i w_i, etc.
            if abs(b_r) > 0.0 or abs(g_r) > 0.0:
                tmp = np.zeros_like(mr_leaf)
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_r,
                    g_r,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(tmp),
                    nt,
                )
                mr_leaf += tmp
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_r,
                    g_r,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_i),
                    _f64p(tmp),
                    nt,
                )
                mi_leaf += tmp
            if abs(b_i) > 0.0 or abs(g_i) > 0.0:
                tmp = np.zeros_like(mr_leaf)
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_i,
                    g_i,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_i),
                    _f64p(tmp),
                    nt,
                )
                mr_leaf -= tmp
                lib.octree_p2m_sh_f64(
                    n_leaves,
                    self.surface.n_b,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_i,
                    g_i,
                    _f64p(leaf_ld["centers"]),
                    float(leaf_ld["radius"]),
                    _i32p(self._leaf_panel_ptr),
                    _i32p(self._leaf_panels),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(self._snx),
                    _f64p(self._sny),
                    _f64p(self._snz),
                    _f64p(sw_r),
                    _f64p(tmp),
                    nt,
                )
                mi_leaf += tmp
        else:
            self._p2m_numpy_complex(leaf_ld, sw_c, mr_leaf, mi_leaf)

        mult_r_lv[self.level] = mr_leaf
        mult_i_lv[self.level] = mi_leaf

        # Upward M2M pass
        for idx in range(len(self._levels_data) - 1, 0, -1):
            ld_c = self._levels_data[idx]
            ld_p = self._levels_data[idx - 1]
            mc = mult_r_lv[ld_c["level"]] + 1j * mult_i_lv[ld_c["level"]]
            mp = np.zeros((ld_p["n_boxes"], self.n_modes), dtype=np.complex128)
            par_of = ld_c["parent_of"]
            oct_of = ld_c["octant_of"]
            m2m_ops = ld_c["m2m_ops"]
            for oct_id in range(8):
                sel = np.flatnonzero(oct_of == oct_id)
                if sel.size == 0:
                    continue
                shifted = mc[sel] @ m2m_ops[oct_id].T
                np.add.at(mp, par_of[sel], shifted)
            mult_r_lv[ld_p["level"]] = np.ascontiguousarray(
                mp.real, dtype=np.float64
            )
            mult_i_lv[ld_p["level"]] = np.ascontiguousarray(
                mp.imag, dtype=np.float64
            )

        # M2L + downward L2L pass
        loc_r = np.zeros(
            (self._levels_data[0]["n_boxes"], self.n_modes), dtype=np.float64
        )
        loc_i = np.zeros_like(loc_r)
        for idx, ld in enumerate(self._levels_data):
            if idx > 0:
                lc = loc_r + 1j * loc_i
                ln = np.zeros((ld["n_boxes"], self.n_modes), dtype=np.complex128)
                par_of = ld["parent_of"]
                oct_of = ld["octant_of"]
                l2l_ops = ld["l2l_ops"]
                for oct_id in range(8):
                    sel = np.flatnonzero(oct_of == oct_id)
                    if sel.size == 0:
                        continue
                    ln[sel] = lc[par_of[sel]] @ l2l_ops[oct_id].T
                loc_r = np.ascontiguousarray(ln.real, dtype=np.float64)
                loc_i = np.ascontiguousarray(ln.imag, dtype=np.float64)
            if ld["n_groups"] > 0:
                mr = mult_r_lv[ld["level"]]
                mi = mult_i_lv[ld["level"]]
                if (
                    lib is not None
                    and self.spec.family == "helmholtz"
                    and ld.get("t_mats_r") is not None
                    and ld.get("t_mats_i") is not None
                ):
                    _loopty_octree_m2l_apply_mats_c128(
                        ld["n_boxes"],
                        self.n_modes,
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(ld["t_mats_r"]),
                        _f64p(ld["t_mats_i"]),
                        _f64p(mr),
                        _f64p(mi),
                        _f64p(loc_r),
                        _f64p(loc_i),
                        nt,
                    )
                elif lib is not None and self.spec.family == "helmholtz":
                    rc_m2l = lib.octree_m2l_target_grouped_c128(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        float(self.spec.param),
                        float(ld["radius"]),
                        int(ld["use_robin"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mr),
                        _f64p(mi),
                        _f64p(ld["proj_r"]),
                        _f64p(ld["proj_i"]),
                        _f64p(loc_r),
                        _f64p(loc_i),
                        nt,
                    )
                    if rc_m2l != 0:
                        raise MemoryError("Native complex M2L allocation failed")
                elif lib is not None:
                    rc_r = lib.octree_m2l_target_grouped_f64(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(ld["radius"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mr),
                        _f64p(ld["proj_r"]),
                        _f64p(loc_r),
                        nt,
                    )
                    rc_i = lib.octree_m2l_target_grouped_f64(
                        ld["n_boxes"],
                        ld["n_groups"],
                        self._n_chk,
                        self.order_fmm,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(ld["radius"]),
                        _f64p(self._chk_dirs),
                        _f64p(ld["group_shifts"]),
                        _i32p(ld["tgt_ptr"]),
                        _i32p(ld["pair_src"]),
                        _i32p(ld["pair_grp"]),
                        _f64p(mi),
                        _f64p(ld["proj_r"]),
                        _f64p(loc_i),
                        nt,
                    )
                    if rc_r != 0 or rc_i != 0:
                        raise MemoryError("Native grouped M2L allocation failed")
                else:
                    self._m2l_numpy(ld, mr, mi, loc_r, loc_i)
        return loc_r, loc_i

    def _p2m_numpy_real(
        self, leaf_ld: dict[str, Any], sw: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for real octree P2M."""
        b_dl = float(complex(self.spec.beta_dl).real)
        g_sl = float(complex(self.spec.gamma_sl).real)
        rad = float(leaf_ld["radius"])
        sw_p = sw.reshape(self.surface.n_panels, self.surface.n_b)
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.float64)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps = 1e-6 * rad
                    dn = np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp, _ = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        vm, _ = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out[b] = acc

    def _p2m_numpy_complex(
        self,
        leaf_ld: dict[str, Any],
        sw_c: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
    ) -> None:
        """Pure-NumPy fallback for complex octree P2M."""
        b_dl = complex(self.spec.beta_dl)
        g_sl = complex(self.spec.gamma_sl)
        rad = float(leaf_ld["radius"])
        sw_p = sw_c.reshape(self.surface.n_panels, self.surface.n_b)
        for b in range(leaf_ld["n_boxes"]):
            ps, pe = int(self._leaf_panel_ptr[b]), int(self._leaf_panel_ptr[b + 1])
            if ps >= pe:
                continue
            pids = self._leaf_panels[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - leaf_ld["centers"][b]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            val, grad = eval_bbq_regular_basis(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.complex128)
            if abs(g_sl) > 0.0:
                acc += g_sl * (val.T @ w)
            if abs(b_dl) > 0.0:
                if grad is None:
                    eps = 1e-6 * rad
                    dn = np.zeros_like(val)
                    for ax in range(3):
                        sh = np.zeros_like(pts)
                        sh[:, ax] = eps
                        vp, _ = eval_bbq_regular_basis(
                            pts + sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        vm, _ = eval_bbq_regular_basis(
                            pts - sh,
                            rad,
                            self.order_fmm,
                            family=self.spec.family,
                            param=self.spec.param,
                        )
                        dn += nrm[:, ax : ax + 1] * ((vp - vm) / (2.0 * eps))
                else:
                    dn = np.sum(grad * nrm[:, None, :], axis=-1)
                acc += b_dl * (dn.T @ w)
            out_r[b] = acc.real
            out_i[b] = acc.imag

    def _m2l_numpy(
        self,
        ld: dict[str, Any],
        mr: np.ndarray,
        mi: np.ndarray | None,
        loc_r: np.ndarray,
        loc_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for grouped spherical-harmonic M2L."""
        rad = float(ld["radius"])
        use_rob = bool(ld["use_robin"])
        is_c = mi is not None and loc_i is not None
        mc: Any = (mr + 1j * mi) if (mi is not None and loc_i is not None) else mr
        proj: Any = (ld["proj_r"] + 1j * ld["proj_i"]) if is_c else ld["proj_r"]
        phi_list: list[np.ndarray] = []
        for g in range(ld["n_groups"]):
            pts = ld["group_shifts"][g][None, :] + rad * self._chk_dirs
            ov, og = eval_bbq_outgoing_and_grad(
                pts,
                rad,
                self.order_fmm,
                family=self.spec.family,
                param=self.spec.param,
            )
            if use_rob:
                dn = np.sum(og * self._chk_dirs[:, None, :], axis=-1)
                phi_list.append(ov + (1j / self.spec.param) * dn)
            else:
                phi_list.append(ov)
        for b in range(ld["n_boxes"]):
            ps, pe = int(ld["tgt_ptr"][b]), int(ld["tgt_ptr"][b + 1])
            if ps >= pe:
                continue
            v_chk = np.zeros(
                self._n_chk, dtype=np.complex128 if is_c else np.float64
            )
            for k in range(ps, pe):
                v_chk += (
                    phi_list[int(ld["pair_grp"][k])] @ mc[int(ld["pair_src"][k])]
                )
            res = proj @ v_chk
            if is_c and loc_i is not None:
                loc_r[b] += res.real
                loc_i[b] += res.imag
            else:
                loc_r[b] += np.real(res)

    def translate_leaf_locals_to_balls(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        *,
        ball_to_box: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        order_ball: int,
        ball_loc_r: np.ndarray,
        ball_loc_i: np.ndarray | None,
        n_threads: int = 0,
    ) -> None:
        """Translate leaf-box local expansions directly into BBQ ball locals."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_balls = int(ball_centers.shape[0])
        y_ball_t = self._y_chk_T[: (order_ball + 1) * (order_ball + 1)]
        y_ball_t = np.ascontiguousarray(y_ball_t, dtype=np.float64)

        if leaf_loc_i is None or ball_loc_i is None:
            if lib is not None:
                lib.octree_l2l_to_ball_f64(
                    n_balls,
                    self._n_chk,
                    self.order_fmm,
                    order_ball,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    _i32p(ball_to_box),
                    _f64p(self.leaf_centers),
                    _f64p(ball_centers),
                    _f64p(ball_radii),
                    _f64p(self._chk_dirs),
                    _f64p(self._chk_wts),
                    _f64p(y_ball_t),
                    _f64p(leaf_loc_r),
                    _f64p(ball_loc_r),
                    nt,
                )
            else:
                for b in range(n_balls):
                    box = int(ball_to_box[b])
                    pts = (
                        ball_centers[b][None, :]
                        + ball_radii[b] * self._chk_dirs
                        - self.leaf_centers[box][None, :]
                    )
                    rv, _ = eval_bbq_regular_basis(
                        pts,
                        self.leaf_radius,
                        self.order_fmm,
                        family=self.spec.family,
                        param=self.spec.param,
                    )
                    v_chk = rv @ leaf_loc_r[box]
                    ball_loc_r[b] += y_ball_t @ (self._chk_wts * v_chk)
            return

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_l2l_to_ball_c128(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_r),
                _f64p(leaf_loc_i),
                _f64p(ball_loc_r),
                _f64p(ball_loc_i),
                nt,
            )
        elif lib is not None:
            lib.octree_l2l_to_ball_f64(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_r),
                _f64p(ball_loc_r),
                nt,
            )
            lib.octree_l2l_to_ball_f64(
                n_balls,
                self._n_chk,
                self.order_fmm,
                order_ball,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(ball_to_box),
                _f64p(self.leaf_centers),
                _f64p(ball_centers),
                _f64p(ball_radii),
                _f64p(self._chk_dirs),
                _f64p(self._chk_wts),
                _f64p(y_ball_t),
                _f64p(leaf_loc_i),
                _f64p(ball_loc_i),
                nt,
            )
        else:
            from scipy import special as sp

            for b in range(n_balls):
                box = int(ball_to_box[b])
                pts = (
                    ball_centers[b][None, :]
                    + ball_radii[b] * self._chk_dirs
                    - self.leaf_centers[box][None, :]
                )
                rv, _ = eval_bbq_regular_basis(
                    pts,
                    self.leaf_radius,
                    self.order_fmm,
                    family=self.spec.family,
                    param=self.spec.param,
                )
                v_chk = rv @ (leaf_loc_r[box] + 1j * leaf_loc_i[box])
                proj_v = y_ball_t @ (self._chk_wts * v_chk)
                if self.spec.family == "helmholtz":
                    kr = self.spec.param * ball_radii[b]
                    df, pz = 1.0, 1.0
                    for ell in range(order_ball + 1):
                        if ell > 0:
                            df *= 2 * ell + 1
                            pz *= kr
                        sc_b = max(pz / df, 1e-300)
                        jl = float(sp.spherical_jn(ell, kr))
                        proj_v[ell * ell : (ell + 1) * (ell + 1)] /= jl / sc_b
                ball_loc_r[b] += proj_v.real
                ball_loc_i[b] += proj_v.imag

    def evaluate_leaf_locals_at_nodes(
        self,
        leaf_loc_r: np.ndarray,
        leaf_loc_i: np.ndarray | None,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        n_threads: int = 0,
    ) -> None:
        """Evaluate leaf-box local expansions directly at all surface nodes."""
        if not self.enabled:
            return
        nt = self.n_threads if n_threads == 0 else int(n_threads)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        n_pts = self.surface.n_nodes
        if leaf_loc_i is None or out_i is None:
            if lib is not None:
                lib.octree_leaf_l2p_pts_f64(
                    n_pts,
                    self.order_fmm,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(self.leaf_radius),
                    _i32p(self.pt_to_leaf),
                    _f64p(self.leaf_centers),
                    _f64p(self._sx),
                    _f64p(self._sy),
                    _f64p(self._sz),
                    _f64p(leaf_loc_r),
                    _f64p(out_r),
                    nt,
                )
            else:
                for b in range(self.n_leaves):
                    sel = np.flatnonzero(self.pt_to_leaf == b)
                    if sel.size == 0:
                        continue
                    pts = self.surface.nodes[sel] - self.leaf_centers[b][None, :]
                    rv, _ = eval_bbq_regular_basis(
                        pts,
                        self.leaf_radius,
                        self.order_fmm,
                        family=self.spec.family,
                        param=self.spec.param,
                    )
                    out_r[sel] += rv @ leaf_loc_r[b]
            return

        if lib is not None and self.spec.family == "helmholtz":
            lib.octree_leaf_l2p_pts_c128(
                n_pts,
                self.order_fmm,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_r),
                _f64p(leaf_loc_i),
                _f64p(out_r),
                _f64p(out_i),
                nt,
            )
        elif lib is not None:
            lib.octree_leaf_l2p_pts_f64(
                n_pts,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_r),
                _f64p(out_r),
                nt,
            )
            lib.octree_leaf_l2p_pts_f64(
                n_pts,
                self.order_fmm,
                self.spec.kernel_code,
                float(self.spec.param),
                float(self.leaf_radius),
                _i32p(self.pt_to_leaf),
                _f64p(self.leaf_centers),
                _f64p(self._sx),
                _f64p(self._sy),
                _f64p(self._sz),
                _f64p(leaf_loc_i),
                _f64p(out_i),
                nt,
            )
        else:
            for b in range(self.n_leaves):
                sel = np.flatnonzero(self.pt_to_leaf == b)
                if sel.size == 0:
                    continue
                pts = self.surface.nodes[sel] - self.leaf_centers[b][None, :]
                rv, _ = eval_bbq_regular_basis(
                    pts,
                    self.leaf_radius,
                    self.order_fmm,
                    family=self.spec.family,
                    param=self.spec.param,
                )
                res = rv @ (leaf_loc_r[b] + 1j * leaf_loc_i[b])
                out_r[sel] += res.real
                out_i[sel] += res.imag
