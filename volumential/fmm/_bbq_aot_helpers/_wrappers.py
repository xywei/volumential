# SPDX-License-Identifier: MIT
"""Unified dtype-polymorphic Loopty ``StageBundle`` facade for Fast BBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._bbq_aot_helpers._bundle import (
    _as_f64,
    _as_i32,
    _as_i64,
    _as_rc,
    _lagrange_tables,
    _out_scale_ell,
    _reg_scale_ell,
    _thread_scope,
)
from volumential.fmm._bbq_aot_helpers._quad_kernels import MAX_Q
from volumential.fmm._bbq_aot_helpers._sh_primitives import build_sh_tables


def _sfx(is_c: bool) -> str:
    """Return stage dtype suffix ``'c128'`` or ``'f64'``."""
    return "c128" if is_c else "f64"


_DUMMY_V_IN: dict[bool, np.ndarray] = {
    False: np.zeros((1, 1), dtype=np.float64),
    True: np.zeros((1, 1), dtype=np.complex128),
}
_DUMMY_V_OUT: dict[bool, np.ndarray] = {
    False: np.zeros((1, 1), dtype=np.float64),
    True: np.zeros((1, 1), dtype=np.complex128),
}
_DUMMY_BLK: dict[bool, np.ndarray] = {
    False: np.zeros((1, 1, 1), dtype=np.float64),
    True: np.zeros((1, 1, 1), dtype=np.complex128),
}


def _sc(val: float | complex, is_c: bool) -> float | complex:
    """Cast a scalar coefficient to ``complex`` or ``float``."""
    return complex(val) if is_c else float(complex(val).real)


def _kc(kernel_code: int, is_c: bool) -> int:
    """Normalize kernel code for complex Helmholtz stages."""
    return 2 if is_c else int(kernel_code)


def _src_args(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    snx: np.ndarray,
    sny: np.ndarray,
    snz: np.ndarray,
    sw: np.ndarray,
    is_c: bool,
    *,
    sw_real: bool = False,
) -> tuple[np.ndarray, ...]:
    """Pack reshaped contiguous 2D panel-node source arrays positionally."""
    sx2 = _as_f64(sx)
    sh = sx2.shape
    return (
        sx2,
        _as_f64(sy).reshape(sh),
        _as_f64(sz).reshape(sh),
        _as_f64(snx).reshape(sh),
        _as_f64(sny).reshape(sh),
        _as_f64(snz).reshape(sh),
        (_as_f64(sw) if sw_real else _as_rc(sw, is_c)).reshape(sh),
    )


def _layer_args(
    kernel_code: int,
    param: float,
    beta_dl: float | complex,
    gamma_sl: float | complex,
    is_c: bool,
    *,
    need_g_only: bool = False,
) -> tuple[Any, ...]:
    """Pack common PDE/layer scalar arguments positionally."""
    base = (
        _kc(kernel_code, is_c),
        float(param),
        _sc(beta_dl, is_c),
        _sc(gamma_sl, is_c),
    )
    if need_g_only:
        return (*base, 1 if abs(complex(beta_dl)) > 0.0 else 0)
    return (
        *base,
        1 if abs(complex(beta_dl)) > 0.0 else 0,
        1 if abs(complex(gamma_sl)) > 0.0 else 0,
    )


class BBQAOTHelpers:
    """Unified dtype-polymorphic Loopty ``StageBundle`` facade for Fast BBQ."""

    def __init__(self, bundle: Any, *, openmp: bool) -> None:
        self.bundle = self.sh = self.quad = bundle
        self.openmp = bool(openmp)
        self._sh_t = build_sh_tables()

    def _run(self, stage: str, n_threads: int, *args: Any) -> None:
        """Execute one compiled bundle stage within ``_thread_scope``."""
        with _thread_scope(n_threads):
            self.bundle[stage](*args)

    def eval_reg_basis_balls(
        self,
        order: int,
        kernel_code: int,
        param: float,
        centers: np.ndarray,
        radii: np.ndarray,
        pts_x: np.ndarray,
        pts_y: np.ndarray,
        pts_z: np.ndarray,
        reg_mats: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Evaluate regular ball basis matrices for all balls."""
        c2, ord_i = _as_f64(centers).reshape(-1, 3), int(order)
        nb = c2.shape[0]
        if nb <= 0:
            return
        px = _as_f64(pts_x).reshape(nb, -1)
        mb = px.shape[1]
        if mb <= 0:
            return
        self._run(
            "eval_reg_basis_balls_f64",
            n_threads,
            ord_i,
            int(kernel_code),
            float(param),
            c2,
            _as_f64(radii).reshape(nb),
            px,
            _as_f64(pts_y).reshape(nb, mb),
            _as_f64(pts_z).reshape(nb, mb),
            *self._sh_t,
            reg_mats.reshape(nb, mb, (ord_i + 1) ** 2),
        )

    def eval_outgoing_pts(
        self,
        order: int,
        kernel_code: int,
        param: float,
        radius: float,
        dx: np.ndarray,
        dy: np.ndarray,
        dz: np.ndarray,
        out_mat: np.ndarray,
    ) -> None:
        """Evaluate real or complex outgoing basis at target offset points."""
        dx1, ord_i = _as_f64(dx).ravel(), int(order)
        np_i = dx1.size
        if np_i <= 0:
            return
        is_c = bool(np.iscomplexobj(out_mat))
        kc = _kc(kernel_code, is_c)
        self.bundle[f"eval_outgoing_pts_{_sfx(is_c)}"](
            ord_i,
            kc,
            float(param),
            float(radius),
            _out_scale_ell(ord_i, kc, param, radius),
            dx1,
            _as_f64(dy).reshape(np_i),
            _as_f64(dz).reshape(np_i),
            *self._sh_t,
            out_mat.reshape(np_i, (ord_i + 1) ** 2),
        )

    def p2l_surface(
        self,
        order: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        centers: np.ndarray,
        radii: np.ndarray,
        p2l_row_ptr: np.ndarray,
        p2l_src_panel: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        snx: np.ndarray,
        sny: np.ndarray,
        snz: np.ndarray,
        sw: np.ndarray,
        loc_coeffs: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Accumulate surface P2L local expansions for all balls."""
        c2, src_p, ord_i = (
            _as_f64(centers).reshape(-1, 3),
            _as_i32(p2l_src_panel).ravel(),
            int(order),
        )
        nb = c2.shape[0]
        if nb <= 0 or src_p.size == 0:
            return
        is_c, sx2 = bool(np.iscomplexobj(loc_coeffs)), _as_f64(sx)
        if sx2.ndim == 1:
            sx2 = sx2.reshape(-1, sx2.size // max(1, int(np.max(src_p)) + 1))
        self._run(
            f"p2l_surface_{_sfx(is_c)}",
            n_threads,
            ord_i,
            *_layer_args(
                kernel_code, param, beta_dl, gamma_sl, is_c, need_g_only=True
            ),
            c2,
            _as_f64(radii).reshape(nb),
            _as_i32(p2l_row_ptr).reshape(nb + 1),
            src_p,
            *_src_args(sx2, sy, sz, snx, sny, snz, sw, is_c),
            *self._sh_t,
            loc_coeffs.reshape(nb, (ord_i + 1) ** 2),
        )

    def octree_p2m(
        self,
        order: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        box_centers: np.ndarray,
        box_radius: float,
        box_panel_ptr: np.ndarray,
        box_panels: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        snx: np.ndarray,
        sny: np.ndarray,
        snz: np.ndarray,
        sw: np.ndarray,
        mult_out: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Form real or complex octree box multipole expansions."""
        bc, ord_i = _as_f64(box_centers).reshape(-1, 3), int(order)
        nb, nm = bc.shape[0], (ord_i + 1) ** 2
        if nb <= 0:
            return
        bp = _as_i32(box_panels).ravel()
        if bp.size == 0:
            mult_out.reshape(nb, nm).fill(0.0)
            return
        is_c = bool(np.iscomplexobj(mult_out))
        kc = _kc(kernel_code, is_c)
        self._run(
            f"octree_p2m_sh_{_sfx(is_c)}",
            n_threads,
            ord_i,
            *_layer_args(
                kernel_code, param, beta_dl, gamma_sl, is_c, need_g_only=True
            ),
            bc,
            float(box_radius),
            _reg_scale_ell(ord_i, kc, param, box_radius),
            _as_i32(box_panel_ptr).reshape(nb + 1),
            bp,
            *_src_args(sx, sy, sz, snx, sny, snz, sw, is_c),
            *self._sh_t,
            mult_out.reshape(nb, nm),
        )

    def octree_m2l_target_grouped(
        self,
        order: int,
        kernel_code: int,
        param: float,
        box_radius: float,
        chk_dirs: np.ndarray,
        group_shifts: np.ndarray,
        tgt_ptr: np.ndarray,
        pair_src: np.ndarray,
        pair_grp: np.ndarray,
        mult_in: np.ndarray,
        proj_mat: np.ndarray,
        loc_out: np.ndarray,
        *,
        use_robin: int = 0,
        n_threads: int = 0,
    ) -> int:
        """Apply real or complex target-grouped octree M2L translations."""
        psrc, cd = _as_i32(pair_src).ravel(), _as_f64(chk_dirs).reshape(-1, 3)
        gs, tp = _as_f64(group_shifts).reshape(-1, 3), _as_i32(tgt_ptr).ravel()
        ntb, ng, nc, ord_i = tp.size - 1, gs.shape[0], cd.shape[0], int(order)
        if ntb <= 0 or ng <= 0 or nc <= 0 or psrc.size == 0:
            return 0
        is_c = bool(np.iscomplexobj(loc_out))
        sfx, kc, nm = _sfx(is_c), _kc(kernel_code, is_c), (ord_i + 1) ** 2
        phi_all = np.empty((ng, nc, nm), dtype=loc_out.dtype)
        with _thread_scope(n_threads):
            self.bundle[f"octree_m2l_eval_phi_{sfx}"](
                ord_i,
                kc,
                float(param),
                float(box_radius),
                int(use_robin) if is_c else 0,
                _out_scale_ell(ord_i, kc, param, box_radius),
                cd,
                gs,
                *self._sh_t,
                phi_all,
            )
            self.bundle[f"octree_m2l_apply_phi_{sfx}"](
                tp,
                psrc,
                _as_i32(pair_grp).reshape(psrc.shape),
                phi_all,
                _as_rc(mult_in, is_c).reshape(-1, nm),
                _as_rc(proj_mat, is_c).reshape(nm, nc),
                loc_out.reshape(ntb, nm),
            )
        return 0

    def octree_m2l_build_mats(
        self,
        order: int,
        kernel_code: int,
        param: float,
        box_radius: float,
        chk_dirs: np.ndarray,
        group_shifts: np.ndarray,
        proj_mat: np.ndarray,
        t_mats_out: np.ndarray,
        *,
        use_robin: int = 0,
        n_threads: int = 0,
    ) -> int:
        """Build precomputed real or complex M2L matrices ``T = P @ Phi``."""
        cd, gs = (
            _as_f64(chk_dirs).reshape(-1, 3),
            _as_f64(group_shifts).reshape(-1, 3),
        )
        ng, nc, ord_i = gs.shape[0], cd.shape[0], int(order)
        if ng <= 0 or nc <= 0:
            return 0
        is_c = bool(np.iscomplexobj(t_mats_out))
        kc, nm = _kc(kernel_code, is_c), (ord_i + 1) ** 2
        out_sc = _out_scale_ell(ord_i, kc, param, box_radius)
        proj, t_out = (
            _as_rc(proj_mat, is_c).reshape(nm, nc),
            t_mats_out.reshape(ng, nm, nm),
        )
        chunk = max(
            1, min(ng, (16 * 1024 * 1024) // max(1, nc * nm * (16 if is_c else 8)))
        )
        with _thread_scope(n_threads):
            for g0 in range(0, ng, chunk):
                g1 = min(ng, g0 + chunk)
                phi = np.empty((g1 - g0, nc, nm), dtype=t_out.dtype)
                self.bundle[f"octree_m2l_eval_phi_{_sfx(is_c)}"](
                    ord_i,
                    kc,
                    float(param),
                    float(box_radius),
                    int(use_robin) if is_c else 0,
                    out_sc,
                    cd,
                    np.ascontiguousarray(gs[g0:g1]),
                    *self._sh_t,
                    phi,
                )
                np.matmul(proj[None, :, :], phi, out=t_out[g0:g1])
        return 0

    def octree_l2l_to_ball(
        self,
        order_fmm: int,
        order_ball: int,
        kernel_code: int,
        param: float,
        box_radius: float,
        ball_to_box: np.ndarray,
        box_centers: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        chk_dirs: np.ndarray,
        chk_wts: np.ndarray,
        y_chk_mat: np.ndarray,
        box_loc: np.ndarray,
        ball_loc: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Translate octree leaf local expansions to surface ball centers."""
        b_ctrs, bl_ctrs = (
            _as_f64(box_centers).reshape(-1, 3),
            _as_f64(ball_centers).reshape(-1, 3),
        )
        cd = _as_f64(chk_dirs).reshape(-1, 3)
        nb, nc, ofmm, oball = (
            bl_ctrs.shape[0],
            cd.shape[0],
            int(order_fmm),
            int(order_ball),
        )
        if nb <= 0 or nc <= 0:
            return
        is_c = bool(np.iscomplexobj(ball_loc))
        kc, nm_f, nm_b = _kc(kernel_code, is_c), (ofmm + 1) ** 2, (oball + 1) ** 2
        self._run(
            f"octree_l2l_to_ball_{_sfx(is_c)}",
            n_threads,
            ofmm,
            oball,
            kc,
            float(param),
            float(box_radius),
            _reg_scale_ell(ofmm, kc, param, box_radius),
            _as_i32(ball_to_box).reshape(nb),
            b_ctrs,
            bl_ctrs,
            _as_f64(ball_radii).reshape(nb),
            cd,
            _as_f64(chk_wts).reshape(nc),
            _as_f64(y_chk_mat).reshape(nm_b, nc),
            _as_rc(box_loc, is_c).reshape(b_ctrs.shape[0], nm_f),
            *self._sh_t,
            ball_loc.reshape(nb, nm_b),
        )

    def octree_leaf_l2p(
        self,
        order_fmm: int,
        kernel_code: int,
        param: float,
        box_radius: float,
        pt_to_box: np.ndarray,
        box_centers: np.ndarray,
        px: np.ndarray,
        py: np.ndarray,
        pz: np.ndarray,
        box_loc: np.ndarray,
        out: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Evaluate octree leaf local expansions at target points."""
        px1, ofmm = _as_f64(px).ravel(), int(order_fmm)
        np_i = px1.size
        if np_i <= 0:
            return
        is_c = bool(np.iscomplexobj(out))
        kc, b_ctrs = _kc(kernel_code, is_c), _as_f64(box_centers).reshape(-1, 3)
        self._run(
            f"octree_leaf_l2p_pts_{_sfx(is_c)}",
            n_threads,
            ofmm,
            kc,
            float(param),
            float(box_radius),
            _reg_scale_ell(ofmm, kc, param, box_radius),
            _as_i32(pt_to_box).reshape(np_i),
            b_ctrs,
            px1,
            _as_f64(py).reshape(np_i),
            _as_f64(pz).reshape(np_i),
            _as_rc(box_loc, is_c).reshape(b_ctrs.shape[0], (ofmm + 1) ** 2),
            *self._sh_t,
            out.reshape(np_i),
        )

    def build_p2l_transfers(
        self,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        pair_tgt: np.ndarray,
        pair_src: np.ndarray,
        pair_order: np.ndarray,
        pair_t_off: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        snx: np.ndarray,
        sny: np.ndarray,
        snz: np.ndarray,
        sw: np.ndarray,
        t_data: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Assemble factored per-pair P2L transfer matrices."""
        pt = _as_i32(pair_tgt).ravel()
        np_i = pt.size
        if np_i <= 0 or t_data.size == 0:
            return
        is_c, b_ctrs = (
            bool(np.iscomplexobj(t_data)),
            _as_f64(ball_centers).reshape(-1, 3),
        )
        self._run(
            f"build_p2l_transfers_{_sfx(is_c)}",
            n_threads,
            *_layer_args(
                kernel_code, param, beta_dl, gamma_sl, is_c, need_g_only=True
            ),
            pt,
            _as_i32(pair_src).reshape(np_i),
            _as_i32(pair_order).reshape(np_i),
            _as_i64(pair_t_off).reshape(np_i),
            b_ctrs,
            _as_f64(ball_radii).reshape(b_ctrs.shape[0]),
            *_src_args(sx, sy, sz, snx, sny, snz, sw, is_c, sw_real=True),
            *self._sh_t,
            t_data.ravel(),
        )

    def target_specific_addthm(
        self,
        order: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        cx_arr: np.ndarray,
        cy_arr: np.ndarray,
        cz_arr: np.ndarray,
        pan_ptr: np.ndarray,
        pan_idx: np.ndarray,
        sx: np.ndarray,
        sy: np.ndarray,
        sz: np.ndarray,
        snx: np.ndarray,
        sny: np.ndarray,
        snz: np.ndarray,
        sw: np.ndarray,
        out: np.ndarray,
        kernel_eval_count: np.ndarray | None = None,
        n_threads: int = 0,
    ) -> None:
        """Evaluate real or complex ``O(p)`` addition-theorem BBQ."""
        tx1, pidx = _as_f64(tx).ravel(), _as_i32(pan_idx).ravel()
        nt = tx1.size
        if nt <= 0 or pidx.size == 0:
            return
        is_c, pptr, sx2 = (
            bool(np.iscomplexobj(out)),
            _as_i32(pan_ptr).reshape(nt + 1),
            _as_f64(sx),
        )
        self._run(
            f"target_specific_addthm_{_sfx(is_c)}",
            n_threads,
            int(order),
            *_layer_args(kernel_code, param, beta_dl, gamma_sl, is_c),
            tx1,
            _as_f64(ty).reshape(nt),
            _as_f64(tz).reshape(nt),
            _as_f64(cx_arr).reshape(nt),
            _as_f64(cy_arr).reshape(nt),
            _as_f64(cz_arr).reshape(nt),
            pptr,
            pidx,
            *_src_args(sx2, sy, sz, snx, sny, snz, sw, is_c),
            out.reshape(nt),
        )
        if kernel_eval_count is not None:
            kernel_eval_count[0] += (
                int(np.sum(np.maximum(pptr[1:] - pptr[:-1], 0))) * sx2.shape[1]
            )

    def closest_point_pairs(
        self,
        q: int,
        n_iter: int,
        gl_x: np.ndarray,
        bary_w: np.ndarray,
        pair_tgt: np.ndarray,
        pair_src: np.ndarray,
        panel_nodes: np.ndarray,
        u_out: np.ndarray,
        v_out: np.ndarray,
        dist_out: np.ndarray,
        delta_out: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Compute closest points and relative distances for panel pairs."""
        pt = _as_i32(pair_tgt).ravel()
        np_i, qi = pt.size, int(q)
        if np_i <= 0 or qi <= 0:
            return
        n_b = qi * qi
        gx_p, bw_p, d_p = _lagrange_tables(qi, gl_x, bary_w)
        self._run(
            "closest_point_pairs_f64",
            n_threads,
            qi,
            int(n_iter),
            gx_p,
            bw_p,
            d_p,
            pt,
            _as_i32(pair_src).reshape(np_i),
            _as_f64(panel_nodes).reshape(-1, n_b, 3),
            u_out.reshape(np_i, n_b),
            v_out.reshape(np_i, n_b),
            dist_out.reshape(np_i, n_b),
            delta_out.reshape(np_i, n_b),
        )

    def _self_args(
        self,
        q: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        is_c: bool,
        tbl: Any,
        pn: np.ndarray,
    ) -> tuple[Any, ...]:
        """Pack shared positional arguments for polar-triangle self quadrature."""
        nt_i = int(tbl.n_tris)
        return (
            q,
            *_layer_args(kernel_code, param, beta_dl, gamma_sl, is_c),
            _as_i32(tbl.tri_tgt_node).reshape(nt_i),
            _as_i32(tbl.tri_is_u_perp).reshape(nt_i),
            _as_i32(tbl.tri_n_rad).reshape(nt_i),
            _as_i32(tbl.tri_n_psi).reshape(nt_i),
            _as_i64(tbl.tri_lp_off).reshape(nt_i),
            _as_i64(tbl.tri_lpar_off).reshape(nt_i),
            _as_i64(tbl.tri_w_off).reshape(nt_i),
            _as_f64(tbl.all_l_perp).ravel(),
            _as_f64(tbl.all_d_perp).ravel(),
            _as_f64(tbl.all_l_par).ravel(),
            _as_f64(tbl.all_d_par).ravel(),
            _as_f64(tbl.all_w_tri).ravel(),
            pn,
        )

    def self_apply(
        self,
        q: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        self_table: Any,
        panel_nodes: np.ndarray,
        density: np.ndarray,
        out: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Apply real or complex polar-triangle self-interaction quadrature."""
        qi = int(q)
        n_b = qi * qi
        pn = _as_f64(panel_nodes).reshape(-1, n_b, 3)
        np_i = pn.shape[0]
        if np_i <= 0 or qi <= 0 or int(self_table.n_tris) <= 0:
            return
        is_c = bool(np.iscomplexobj(out))
        self._run(
            f"self_apply_{_sfx(is_c)}",
            n_threads,
            *self._self_args(
                qi, kernel_code, param, beta_dl, gamma_sl, is_c, self_table, pn
            ),
            _as_rc(density, is_c).reshape(np_i, n_b),
            out.reshape(np_i, n_b),
            _DUMMY_BLK[is_c],
        )

    def build_self_blocks(
        self,
        q: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        self_table: Any,
        panel_nodes: np.ndarray,
        self_blocks: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Assemble real or complex dense polar-triangle self blocks."""
        qi = int(q)
        n_b = qi * qi
        pn = _as_f64(panel_nodes).reshape(-1, n_b, 3)
        np_i = pn.shape[0]
        if np_i <= 0 or qi <= 0 or int(self_table.n_tris) <= 0:
            return
        is_c = bool(np.iscomplexobj(self_blocks))
        self._run(
            f"build_self_blocks_{_sfx(is_c)}",
            n_threads,
            *self._self_args(
                qi, kernel_code, param, beta_dl, gamma_sl, is_c, self_table, pn
            ),
            _DUMMY_V_IN[is_c],
            _DUMMY_V_OUT[is_c],
            self_blocks.reshape(np_i, n_b, n_b),
        )

    def touching_sinh_apply(
        self,
        q: int,
        n_sinh: int,
        sinh_pw: float,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        gl_x: np.ndarray,
        bary_w: np.ndarray,
        gl_n: np.ndarray,
        gw_n: np.ndarray,
        task_ptr: np.ndarray,
        task_tgt_local: np.ndarray,
        task_src_panel: np.ndarray,
        task_u0: np.ndarray,
        task_v0: np.ndarray,
        task_delta: np.ndarray,
        panel_nodes: np.ndarray,
        density: np.ndarray,
        out: np.ndarray,
        keval_count_out: np.ndarray | None = None,
        n_threads: int = 0,
    ) -> None:
        """Apply real or complex separable sinh-graded touching quadrature."""
        qi, tl = int(q), _as_i32(task_tgt_local).ravel()
        pn = _as_f64(panel_nodes).reshape(-1, qi * qi, 3)
        np_i = pn.shape[0]
        if np_i <= 0 or qi <= 0 or tl.size == 0:
            return
        is_c, n_b = bool(np.iscomplexobj(out)), qi * qi
        gx_p, bw_p, d_p = _lagrange_tables(qi, gl_x, bary_w)
        gln, kevals_p = _as_f64(gl_n).ravel(), np.zeros(np_i, dtype=np.int64)
        self._run(
            f"touching_sinh_apply_{_sfx(is_c)}",
            n_threads,
            qi,
            int(n_sinh),
            float(sinh_pw),
            *_layer_args(kernel_code, param, beta_dl, gamma_sl, is_c),
            gx_p,
            bw_p,
            d_p,
            gln,
            _as_f64(gw_n).reshape(gln.shape),
            _as_i32(task_ptr).reshape(np_i + 1),
            tl,
            _as_i32(task_src_panel).reshape(tl.shape),
            _as_f64(task_u0).reshape(tl.shape),
            _as_f64(task_v0).reshape(tl.shape),
            _as_f64(task_delta).reshape(tl.shape),
            pn,
            _as_rc(density, is_c).reshape(np_i, n_b),
            out.reshape(np_i, n_b),
            kevals_p,
        )
        if keval_count_out is not None:
            keval_count_out[0] += int(np.sum(kevals_p))

    def build_pair_blocks(
        self,
        q: int,
        q_mid: int,
        n_sinh: int,
        sinh_pw: float,
        delta_sinh_cut: float,
        delta_mid_cut: float,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        gl_x: np.ndarray,
        bary_w: np.ndarray,
        gl_n: np.ndarray,
        gw_n: np.ndarray,
        pair_tgt: np.ndarray,
        pair_src: np.ndarray,
        pair_u0: np.ndarray,
        pair_v0: np.ndarray,
        pair_delta: np.ndarray,
        panel_nodes: np.ndarray,
        panel_normals: np.ndarray,
        panel_weights: np.ndarray,
        mid_nodes: np.ndarray,
        mid_normals: np.ndarray,
        mid_weights: np.ndarray,
        mid_l1d: np.ndarray,
        blocks_out: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Assemble real or complex 3-regime near-pair interaction blocks."""
        pt = _as_i32(pair_tgt).ravel()
        np_i, qi, qm = pt.size, int(q), int(q_mid)
        if np_i <= 0 or qi <= 0:
            return
        is_c, n_b, m_mid = bool(np.iscomplexobj(blocks_out)), qi * qi, qm * qm
        gx_p, bw_p, d_p = _lagrange_tables(qi, gl_x, bary_w)
        gln, pn = _as_f64(gl_n).ravel(), _as_f64(panel_nodes).reshape(-1, n_b, 3)
        n_pan = pn.shape[0]
        ml_pad = np.zeros((qm, MAX_Q), dtype=np.float64)
        ml_pad[:, :qi] = _as_f64(mid_l1d).reshape(qm, qi)
        self._run(
            f"build_pair_blocks_{_sfx(is_c)}",
            n_threads,
            qi,
            qm,
            int(n_sinh),
            float(sinh_pw),
            float(delta_sinh_cut),
            float(delta_mid_cut),
            *_layer_args(kernel_code, param, beta_dl, gamma_sl, is_c),
            gx_p,
            bw_p,
            d_p,
            gln,
            _as_f64(gw_n).reshape(gln.shape),
            pt,
            _as_i32(pair_src).reshape(np_i),
            _as_f64(pair_u0).reshape(np_i, n_b),
            _as_f64(pair_v0).reshape(np_i, n_b),
            _as_f64(pair_delta).reshape(np_i, n_b),
            pn,
            _as_f64(panel_normals).reshape(n_pan, n_b, 3),
            _as_f64(panel_weights).reshape(n_pan, n_b),
            _as_f64(mid_nodes).reshape(n_pan, m_mid, 3),
            _as_f64(mid_normals).reshape(n_pan, m_mid, 3),
            _as_f64(mid_weights).reshape(n_pan, m_mid),
            ml_pad,
            blocks_out.reshape(np_i, n_b, n_b),
        )

    def rrqr_compress_blocks(
        self,
        max_k: int,
        tol: float,
        do_compress: np.ndarray,
        ref_norms: np.ndarray,
        blocks: np.ndarray,
        out_ranks: np.ndarray,
        out_u: np.ndarray,
        out_v: np.ndarray,
        n_threads: int = 0,
    ) -> None:
        """Compress real or complex near-pair blocks via column-pivoted RRQR."""
        is_c = bool(np.iscomplexobj(blocks))
        blks = _as_rc(blocks, is_c)
        nb_i, n_bi, mk = blks.shape[0], blks.shape[1], int(max_k)
        if nb_i <= 0:
            return
        if mk <= 0 or n_bi <= 0:
            out_ranks.reshape(nb_i).fill(-1)
            return
        uv_stride = n_bi * mk
        self._run(
            f"rrqr_compress_blocks_{_sfx(is_c)}",
            n_threads,
            float(tol),
            _as_i32(do_compress).reshape(nb_i),
            _as_f64(ref_norms).reshape(nb_i),
            blks.reshape(nb_i, n_bi, n_bi),
            out_ranks.reshape(nb_i),
            out_u.reshape(nb_i, uv_stride),
            out_v.reshape(nb_i, uv_stride),
            mk,
        )
