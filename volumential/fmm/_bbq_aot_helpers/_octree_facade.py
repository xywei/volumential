# SPDX-License-Identifier: MIT
"""Octree FMM (P2M, M2L, L2L-to-ball, leaf-L2P) facade methods for Fast BBQ."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._bbq_aot_helpers._bundle import (
    _as_f64,
    _as_i32,
    _out_scale_ell,
    _pack_c128,
    _reg_scale_ell,
    _thread_scope,
)


class _OctreeFacadeMixin:
    """Mixin implementing octree P2M, M2L, L2L, and L2P dispatch methods."""

    bundle: Any
    _sh_fac: np.ndarray
    _sh_f1: np.ndarray
    _sh_c1: np.ndarray
    _sh_c2: np.ndarray

    def _run_octree_p2m(
        self,
        stage: str,
        n_boxes: int,
        n_b: int,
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
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex octree P2M."""
        nb, nb_p, ord_i = int(n_boxes), int(n_b), int(order)
        if nb <= 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        bp = _as_i32(box_panels).ravel()
        if bp.size == 0 or nb_p <= 0:
            mult_out.reshape(nb, n_modes).fill(0.0)
            return
        sx2 = _as_f64(sx).reshape(-1, nb_p)
        reg_sc = _reg_scale_ell(ord_i, int(kernel_code), param, box_radius)
        with _thread_scope(n_threads):
            self.bundle[stage](
                order=ord_i,
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                need_g=1 if (beta_dl != 0.0) else 0,
                box_centers=_as_f64(box_centers).reshape(nb, 3),
                box_radius=float(box_radius),
                reg_sc=reg_sc,
                box_panel_ptr=_as_i32(box_panel_ptr).reshape(nb + 1),
                box_panels=bp,
                sx=sx2,
                sy=_as_f64(sy).reshape(sx2.shape),
                sz=_as_f64(sz).reshape(sx2.shape),
                snx=_as_f64(snx).reshape(sx2.shape),
                sny=_as_f64(sny).reshape(sx2.shape),
                snz=_as_f64(snz).reshape(sx2.shape),
                sw=sw.reshape(sx2.shape),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                mult_out=mult_out.reshape(nb, n_modes),
            )

    def octree_p2m_sh_f64(
        self,
        n_boxes: int,
        n_b: int,
        order: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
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
        n_threads: int,
    ) -> None:
        """Form real octree box multipole expansions."""
        self._run_octree_p2m(
            "octree_p2m_sh_f64",
            n_boxes,
            n_b,
            order,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            box_centers,
            box_radius,
            box_panel_ptr,
            box_panels,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            _as_f64(sw),
            mult_out,
            n_threads,
        )

    def octree_p2m_sh_c128(
        self,
        n_boxes: int,
        n_b: int,
        order: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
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
        sw_r: np.ndarray,
        sw_i: np.ndarray,
        mult_r: np.ndarray,
        mult_i: np.ndarray,
        n_threads: int,
    ) -> None:
        """Form complex Helmholtz octree box multipole expansions."""
        nb, ord_i = int(n_boxes), int(order)
        if nb <= 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        mult_c = np.empty((nb, n_modes), dtype=np.complex128)
        self._run_octree_p2m(
            "octree_p2m_sh_c128",
            nb,
            n_b,
            ord_i,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            box_centers,
            box_radius,
            box_panel_ptr,
            box_panels,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            _pack_c128(sw_r, sw_i),
            mult_c,
            n_threads,
        )
        mult_r.reshape(nb, n_modes)[:] = mult_c.real
        mult_i.reshape(nb, n_modes)[:] = mult_c.imag

    def _run_m2l_target_grouped(
        self,
        suffix: str,
        n_tgt_boxes: int,
        n_groups: int,
        n_chk: int,
        order: int,
        kernel_code: int,
        param: float,
        box_radius: float,
        use_robin: int,
        chk_dirs: np.ndarray,
        group_shifts: np.ndarray,
        tgt_ptr: np.ndarray,
        pair_src: np.ndarray,
        pair_grp: np.ndarray,
        mult_in: np.ndarray,
        proj_mat: np.ndarray,
        loc_out: np.ndarray,
        n_threads: int,
    ) -> int:
        """Shared dispatcher for real and complex target-grouped M2L."""
        ntb, ng, nc, ord_i = (
            int(n_tgt_boxes),
            int(n_groups),
            int(n_chk),
            int(order),
        )
        psrc = _as_i32(pair_src).ravel()
        if ntb <= 0 or ng <= 0 or nc <= 0 or psrc.size == 0:
            return 0
        n_modes = (ord_i + 1) * (ord_i + 1)
        out_sc = _out_scale_ell(ord_i, int(kernel_code), param, box_radius)
        phi_all = np.empty((ng, nc, n_modes), dtype=loc_out.dtype)
        with _thread_scope(n_threads):
            self.bundle[f"octree_m2l_eval_phi_{suffix}"](
                order=ord_i,
                kernel_code=int(kernel_code),
                param=float(param),
                box_radius=float(box_radius),
                use_robin=int(use_robin),
                out_sc=out_sc,
                chk_dirs=_as_f64(chk_dirs).reshape(nc, 3),
                group_shifts=_as_f64(group_shifts).reshape(ng, 3),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                phi_all=phi_all,
            )
            self.bundle[f"octree_m2l_apply_phi_{suffix}"](
                tgt_ptr=_as_i32(tgt_ptr).reshape(ntb + 1),
                pair_src=psrc,
                pair_grp=_as_i32(pair_grp).reshape(psrc.shape),
                phi_all=phi_all,
                mult_in=mult_in.reshape(-1, n_modes),
                proj_mat=proj_mat.reshape(n_modes, nc),
                loc_out=loc_out.reshape(ntb, n_modes),
            )
        return 0

    def octree_m2l_target_grouped_f64(
        self,
        n_tgt_boxes: int,
        n_groups: int,
        n_chk: int,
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
        n_threads: int,
    ) -> int:
        """Apply real target-grouped octree M2L translations."""
        return self._run_m2l_target_grouped(
            "f64",
            n_tgt_boxes,
            n_groups,
            n_chk,
            order,
            kernel_code,
            param,
            box_radius,
            0,
            chk_dirs,
            group_shifts,
            tgt_ptr,
            pair_src,
            pair_grp,
            _as_f64(mult_in),
            _as_f64(proj_mat),
            loc_out,
            n_threads,
        )

    def octree_m2l_target_grouped_c128(
        self,
        n_tgt_boxes: int,
        n_groups: int,
        n_chk: int,
        order: int,
        param: float,
        box_radius: float,
        use_robin: int,
        chk_dirs: np.ndarray,
        group_shifts: np.ndarray,
        tgt_ptr: np.ndarray,
        pair_src: np.ndarray,
        pair_grp: np.ndarray,
        mult_r: np.ndarray,
        mult_i: np.ndarray,
        proj_r: np.ndarray,
        proj_i: np.ndarray,
        loc_r: np.ndarray,
        loc_i: np.ndarray,
        n_threads: int,
    ) -> int:
        """Apply complex Helmholtz target-grouped octree M2L translations."""
        ntb, ord_i = int(n_tgt_boxes), int(order)
        if ntb <= 0 or int(n_groups) <= 0 or int(n_chk) <= 0:
            return 0
        n_modes = (ord_i + 1) * (ord_i + 1)
        loc_c = _pack_c128(loc_r, loc_i).reshape(ntb, n_modes)
        rc = self._run_m2l_target_grouped(
            "c128",
            ntb,
            n_groups,
            n_chk,
            ord_i,
            2,
            param,
            box_radius,
            use_robin,
            chk_dirs,
            group_shifts,
            tgt_ptr,
            pair_src,
            pair_grp,
            _pack_c128(mult_r, mult_i),
            _pack_c128(proj_r, proj_i),
            loc_c,
            n_threads,
        )
        loc_r.reshape(ntb, n_modes)[:] = loc_c.real
        loc_i.reshape(ntb, n_modes)[:] = loc_c.imag
        return rc

    def octree_m2l_build_mats_f64(
        self,
        n_groups: int,
        n_chk: int,
        order: int,
        kernel_code: int,
        param: float,
        box_radius: float,
        chk_dirs: np.ndarray,
        group_shifts: np.ndarray,
        proj_mat: np.ndarray,
        t_mats_out: np.ndarray,
        n_threads: int,
    ) -> int:
        """Build precomputed real M2L translation matrices ``T = P @ Phi``."""
        ng, nc, ord_i = int(n_groups), int(n_chk), int(order)
        if ng <= 0 or nc <= 0:
            return 0
        n_modes = (ord_i + 1) * (ord_i + 1)
        out_sc = _out_scale_ell(ord_i, int(kernel_code), param, box_radius)
        chk_d = _as_f64(chk_dirs).reshape(nc, 3)
        shifts = _as_f64(group_shifts).reshape(ng, 3)
        proj = _as_f64(proj_mat).reshape(n_modes, nc)
        t_out = t_mats_out.reshape(ng, n_modes, n_modes)
        chunk = max(1, min(ng, (16 * 1024 * 1024) // max(1, nc * n_modes * 8)))
        with _thread_scope(n_threads):
            for g0 in range(0, ng, chunk):
                g1 = min(ng, g0 + chunk)
                phi = np.empty((g1 - g0, nc, n_modes), dtype=np.float64)
                self.bundle["octree_m2l_eval_phi_f64"](
                    order=ord_i,
                    kernel_code=int(kernel_code),
                    param=float(param),
                    box_radius=float(box_radius),
                    use_robin=0,
                    out_sc=out_sc,
                    chk_dirs=chk_d,
                    group_shifts=np.ascontiguousarray(shifts[g0:g1]),
                    sh_fac=self._sh_fac,
                    sh_f1=self._sh_f1,
                    sh_c1=self._sh_c1,
                    sh_c2=self._sh_c2,
                    phi_all=phi,
                )
                np.matmul(proj[None, :, :], phi, out=t_out[g0:g1])
        return 0

    def octree_m2l_build_mats_c128(
        self,
        n_groups: int,
        n_chk: int,
        order: int,
        param: float,
        box_radius: float,
        use_robin: int,
        chk_dirs: np.ndarray,
        group_shifts: np.ndarray,
        proj_r: np.ndarray,
        proj_i: np.ndarray,
        t_re_out: np.ndarray,
        t_im_out: np.ndarray,
        n_threads: int,
    ) -> int:
        """Build precomputed complex Helmholtz M2L matrices ``T = P @ Phi``."""
        ng, nc, ord_i = int(n_groups), int(n_chk), int(order)
        if ng <= 0 or nc <= 0:
            return 0
        n_modes = (ord_i + 1) * (ord_i + 1)
        out_sc = _out_scale_ell(ord_i, 2, param, box_radius)
        chk_d = _as_f64(chk_dirs).reshape(nc, 3)
        shifts = _as_f64(group_shifts).reshape(ng, 3)
        proj_c = _pack_c128(proj_r, proj_i).reshape(n_modes, nc)
        tr_out = t_re_out.reshape(ng, n_modes, n_modes)
        ti_out = t_im_out.reshape(ng, n_modes, n_modes)
        chunk = max(1, min(ng, (16 * 1024 * 1024) // max(1, nc * n_modes * 16)))
        with _thread_scope(n_threads):
            for g0 in range(0, ng, chunk):
                g1 = min(ng, g0 + chunk)
                phi = np.empty((g1 - g0, nc, n_modes), dtype=np.complex128)
                self.bundle["octree_m2l_eval_phi_c128"](
                    order=ord_i,
                    kernel_code=2,
                    param=float(param),
                    box_radius=float(box_radius),
                    use_robin=int(use_robin),
                    out_sc=out_sc,
                    chk_dirs=chk_d,
                    group_shifts=np.ascontiguousarray(shifts[g0:g1]),
                    sh_fac=self._sh_fac,
                    sh_f1=self._sh_f1,
                    sh_c1=self._sh_c1,
                    sh_c2=self._sh_c2,
                    phi_all=phi,
                )
                prod = proj_c[None, :, :] @ phi
                tr_out[g0:g1] = prod.real
                ti_out[g0:g1] = prod.imag
        return 0

    def _run_l2l_to_ball(
        self,
        stage: str,
        n_balls: int,
        n_chk: int,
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
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex L2L-to-ball shifts."""
        nb, nc = int(n_balls), int(n_chk)
        ofmm, oball = int(order_fmm), int(order_ball)
        if nb <= 0 or nc <= 0:
            return
        nm_fmm = (ofmm + 1) * (ofmm + 1)
        nm_ball = (oball + 1) * (oball + 1)
        box_sc = _reg_scale_ell(ofmm, int(kernel_code), param, box_radius)
        b_ctrs = _as_f64(box_centers).reshape(-1, 3)
        with _thread_scope(n_threads):
            self.bundle[stage](
                order_fmm=ofmm,
                order_ball=oball,
                kernel_code=int(kernel_code),
                param=float(param),
                box_radius=float(box_radius),
                box_sc=box_sc,
                ball_to_box=_as_i32(ball_to_box).reshape(nb),
                box_centers=b_ctrs,
                ball_centers=_as_f64(ball_centers).reshape(nb, 3),
                ball_radii=_as_f64(ball_radii).reshape(nb),
                chk_dirs=_as_f64(chk_dirs).reshape(nc, 3),
                chk_wts=_as_f64(chk_wts).reshape(nc),
                y_chk_mat=_as_f64(y_chk_mat).reshape(nm_ball, nc),
                box_loc=box_loc.reshape(b_ctrs.shape[0], nm_fmm),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                ball_loc=ball_loc.reshape(nb, nm_ball),
            )

    def octree_l2l_to_ball_f64(
        self,
        n_balls: int,
        n_chk: int,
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
        n_threads: int,
    ) -> None:
        """Shift real octree box local expansions to target BBQ balls."""
        self._run_l2l_to_ball(
            "octree_l2l_to_ball_f64",
            n_balls,
            n_chk,
            order_fmm,
            order_ball,
            kernel_code,
            param,
            box_radius,
            ball_to_box,
            box_centers,
            ball_centers,
            ball_radii,
            chk_dirs,
            chk_wts,
            y_chk_mat,
            _as_f64(box_loc),
            ball_loc,
            n_threads,
        )

    def octree_l2l_to_ball_c128(
        self,
        n_balls: int,
        n_chk: int,
        order_fmm: int,
        order_ball: int,
        param: float,
        box_radius: float,
        ball_to_box: np.ndarray,
        box_centers: np.ndarray,
        ball_centers: np.ndarray,
        ball_radii: np.ndarray,
        chk_dirs: np.ndarray,
        chk_wts: np.ndarray,
        y_chk_mat: np.ndarray,
        box_loc_r: np.ndarray,
        box_loc_i: np.ndarray,
        ball_loc_r: np.ndarray,
        ball_loc_i: np.ndarray,
        n_threads: int,
    ) -> None:
        """Shift complex Helmholtz octree local expansions to target balls."""
        nb, oball = int(n_balls), int(order_ball)
        if nb <= 0 or int(n_chk) <= 0:
            return
        nm_ball = (oball + 1) * (oball + 1)
        ball_c = _pack_c128(ball_loc_r, ball_loc_i).reshape(nb, nm_ball)
        self._run_l2l_to_ball(
            "octree_l2l_to_ball_c128",
            nb,
            n_chk,
            order_fmm,
            oball,
            2,
            param,
            box_radius,
            ball_to_box,
            box_centers,
            ball_centers,
            ball_radii,
            chk_dirs,
            chk_wts,
            y_chk_mat,
            _pack_c128(box_loc_r, box_loc_i),
            ball_c,
            n_threads,
        )
        ball_loc_r.reshape(nb, nm_ball)[:] = ball_c.real
        ball_loc_i.reshape(nb, nm_ball)[:] = ball_c.imag

    def _run_leaf_l2p(
        self,
        stage: str,
        n_pts: int,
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
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex leaf L2P evaluation."""
        np_i, ofmm = int(n_pts), int(order_fmm)
        if np_i <= 0:
            return
        n_modes = (ofmm + 1) * (ofmm + 1)
        box_sc = _reg_scale_ell(ofmm, int(kernel_code), param, box_radius)
        b_ctrs = _as_f64(box_centers).reshape(-1, 3)
        with _thread_scope(n_threads):
            self.bundle[stage](
                order_fmm=ofmm,
                kernel_code=int(kernel_code),
                param=float(param),
                box_radius=float(box_radius),
                box_sc=box_sc,
                pt_to_box=_as_i32(pt_to_box).reshape(np_i),
                box_centers=b_ctrs,
                px=_as_f64(px).reshape(np_i),
                py=_as_f64(py).reshape(np_i),
                pz=_as_f64(pz).reshape(np_i),
                box_loc=box_loc.reshape(b_ctrs.shape[0], n_modes),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                out=out.reshape(np_i),
            )

    def octree_leaf_l2p_pts_f64(
        self,
        n_pts: int,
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
        n_threads: int,
    ) -> None:
        """Evaluate real octree leaf local expansions at target points."""
        self._run_leaf_l2p(
            "octree_leaf_l2p_pts_f64",
            n_pts,
            order_fmm,
            kernel_code,
            param,
            box_radius,
            pt_to_box,
            box_centers,
            px,
            py,
            pz,
            _as_f64(box_loc),
            out,
            n_threads,
        )

    def octree_leaf_l2p_pts_c128(
        self,
        n_pts: int,
        order_fmm: int,
        param: float,
        box_radius: float,
        pt_to_box: np.ndarray,
        box_centers: np.ndarray,
        px: np.ndarray,
        py: np.ndarray,
        pz: np.ndarray,
        box_loc_r: np.ndarray,
        box_loc_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate complex Helmholtz octree leaf local expansions at points."""
        np_i = int(n_pts)
        if np_i <= 0:
            return
        out_c = _pack_c128(out_r, out_i).reshape(np_i)
        self._run_leaf_l2p(
            "octree_leaf_l2p_pts_c128",
            np_i,
            order_fmm,
            2,
            param,
            box_radius,
            pt_to_box,
            box_centers,
            px,
            py,
            pz,
            _pack_c128(box_loc_r, box_loc_i),
            out_c,
            n_threads,
        )
        out_r.reshape(np_i)[:] = out_c.real
        out_i.reshape(np_i)[:] = out_c.imag

