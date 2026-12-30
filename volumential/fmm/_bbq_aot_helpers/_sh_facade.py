# SPDX-License-Identifier: MIT
"""Spherical-harmonic, octree FMM, and addition-theorem facade methods."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._bbq_aot_helpers._bundle import (
    _as_f64,
    _as_i32,
    _as_i64,
    _out_scale_ell,
    _pack_c128,
    _thread_scope,
)


class _SHFacadeMixin:
    """Mixin implementing SH, octree FMM, QBX, and addthm dispatch methods."""

    bundle: Any
    _sh_fac: np.ndarray
    _sh_f1: np.ndarray
    _sh_c1: np.ndarray
    _sh_c2: np.ndarray

    def bbq_init_tables(self) -> None:
        """No-op retained for compatibility; tables are immutable arrays."""

    def bbq_eval_reg_basis_balls_f64(
        self,
        n_balls: int,
        m_b: int,
        order: int,
        kernel_code: int,
        param: float,
        centers: np.ndarray,
        radii: np.ndarray,
        pts_x: np.ndarray,
        pts_y: np.ndarray,
        pts_z: np.ndarray,
        reg_mats: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate regular ball basis matrices for all balls."""
        nb, mb, ord_i = int(n_balls), int(m_b), int(order)
        if nb <= 0 or mb <= 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        with _thread_scope(n_threads):
            self.bundle["eval_reg_basis_balls_f64"](
                order=ord_i,
                kernel_code=int(kernel_code),
                param=float(param),
                centers=_as_f64(centers).reshape(nb, 3),
                radii=_as_f64(radii).reshape(nb),
                pts_x=_as_f64(pts_x).reshape(nb, mb),
                pts_y=_as_f64(pts_y).reshape(nb, mb),
                pts_z=_as_f64(pts_z).reshape(nb, mb),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                reg_mats=reg_mats.reshape(nb, mb, n_modes),
            )

    def _run_eval_outgoing_pts(
        self,
        stage: str,
        n_pts: int,
        order: int,
        kernel_code: int,
        param: float,
        radius: float,
        dx_arr: np.ndarray,
        dy_arr: np.ndarray,
        dz_arr: np.ndarray,
        out_mat: np.ndarray,
    ) -> None:
        """Shared dispatcher for real and complex outgoing-point evaluation."""
        np_i, ord_i = int(n_pts), int(order)
        if np_i <= 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        out_sc = _out_scale_ell(ord_i, int(kernel_code), param, radius)
        self.bundle[stage](
            order=ord_i,
            kernel_code=int(kernel_code),
            param=float(param),
            radius=float(radius),
            out_sc=out_sc,
            dx_arr=_as_f64(dx_arr).reshape(np_i),
            dy_arr=_as_f64(dy_arr).reshape(np_i),
            dz_arr=_as_f64(dz_arr).reshape(np_i),
            sh_fac=self._sh_fac,
            sh_f1=self._sh_f1,
            sh_c1=self._sh_c1,
            sh_c2=self._sh_c2,
            out_mat=out_mat.reshape(np_i, n_modes),
        )

    def bbq_eval_outgoing_pts_f64(
        self,
        n_pts: int,
        order: int,
        kernel_code: int,
        param: float,
        radius: float,
        dx_arr: np.ndarray,
        dy_arr: np.ndarray,
        dz_arr: np.ndarray,
        out_mat: np.ndarray,
    ) -> None:
        """Evaluate real outgoing Laplace/Yukawa basis at target offsets."""
        self._run_eval_outgoing_pts(
            "eval_outgoing_pts_f64",
            n_pts,
            order,
            kernel_code,
            param,
            radius,
            dx_arr,
            dy_arr,
            dz_arr,
            out_mat,
        )

    def bbq_eval_outgoing_pts_c128(
        self,
        n_pts: int,
        order: int,
        param: float,
        radius: float,
        dx_arr: np.ndarray,
        dy_arr: np.ndarray,
        dz_arr: np.ndarray,
        out_re: np.ndarray,
        out_im: np.ndarray,
    ) -> None:
        """Evaluate complex Helmholtz outgoing basis at target offsets."""
        np_i, ord_i = int(n_pts), int(order)
        if np_i <= 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        out_c = np.empty((np_i, n_modes), dtype=np.complex128)
        self._run_eval_outgoing_pts(
            "eval_outgoing_pts_c128",
            np_i,
            ord_i,
            2,
            param,
            radius,
            dx_arr,
            dy_arr,
            dz_arr,
            out_c,
        )
        out_re.reshape(np_i, n_modes)[:] = out_c.real
        out_im.reshape(np_i, n_modes)[:] = out_c.imag

    def _run_p2l_surface(
        self,
        stage: str,
        n_balls: int,
        n_b: int,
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
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex surface P2L."""
        nb, nb_p, ord_i = int(n_balls), int(n_b), int(order)
        src_p = _as_i32(p2l_src_panel).ravel()
        if nb <= 0 or nb_p <= 0 or src_p.size == 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        sx2 = _as_f64(sx).reshape(-1, nb_p)
        with _thread_scope(n_threads):
            self.bundle[stage](
                order=ord_i,
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                need_g=1 if (beta_dl != 0.0) else 0,
                centers=_as_f64(centers).reshape(nb, 3),
                radii=_as_f64(radii).reshape(nb),
                p2l_row_ptr=_as_i32(p2l_row_ptr).reshape(nb + 1),
                p2l_src_panel=src_p,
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
                loc_coeffs=loc_coeffs.reshape(nb, n_modes),
            )

    def bbq_p2l_surface_f64(
        self,
        n_balls: int,
        n_b: int,
        order: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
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
        n_threads: int,
    ) -> None:
        """Accumulate real surface sources into ball local expansions."""
        self._run_p2l_surface(
            "p2l_surface_f64",
            n_balls,
            n_b,
            order,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            centers,
            radii,
            p2l_row_ptr,
            p2l_src_panel,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            _as_f64(sw),
            loc_coeffs,
            n_threads,
        )

    def bbq_p2l_surface_c128(
        self,
        n_balls: int,
        n_b: int,
        order: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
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
        sw_r: np.ndarray,
        sw_i: np.ndarray,
        loc_r: np.ndarray,
        loc_i: np.ndarray,
        n_threads: int,
    ) -> None:
        """Accumulate complex Helmholtz sources into ball local expansions."""
        nb, ord_i = int(n_balls), int(order)
        if nb <= 0 or int(n_b) <= 0:
            return
        n_modes = (ord_i + 1) * (ord_i + 1)
        loc_c = _pack_c128(loc_r, loc_i).reshape(nb, n_modes)
        self._run_p2l_surface(
            "p2l_surface_c128",
            nb,
            n_b,
            ord_i,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            centers,
            radii,
            p2l_row_ptr,
            p2l_src_panel,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            _pack_c128(sw_r, sw_i),
            loc_c,
            n_threads,
        )
        loc_r.reshape(nb, n_modes)[:] = loc_c.real
        loc_i.reshape(nb, n_modes)[:] = loc_c.imag

    def _run_build_p2l_transfers(
        self,
        stage: str,
        n_pairs: int,
        n_b: int,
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
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex P2L transfer assembly."""
        np_i, nb_p = int(n_pairs), int(n_b)
        if np_i <= 0 or nb_p <= 0 or t_data.size == 0:
            return
        sx2 = _as_f64(sx).reshape(-1, nb_p)
        b_ctrs = _as_f64(ball_centers).reshape(-1, 3)
        with _thread_scope(n_threads):
            self.bundle[stage](
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                need_g=1 if (beta_dl != 0.0) else 0,
                pair_tgt=_as_i32(pair_tgt).reshape(np_i),
                pair_src=_as_i32(pair_src).reshape(np_i),
                pair_order=_as_i32(pair_order).reshape(np_i),
                pair_t_off=_as_i64(pair_t_off).reshape(np_i),
                ball_centers=b_ctrs,
                ball_radii=_as_f64(ball_radii).reshape(b_ctrs.shape[0]),
                sx=sx2,
                sy=_as_f64(sy).reshape(sx2.shape),
                sz=_as_f64(sz).reshape(sx2.shape),
                snx=_as_f64(snx).reshape(sx2.shape),
                sny=_as_f64(sny).reshape(sx2.shape),
                snz=_as_f64(snz).reshape(sx2.shape),
                sw=_as_f64(sw).reshape(sx2.shape),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                t_data=t_data.ravel(),
            )

    def bbq_build_p2l_transfers_f64(
        self,
        n_pairs: int,
        n_b: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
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
        n_threads: int,
    ) -> None:
        """Assemble real variable-order P2L transfer matrices into ``t_data``."""
        self._run_build_p2l_transfers(
            "build_p2l_transfers_f64",
            n_pairs,
            n_b,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            pair_tgt,
            pair_src,
            pair_order,
            pair_t_off,
            ball_centers,
            ball_radii,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            sw,
            t_data,
            n_threads,
        )

    def bbq_build_p2l_transfers_c128(
        self,
        n_pairs: int,
        n_b: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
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
        t_re: np.ndarray,
        t_im: np.ndarray,
        n_threads: int,
    ) -> None:
        """Assemble complex Helmholtz variable-order P2L transfer matrices."""
        if int(n_pairs) <= 0 or int(n_b) <= 0 or t_re.size == 0:
            return
        t_c = np.zeros(t_re.size, dtype=np.complex128)
        self._run_build_p2l_transfers(
            "build_p2l_transfers_c128",
            n_pairs,
            n_b,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            pair_tgt,
            pair_src,
            pair_order,
            pair_t_off,
            ball_centers,
            ball_radii,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            sw,
            t_c,
            n_threads,
        )
        t_re.ravel()[:] = t_c.real
        t_im.ravel()[:] = t_c.imag

    def _run_qbx_near_p2l(
        self,
        stage: str,
        n_targets: int,
        m_up: int,
        order_qbx: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        qbx_cx: np.ndarray,
        qbx_cy: np.ndarray,
        qbx_cz: np.ndarray,
        qbx_rad: np.ndarray,
        near_ptr: np.ndarray,
        near_panels: np.ndarray,
        ux: np.ndarray,
        uy: np.ndarray,
        uz: np.ndarray,
        unx: np.ndarray,
        uny: np.ndarray,
        unz: np.ndarray,
        usw: np.ndarray,
        out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex QBX near-field evaluation."""
        nt, mu = int(n_targets), int(m_up)
        n_pan = _as_i32(near_panels).ravel()
        if nt <= 0 or mu <= 0 or n_pan.size == 0:
            return
        ux2 = _as_f64(ux).reshape(-1, mu)
        with _thread_scope(n_threads):
            self.bundle[stage](
                order_qbx=int(order_qbx),
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                need_g=1 if (beta_dl != 0.0) else 0,
                tx=_as_f64(tx).reshape(nt),
                ty=_as_f64(ty).reshape(nt),
                tz=_as_f64(tz).reshape(nt),
                qbx_cx=_as_f64(qbx_cx).reshape(nt),
                qbx_cy=_as_f64(qbx_cy).reshape(nt),
                qbx_cz=_as_f64(qbx_cz).reshape(nt),
                qbx_rad=_as_f64(qbx_rad).reshape(nt),
                near_ptr=_as_i32(near_ptr).reshape(nt + 1),
                near_panels=n_pan,
                ux=ux2,
                uy=_as_f64(uy).reshape(ux2.shape),
                uz=_as_f64(uz).reshape(ux2.shape),
                unx=_as_f64(unx).reshape(ux2.shape),
                uny=_as_f64(uny).reshape(ux2.shape),
                unz=_as_f64(unz).reshape(ux2.shape),
                usw=usw.reshape(ux2.shape),
                sh_fac=self._sh_fac,
                sh_f1=self._sh_f1,
                sh_c1=self._sh_c1,
                sh_c2=self._sh_c2,
                out=out.reshape(nt),
            )

    def qbx_near_p2l_eval_f64(
        self,
        n_targets: int,
        m_up: int,
        order_qbx: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        qbx_cx: np.ndarray,
        qbx_cy: np.ndarray,
        qbx_cz: np.ndarray,
        qbx_rad: np.ndarray,
        near_ptr: np.ndarray,
        near_panels: np.ndarray,
        ux: np.ndarray,
        uy: np.ndarray,
        uz: np.ndarray,
        unx: np.ndarray,
        uny: np.ndarray,
        unz: np.ndarray,
        usw: np.ndarray,
        out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate real QBX near-field local expansions at targets."""
        self._run_qbx_near_p2l(
            "qbx_near_p2l_eval_f64",
            n_targets,
            m_up,
            order_qbx,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            tx,
            ty,
            tz,
            qbx_cx,
            qbx_cy,
            qbx_cz,
            qbx_rad,
            near_ptr,
            near_panels,
            ux,
            uy,
            uz,
            unx,
            uny,
            unz,
            _as_f64(usw),
            out,
            n_threads,
        )

    def qbx_near_p2l_eval_c128(
        self,
        n_targets: int,
        m_up: int,
        order_qbx: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
        tx: np.ndarray,
        ty: np.ndarray,
        tz: np.ndarray,
        qbx_cx: np.ndarray,
        qbx_cy: np.ndarray,
        qbx_cz: np.ndarray,
        qbx_rad: np.ndarray,
        near_ptr: np.ndarray,
        near_panels: np.ndarray,
        ux: np.ndarray,
        uy: np.ndarray,
        uz: np.ndarray,
        unx: np.ndarray,
        uny: np.ndarray,
        unz: np.ndarray,
        usw_r: np.ndarray,
        usw_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        n_threads: int,
    ) -> None:
        """Evaluate complex Helmholtz QBX near-field local expansions."""
        nt = int(n_targets)
        if nt <= 0 or int(m_up) <= 0:
            return
        out_c = _pack_c128(out_r, out_i).reshape(nt)
        self._run_qbx_near_p2l(
            "qbx_near_p2l_eval_c128",
            nt,
            m_up,
            order_qbx,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            tx,
            ty,
            tz,
            qbx_cx,
            qbx_cy,
            qbx_cz,
            qbx_rad,
            near_ptr,
            near_panels,
            ux,
            uy,
            uz,
            unx,
            uny,
            unz,
            _pack_c128(usw_r, usw_i),
            out_c,
            n_threads,
        )
        out_r.reshape(nt)[:] = out_c.real
        out_i.reshape(nt)[:] = out_c.imag

    def _run_target_specific_addthm(
        self,
        stage: str,
        n_targets: int,
        m_src: int,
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
        kernel_eval_count: np.ndarray | None,
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex addition-theorem BBQ."""
        nt, ms = int(n_targets), int(m_src)
        pidx = _as_i32(pan_idx).ravel()
        if nt <= 0 or ms <= 0 or pidx.size == 0:
            return
        pptr = _as_i32(pan_ptr).reshape(nt + 1)
        sx2 = _as_f64(sx).reshape(-1, ms)
        with _thread_scope(n_threads):
            self.bundle[stage](
                order=int(order),
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                has_dl=1 if (abs(beta_dl) > 0.0) else 0,
                has_sl=1 if (abs(gamma_sl) > 0.0) else 0,
                tx=_as_f64(tx).reshape(nt),
                ty=_as_f64(ty).reshape(nt),
                tz=_as_f64(tz).reshape(nt),
                cx_arr=_as_f64(cx_arr).reshape(nt),
                cy_arr=_as_f64(cy_arr).reshape(nt),
                cz_arr=_as_f64(cz_arr).reshape(nt),
                pan_ptr=pptr,
                pan_idx=pidx,
                sx=sx2,
                sy=_as_f64(sy).reshape(sx2.shape),
                sz=_as_f64(sz).reshape(sx2.shape),
                snx=_as_f64(snx).reshape(sx2.shape),
                sny=_as_f64(sny).reshape(sx2.shape),
                snz=_as_f64(snz).reshape(sx2.shape),
                sw=sw.reshape(sx2.shape),
                out=out.reshape(nt),
            )
        if kernel_eval_count is not None:
            kernel_eval_count[0] += (
                int(np.sum(np.maximum(pptr[1:] - pptr[:-1], 0))) * ms
            )

    def bbq_target_specific_addthm_f64(
        self,
        n_targets: int,
        m_src: int,
        order: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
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
        kernel_eval_count: np.ndarray | None,
        n_threads: int,
    ) -> None:
        """Evaluate real ``O(p)`` Legendre/Bessel addition-theorem BBQ."""
        self._run_target_specific_addthm(
            "target_specific_addthm_f64",
            n_targets,
            m_src,
            order,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            tx,
            ty,
            tz,
            cx_arr,
            cy_arr,
            cz_arr,
            pan_ptr,
            pan_idx,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            _as_f64(sw),
            out,
            kernel_eval_count,
            n_threads,
        )

    def bbq_target_specific_addthm_c128(
        self,
        n_targets: int,
        m_src: int,
        order: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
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
        sw_r: np.ndarray,
        sw_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        kernel_eval_count: np.ndarray | None,
        n_threads: int,
    ) -> None:
        """Evaluate complex Helmholtz ``O(p)`` addition-theorem BBQ."""
        nt = int(n_targets)
        if nt <= 0 or int(m_src) <= 0:
            return
        out_c = _pack_c128(out_r, out_i).reshape(nt)
        self._run_target_specific_addthm(
            "target_specific_addthm_c128",
            nt,
            m_src,
            order,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            tx,
            ty,
            tz,
            cx_arr,
            cy_arr,
            cz_arr,
            pan_ptr,
            pan_idx,
            sx,
            sy,
            sz,
            snx,
            sny,
            snz,
            _pack_c128(sw_r, sw_i),
            out_c,
            kernel_eval_count,
            n_threads,
        )
        out_r.reshape(nt)[:] = out_c.real
        out_i.reshape(nt)[:] = out_c.imag
