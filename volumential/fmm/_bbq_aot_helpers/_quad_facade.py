# SPDX-License-Identifier: MIT
"""Closest-point, polar/sinh singular quadrature, and RRQR facade methods."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._bbq_aot_helpers._bundle import (
    _as_f64,
    _as_i32,
    _as_i64,
    _lagrange_tables,
    _pack_c128,
    _thread_scope,
)
from volumential.fmm._bbq_aot_helpers._quad_kernels import MAX_Q


class _QuadFacadeMixin:
    """Mixin implementing closest-point, singular-quad, and RRQR dispatch."""

    bundle: Any

    def bbq_closest_point_pairs_c(
        self,
        n_pairs: int,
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
        n_threads: int,
    ) -> None:
        """Compute closest points and relative distances for panel pairs."""
        np_i, qi = int(n_pairs), int(q)
        if np_i <= 0 or qi <= 0:
            return
        n_b = qi * qi
        gx_p, bw_p, d_p = _lagrange_tables(qi, gl_x, bary_w)
        pn = _as_f64(panel_nodes).reshape(-1, n_b, 3)
        with _thread_scope(n_threads):
            self.bundle["closest_point_pairs_f64"](
                q=qi,
                n_iter=int(n_iter),
                gl_x=gx_p,
                bary_w=bw_p,
                diff_mat=d_p,
                pair_tgt=_as_i32(pair_tgt).reshape(np_i),
                pair_src=_as_i32(pair_src).reshape(np_i),
                panel_nodes=pn,
                u_out=u_out.reshape(np_i, n_b),
                v_out=v_out.reshape(np_i, n_b),
                dist_out=dist_out.reshape(np_i, n_b),
                delta_out=delta_out.reshape(np_i, n_b),
            )

    def _run_self_apply(
        self,
        stage: str,
        n_panels: int,
        q: int,
        n_tris: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        tri_tgt_node: np.ndarray,
        tri_is_u_perp: np.ndarray,
        tri_n_rad: np.ndarray,
        tri_n_psi: np.ndarray,
        tri_lp_off: np.ndarray,
        tri_lpar_off: np.ndarray,
        tri_w_off: np.ndarray,
        all_l_perp: np.ndarray,
        all_d_perp: np.ndarray,
        all_l_par: np.ndarray,
        all_d_par: np.ndarray,
        all_w_tri: np.ndarray,
        panel_nodes: np.ndarray,
        density: np.ndarray,
        out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex polar-triangle self-apply."""
        np_i, qi, nt_i = int(n_panels), int(q), int(n_tris)
        if np_i <= 0 or qi <= 0 or nt_i <= 0:
            return
        n_b = qi * qi
        with _thread_scope(n_threads):
            self.bundle[stage](
                q=qi,
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                has_dl=1 if (beta_dl != 0.0) else 0,
                has_sl=1 if (gamma_sl != 0.0) else 0,
                tri_tgt_node=_as_i32(tri_tgt_node).reshape(nt_i),
                tri_is_u_perp=_as_i32(tri_is_u_perp).reshape(nt_i),
                tri_n_rad=_as_i32(tri_n_rad).reshape(nt_i),
                tri_n_psi=_as_i32(tri_n_psi).reshape(nt_i),
                tri_lp_off=_as_i64(tri_lp_off).reshape(nt_i),
                tri_lpar_off=_as_i64(tri_lpar_off).reshape(nt_i),
                tri_w_off=_as_i64(tri_w_off).reshape(nt_i),
                all_l_perp=_as_f64(all_l_perp).ravel(),
                all_d_perp=_as_f64(all_d_perp).ravel(),
                all_l_par=_as_f64(all_l_par).ravel(),
                all_d_par=_as_f64(all_d_par).ravel(),
                all_w_tri=_as_f64(all_w_tri).ravel(),
                panel_nodes=_as_f64(panel_nodes).reshape(np_i, n_b, 3),
                density=density.reshape(np_i, n_b),
                out=out.reshape(np_i, n_b),
            )

    def bbq_self_apply_f64(
        self,
        n_panels: int,
        q: int,
        n_tris: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
        tri_tgt_node: np.ndarray,
        tri_is_u_perp: np.ndarray,
        tri_n_rad: np.ndarray,
        tri_n_psi: np.ndarray,
        tri_lp_off: np.ndarray,
        tri_lpar_off: np.ndarray,
        tri_w_off: np.ndarray,
        all_l_perp: np.ndarray,
        all_d_perp: np.ndarray,
        all_l_par: np.ndarray,
        all_d_par: np.ndarray,
        all_w_tri: np.ndarray,
        panel_nodes: np.ndarray,
        density: np.ndarray,
        out: np.ndarray,
        n_threads: int,
    ) -> None:
        """Apply real polar-triangle self-interaction quadrature."""
        self._run_self_apply(
            "self_apply_f64",
            n_panels,
            q,
            n_tris,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            tri_tgt_node,
            tri_is_u_perp,
            tri_n_rad,
            tri_n_psi,
            tri_lp_off,
            tri_lpar_off,
            tri_w_off,
            all_l_perp,
            all_d_perp,
            all_l_par,
            all_d_par,
            all_w_tri,
            panel_nodes,
            _as_f64(density),
            out,
            n_threads,
        )

    def bbq_self_apply_c128(
        self,
        n_panels: int,
        q: int,
        n_tris: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
        tri_tgt_node: np.ndarray,
        tri_is_u_perp: np.ndarray,
        tri_n_rad: np.ndarray,
        tri_n_psi: np.ndarray,
        tri_lp_off: np.ndarray,
        tri_lpar_off: np.ndarray,
        tri_w_off: np.ndarray,
        all_l_perp: np.ndarray,
        all_d_perp: np.ndarray,
        all_l_par: np.ndarray,
        all_d_par: np.ndarray,
        all_w_tri: np.ndarray,
        panel_nodes: np.ndarray,
        dens_r: np.ndarray,
        dens_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        n_threads: int,
    ) -> None:
        """Apply complex Helmholtz polar-triangle self-interaction."""
        np_i, qi = int(n_panels), int(q)
        if np_i <= 0 or qi <= 0 or int(n_tris) <= 0:
            return
        n_b = qi * qi
        out_c = _pack_c128(out_r, out_i).reshape(np_i, n_b)
        self._run_self_apply(
            "self_apply_c128",
            np_i,
            qi,
            n_tris,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            tri_tgt_node,
            tri_is_u_perp,
            tri_n_rad,
            tri_n_psi,
            tri_lp_off,
            tri_lpar_off,
            tri_w_off,
            all_l_perp,
            all_d_perp,
            all_l_par,
            all_d_par,
            all_w_tri,
            panel_nodes,
            _pack_c128(dens_r, dens_i),
            out_c,
            n_threads,
        )
        out_r.reshape(np_i, n_b)[:] = out_c.real
        out_i.reshape(np_i, n_b)[:] = out_c.imag

    def _run_build_self_blocks(
        self,
        stage: str,
        n_panels: int,
        q: int,
        n_tris: int,
        kernel_code: int,
        param: float,
        beta_dl: float | complex,
        gamma_sl: float | complex,
        tri_tgt_node: np.ndarray,
        tri_is_u_perp: np.ndarray,
        tri_n_rad: np.ndarray,
        tri_n_psi: np.ndarray,
        tri_lp_off: np.ndarray,
        tri_lpar_off: np.ndarray,
        tri_w_off: np.ndarray,
        all_l_perp: np.ndarray,
        all_d_perp: np.ndarray,
        all_l_par: np.ndarray,
        all_d_par: np.ndarray,
        all_w_tri: np.ndarray,
        panel_nodes: np.ndarray,
        self_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex self-block assembly."""
        np_i, qi, nt_i = int(n_panels), int(q), int(n_tris)
        if np_i <= 0 or qi <= 0 or nt_i <= 0:
            return
        n_b = qi * qi
        with _thread_scope(n_threads):
            self.bundle[stage](
                q=qi,
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                has_dl=1 if (beta_dl != 0.0) else 0,
                has_sl=1 if (gamma_sl != 0.0) else 0,
                tri_tgt_node=_as_i32(tri_tgt_node).reshape(nt_i),
                tri_is_u_perp=_as_i32(tri_is_u_perp).reshape(nt_i),
                tri_n_rad=_as_i32(tri_n_rad).reshape(nt_i),
                tri_n_psi=_as_i32(tri_n_psi).reshape(nt_i),
                tri_lp_off=_as_i64(tri_lp_off).reshape(nt_i),
                tri_lpar_off=_as_i64(tri_lpar_off).reshape(nt_i),
                tri_w_off=_as_i64(tri_w_off).reshape(nt_i),
                all_l_perp=_as_f64(all_l_perp).ravel(),
                all_d_perp=_as_f64(all_d_perp).ravel(),
                all_l_par=_as_f64(all_l_par).ravel(),
                all_d_par=_as_f64(all_d_par).ravel(),
                all_w_tri=_as_f64(all_w_tri).ravel(),
                panel_nodes=_as_f64(panel_nodes).reshape(np_i, n_b, 3),
                self_blocks=self_blocks.reshape(np_i, n_b, n_b),
            )

    def bbq_build_self_blocks_f64(
        self,
        n_panels: int,
        q: int,
        n_tris: int,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
        tri_tgt_node: np.ndarray,
        tri_is_u_perp: np.ndarray,
        tri_n_rad: np.ndarray,
        tri_n_psi: np.ndarray,
        tri_lp_off: np.ndarray,
        tri_lpar_off: np.ndarray,
        tri_w_off: np.ndarray,
        all_l_perp: np.ndarray,
        all_d_perp: np.ndarray,
        all_l_par: np.ndarray,
        all_d_par: np.ndarray,
        all_w_tri: np.ndarray,
        panel_nodes: np.ndarray,
        self_blocks: np.ndarray,
        n_threads: int,
    ) -> None:
        """Assemble real dense polar-triangle self-interaction blocks."""
        self._run_build_self_blocks(
            "build_self_blocks_f64",
            n_panels,
            q,
            n_tris,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            tri_tgt_node,
            tri_is_u_perp,
            tri_n_rad,
            tri_n_psi,
            tri_lp_off,
            tri_lpar_off,
            tri_w_off,
            all_l_perp,
            all_d_perp,
            all_l_par,
            all_d_par,
            all_w_tri,
            panel_nodes,
            self_blocks,
            n_threads,
        )

    def bbq_build_self_blocks_c128(
        self,
        n_panels: int,
        q: int,
        n_tris: int,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
        tri_tgt_node: np.ndarray,
        tri_is_u_perp: np.ndarray,
        tri_n_rad: np.ndarray,
        tri_n_psi: np.ndarray,
        tri_lp_off: np.ndarray,
        tri_lpar_off: np.ndarray,
        tri_w_off: np.ndarray,
        all_l_perp: np.ndarray,
        all_d_perp: np.ndarray,
        all_l_par: np.ndarray,
        all_d_par: np.ndarray,
        all_w_tri: np.ndarray,
        panel_nodes: np.ndarray,
        self_re: np.ndarray,
        self_im: np.ndarray,
        n_threads: int,
    ) -> None:
        """Assemble complex Helmholtz dense self-interaction blocks."""
        np_i, qi = int(n_panels), int(q)
        if np_i <= 0 or qi <= 0 or int(n_tris) <= 0:
            return
        n_b = qi * qi
        blk_c = np.empty((np_i, n_b, n_b), dtype=np.complex128)
        self._run_build_self_blocks(
            "build_self_blocks_c128",
            np_i,
            qi,
            n_tris,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            tri_tgt_node,
            tri_is_u_perp,
            tri_n_rad,
            tri_n_psi,
            tri_lp_off,
            tri_lpar_off,
            tri_w_off,
            all_l_perp,
            all_d_perp,
            all_l_par,
            all_d_par,
            all_w_tri,
            panel_nodes,
            blk_c,
            n_threads,
        )
        self_re.reshape(np_i, n_b, n_b)[:] = blk_c.real
        self_im.reshape(np_i, n_b, n_b)[:] = blk_c.imag

    def _run_touching_sinh_apply(
        self,
        stage: str,
        n_panels: int,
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
        keval_count_out: np.ndarray | None,
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex sinh touching-apply."""
        np_i, qi = int(n_panels), int(q)
        tl = _as_i32(task_tgt_local).ravel()
        if np_i <= 0 or qi <= 0 or tl.size == 0:
            return
        n_b = qi * qi
        gx_p, bw_p, d_p = _lagrange_tables(qi, gl_x, bary_w)
        gln = _as_f64(gl_n).ravel()
        kevals_p = np.zeros(np_i, dtype=np.int64)
        with _thread_scope(n_threads):
            self.bundle[stage](
                q=qi,
                n_sinh=int(n_sinh),
                sinh_pw=float(sinh_pw),
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                has_dl=1 if (beta_dl != 0.0) else 0,
                has_sl=1 if (gamma_sl != 0.0) else 0,
                gl_x=gx_p,
                bary_w=bw_p,
                diff_mat=d_p,
                gl_n=gln,
                gw_n=_as_f64(gw_n).reshape(gln.shape),
                task_ptr=_as_i32(task_ptr).reshape(np_i + 1),
                task_tgt_local=tl,
                task_src_panel=_as_i32(task_src_panel).reshape(tl.shape),
                task_u0=_as_f64(task_u0).reshape(tl.shape),
                task_v0=_as_f64(task_v0).reshape(tl.shape),
                task_delta=_as_f64(task_delta).reshape(tl.shape),
                panel_nodes=_as_f64(panel_nodes).reshape(np_i, n_b, 3),
                density=density.reshape(np_i, n_b),
                out=out.reshape(np_i, n_b),
                kevals_panel=kevals_p,
            )
        if keval_count_out is not None:
            keval_count_out[0] += int(np.sum(kevals_p))

    def bbq_touching_sinh_apply_f64(
        self,
        n_panels: int,
        q: int,
        n_sinh: int,
        sinh_pw: float,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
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
        keval_count_out: np.ndarray | None,
        n_threads: int,
    ) -> None:
        """Apply real sinh-graded touching/near-singular quadrature tasks."""
        self._run_touching_sinh_apply(
            "touching_sinh_apply_f64",
            n_panels,
            q,
            n_sinh,
            sinh_pw,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            gl_x,
            bary_w,
            gl_n,
            gw_n,
            task_ptr,
            task_tgt_local,
            task_src_panel,
            task_u0,
            task_v0,
            task_delta,
            panel_nodes,
            _as_f64(density),
            out,
            keval_count_out,
            n_threads,
        )

    def bbq_touching_sinh_apply_c128(
        self,
        n_panels: int,
        q: int,
        n_sinh: int,
        sinh_pw: float,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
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
        dens_r: np.ndarray,
        dens_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        keval_count_out: np.ndarray | None,
        n_threads: int,
    ) -> None:
        """Apply complex Helmholtz sinh-graded touching quadrature tasks."""
        np_i, qi = int(n_panels), int(q)
        if np_i <= 0 or qi <= 0:
            return
        n_b = qi * qi
        out_c = _pack_c128(out_r, out_i).reshape(np_i, n_b)
        self._run_touching_sinh_apply(
            "touching_sinh_apply_c128",
            np_i,
            qi,
            n_sinh,
            sinh_pw,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            gl_x,
            bary_w,
            gl_n,
            gw_n,
            task_ptr,
            task_tgt_local,
            task_src_panel,
            task_u0,
            task_v0,
            task_delta,
            panel_nodes,
            _pack_c128(dens_r, dens_i),
            out_c,
            keval_count_out,
            n_threads,
        )
        out_r.reshape(np_i, n_b)[:] = out_c.real
        out_i.reshape(np_i, n_b)[:] = out_c.imag

    def _run_build_pair_blocks(
        self,
        stage: str,
        n_pairs: int,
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
        n_threads: int,
    ) -> None:
        """Shared dispatcher for real and complex pair-block assembly."""
        np_i, qi, qm = int(n_pairs), int(q), int(q_mid)
        if np_i <= 0 or qi <= 0:
            return
        n_b = qi * qi
        m_mid = qm * qm
        gx_p, bw_p, d_p = _lagrange_tables(qi, gl_x, bary_w)
        gln = _as_f64(gl_n).ravel()
        pn = _as_f64(panel_nodes).reshape(-1, n_b, 3)
        n_pan = pn.shape[0]
        ml_pad = np.zeros((qm, MAX_Q), dtype=np.float64)
        ml_pad[:, :qi] = _as_f64(mid_l1d).reshape(qm, qi)
        with _thread_scope(n_threads):
            self.bundle[stage](
                q=qi,
                q_mid=qm,
                n_sinh=int(n_sinh),
                sinh_pw=float(sinh_pw),
                delta_sinh_cut=float(delta_sinh_cut),
                delta_mid_cut=float(delta_mid_cut),
                kernel_code=int(kernel_code),
                param=float(param),
                beta_dl=beta_dl,
                gamma_sl=gamma_sl,
                has_dl=1 if (beta_dl != 0.0) else 0,
                has_sl=1 if (gamma_sl != 0.0) else 0,
                gl_x=gx_p,
                bary_w=bw_p,
                diff_mat=d_p,
                gl_n=gln,
                gw_n=_as_f64(gw_n).reshape(gln.shape),
                pair_tgt=_as_i32(pair_tgt).reshape(np_i),
                pair_src=_as_i32(pair_src).reshape(np_i),
                pair_u0=_as_f64(pair_u0).reshape(np_i, n_b),
                pair_v0=_as_f64(pair_v0).reshape(np_i, n_b),
                pair_delta=_as_f64(pair_delta).reshape(np_i, n_b),
                panel_nodes=pn,
                panel_normals=_as_f64(panel_normals).reshape(n_pan, n_b, 3),
                panel_weights=_as_f64(panel_weights).reshape(n_pan, n_b),
                mid_nodes=_as_f64(mid_nodes).reshape(n_pan, m_mid, 3),
                mid_normals=_as_f64(mid_normals).reshape(n_pan, m_mid, 3),
                mid_weights=_as_f64(mid_weights).reshape(n_pan, m_mid),
                mid_l1d=ml_pad,
                blocks_out=blocks_out.reshape(np_i, n_b, n_b),
            )

    def bbq_build_pair_blocks_f64(
        self,
        n_pairs: int,
        q: int,
        q_mid: int,
        n_sinh: int,
        sinh_pw: float,
        delta_sinh_cut: float,
        delta_mid_cut: float,
        kernel_code: int,
        param: float,
        beta_dl: float,
        gamma_sl: float,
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
        n_threads: int,
    ) -> None:
        """Assemble real 3-regime near-pair interaction blocks."""
        self._run_build_pair_blocks(
            "build_pair_blocks_f64",
            n_pairs,
            q,
            q_mid,
            n_sinh,
            sinh_pw,
            delta_sinh_cut,
            delta_mid_cut,
            kernel_code,
            param,
            float(beta_dl),
            float(gamma_sl),
            gl_x,
            bary_w,
            gl_n,
            gw_n,
            pair_tgt,
            pair_src,
            pair_u0,
            pair_v0,
            pair_delta,
            panel_nodes,
            panel_normals,
            panel_weights,
            mid_nodes,
            mid_normals,
            mid_weights,
            mid_l1d,
            blocks_out,
            n_threads,
        )

    def bbq_build_pair_blocks_c128(
        self,
        n_pairs: int,
        q: int,
        q_mid: int,
        n_sinh: int,
        sinh_pw: float,
        delta_sinh_cut: float,
        delta_mid_cut: float,
        param: float,
        beta_r: float,
        beta_i: float,
        gamma_r: float,
        gamma_i: float,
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
        blocks_re: np.ndarray,
        blocks_im: np.ndarray,
        n_threads: int,
    ) -> None:
        """Assemble complex Helmholtz 3-regime near-pair interaction blocks."""
        np_i, qi = int(n_pairs), int(q)
        if np_i <= 0 or qi <= 0:
            return
        n_b = qi * qi
        blk_c = np.empty((np_i, n_b, n_b), dtype=np.complex128)
        self._run_build_pair_blocks(
            "build_pair_blocks_c128",
            np_i,
            qi,
            q_mid,
            n_sinh,
            sinh_pw,
            delta_sinh_cut,
            delta_mid_cut,
            2,
            param,
            complex(float(beta_r), float(beta_i)),
            complex(float(gamma_r), float(gamma_i)),
            gl_x,
            bary_w,
            gl_n,
            gw_n,
            pair_tgt,
            pair_src,
            pair_u0,
            pair_v0,
            pair_delta,
            panel_nodes,
            panel_normals,
            panel_weights,
            mid_nodes,
            mid_normals,
            mid_weights,
            mid_l1d,
            blk_c,
            n_threads,
        )
        blocks_re.reshape(np_i, n_b, n_b)[:] = blk_c.real
        blocks_im.reshape(np_i, n_b, n_b)[:] = blk_c.imag

    def bbq_rrqr_compress_blocks_f64(
        self,
        n_blocks: int,
        n_b: int,
        max_k: int,
        tol: float,
        do_compress: np.ndarray,
        ref_norms: np.ndarray,
        blocks: np.ndarray,
        out_ranks: np.ndarray,
        out_u: np.ndarray,
        out_v: np.ndarray,
        n_threads: int,
    ) -> None:
        """Compress real near-pair blocks via column-pivoted RRQR."""
        nb_i, n_bi, mk = int(n_blocks), int(n_b), int(max_k)
        if nb_i <= 0:
            return
        if mk <= 0 or n_bi <= 0:
            out_ranks.reshape(nb_i).fill(-1)
            return
        uv_stride = n_bi * mk
        with _thread_scope(n_threads):
            self.bundle["rrqr_compress_blocks_f64"](
                tol=float(tol),
                do_compress=_as_i32(do_compress).reshape(nb_i),
                ref_norms=_as_f64(ref_norms).reshape(nb_i),
                blocks=_as_f64(blocks).reshape(nb_i, n_bi, n_bi),
                out_ranks=out_ranks.reshape(nb_i),
                out_u=out_u.reshape(nb_i, uv_stride),
                out_v=out_v.reshape(nb_i, uv_stride),
                max_k=mk,
            )

    def bbq_rrqr_compress_blocks_c128(
        self,
        n_blocks: int,
        n_b: int,
        max_k: int,
        tol: float,
        do_compress: np.ndarray,
        ref_norms: np.ndarray,
        blocks_r: np.ndarray,
        blocks_i: np.ndarray,
        out_ranks: np.ndarray,
        out_ur: np.ndarray,
        out_ui: np.ndarray,
        out_vr: np.ndarray,
        out_vi: np.ndarray,
        n_threads: int,
    ) -> None:
        """Compress complex near-pair blocks via column-pivoted RRQR."""
        nb_i, n_bi, mk = int(n_blocks), int(n_b), int(max_k)
        if nb_i <= 0:
            return
        if mk <= 0 or n_bi <= 0:
            out_ranks.reshape(nb_i).fill(-1)
            return
        uv_stride = n_bi * mk
        blks_c = _pack_c128(blocks_r, blocks_i).reshape(nb_i, n_bi, n_bi)
        u_c = np.empty((nb_i, uv_stride), dtype=np.complex128)
        v_c = np.empty((nb_i, uv_stride), dtype=np.complex128)
        with _thread_scope(n_threads):
            self.bundle["rrqr_compress_blocks_c128"](
                tol=float(tol),
                do_compress=_as_i32(do_compress).reshape(nb_i),
                ref_norms=_as_f64(ref_norms).reshape(nb_i),
                blocks=blks_c,
                out_ranks=out_ranks.reshape(nb_i),
                out_u=u_c,
                out_v=v_c,
                max_k=mk,
            )
        out_ur.reshape(nb_i, uv_stride)[:] = u_c.real
        out_ui.reshape(nb_i, uv_stride)[:] = u_c.imag
        out_vr.reshape(nb_i, uv_stride)[:] = v_c.real
        out_vi.reshape(nb_i, uv_stride)[:] = v_c.imag
