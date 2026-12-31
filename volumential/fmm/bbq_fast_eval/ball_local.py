# SPDX-License-Identifier: MIT
"""Shared matrix-free BBQ base and GIGAQBX-style ball-local evaluator."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.bbq_fast_eval._backend import (
    _apply_smooth_rows_rc,
    _can_use_compiled,
    _get_bbq_fast_lib,
    _loopty_l2p_add,
)
from volumential.fmm.bbq_fast_eval._octree_fmm import _CompiledOctreeFarField
from volumential.fmm.bbq_fast_eval._quadrature import (
    _barycentric_weights_1d,
    _build_panel_upsampling_geometry,
    _build_self_polar_sinh_table,
    _select_ball_order,
    _select_quadrature_params,
)
from volumential.fmm.bbq_fast_eval.specs import (
    FastBBQApplyStats,
    FastBBQOperatorSpec,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_windowed_kernel,
)


def _pack_csr_rows_generic(
    n_p: int, i_arr: np.ndarray, *payloads: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Pack per-panel row task arrays into contiguous CSR format."""
    ptr = np.zeros(n_p + 1, dtype=np.int32)
    if i_arr.size == 0:
        return ptr, [np.ascontiguousarray(p) for p in payloads]
    ord_idx = np.argsort(i_arr, kind="stable")
    np.cumsum(np.bincount(i_arr, minlength=n_p).astype(np.int32), out=ptr[1:])
    return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]


class _BBQMatrixFreeBase:
    """Shared octree, upsampling, closest-point, and singular-rule BBQ base."""

    def _init_matrix_free_common(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float,
        ball_order: int | None,
        p2l_ratio_cutoff: float | None,
        n_threads: int,
        use_compiled: bool,
    ) -> Any:
        """Initialize octree, polar-sinh/mid-upsampling tables, and leaf L2P."""
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.n_modes = (self.ball_order + 1) ** 2
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p, q, n_b = surface.n_panels, surface.quad_order, surface.n_b
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )
        (
            self._n_rad,
            self._n_ang,
            self._psi_pw,
            self._n_sinh,
            self._sinh_pw,
            self._d_sinh_cut,
            self._d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        self._self_table = _build_self_polar_sinh_table(
            q, self._n_rad, self._n_ang, self._psi_pw
        )
        self._bary_w = _barycentric_weights_1d(surface.gl_x)
        gl_n, gw_n = leggauss(self._n_sinh)
        self._gl_n, self._gw_n = (
            np.ascontiguousarray(gl_n, dtype=np.float64),
            np.ascontiguousarray(gw_n, dtype=np.float64),
        )

        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid**2
        self._mid_l1d, mid_nodes, mid_nrms, mid_wts = (
            _build_panel_upsampling_geometry(surface, self._q_mid)
        )
        self._mid_x = np.ascontiguousarray(
            mid_nodes[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_y = np.ascontiguousarray(
            mid_nodes[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_z = np.ascontiguousarray(
            mid_nodes[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_nx = np.ascontiguousarray(
            mid_nrms[:, :, 0].ravel(), dtype=np.float64
        )
        self._mid_ny = np.ascontiguousarray(
            mid_nrms[:, :, 1].ravel(), dtype=np.float64
        )
        self._mid_nz = np.ascontiguousarray(
            mid_nrms[:, :, 2].ravel(), dtype=np.float64
        )
        self._mid_weights = np.ascontiguousarray(mid_wts, dtype=np.float64)

        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if self._octree.enabled:
            leaf_c = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r = np.full(n_p, float(self._octree.leaf_radius), dtype=np.float64)
            self._eval_reg_mats_into(lib, leaf_c, leaf_r, self._leaf_reg_mats)
        return lib

    def _eval_reg_mats_into(
        self, lib: Any, centers: np.ndarray, radii: np.ndarray, out: np.ndarray
    ) -> None:
        """Populate ``(n_p, n_b, n_modes)`` regular basis matrices for all panels."""
        if lib is not None:
            lib.eval_reg_basis_balls(
                self.ball_order,
                self.spec.kernel_code,
                float(self.spec.param),
                centers,
                radii,
                self._octree._sx2,
                self._octree._sy2,
                self._octree._sz2,
                out,
                self.n_threads,
            )
            return
        for b in range(self.surface.n_panels):
            out[b] = eval_bbq_regular_basis(
                self.surface.panel_nodes[b] - centers[b][None, :],
                float(radii[b]),
                self.ball_order,
                family=self.spec.family,
                param=self.spec.param,
            )[0]

    def _pack_close_pairs(
        self,
        lib: Any,
        close_tgt: list[int],
        close_src: list[int],
        sm_direct_pairs: list[tuple[int, int]],
    ) -> None:
        """Classify close pairs via closest-point Newton and pack near CSR."""
        surf = self.surface
        n_p, q, n_b = surf.n_panels, surf.quad_order, surf.n_b
        n_cp = len(close_tgt)
        cp_tgt = np.ascontiguousarray(close_tgt, dtype=np.int32)
        cp_src = np.ascontiguousarray(close_src, dtype=np.int32)
        cp_u0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_v0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_dist = np.empty((n_cp, n_b), dtype=np.float64)
        cp_del = np.empty((n_cp, n_b), dtype=np.float64)
        if n_cp > 0:
            if lib is not None:
                lib.closest_point_pairs(
                    q,
                    8,
                    surf.gl_x,
                    self._bary_w,
                    cp_tgt,
                    cp_src,
                    surf.panel_nodes,
                    cp_u0,
                    cp_v0,
                    cp_dist,
                    cp_del,
                    self.n_threads,
                )
            else:
                for idx_p in range(n_cp):
                    cp_u0[idx_p], cp_v0[idx_p], cp_dist[idx_p], cp_del[idx_p] = (
                        closest_point_on_patch_batch(
                            surf.panel_nodes[close_tgt[idx_p]],
                            surf.panel_nodes[close_src[idx_p]],
                            surf.gl_x,
                            n_iter=8,
                        )
                    )

        if sm_direct_pairs:
            sm_d = np.asarray(sm_direct_pairs, dtype=np.int32)
            sm_d_i, sm_d_j = np.repeat(sm_d[:, 0], n_b), np.repeat(sm_d[:, 1], n_b)
            sm_d_a = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sm_d_i = sm_d_j = sm_d_a = np.empty(0, dtype=np.int32)

        if n_cp > 0:
            pi_g = np.broadcast_to(cp_tgt[:, None], (n_cp, n_b))
            pj_g = np.broadcast_to(cp_src[:, None], (n_cp, n_b))
            na_g = np.broadcast_to(
                np.arange(n_b, dtype=np.int32)[None, :], (n_cp, n_b)
            )
            m_sm = cp_del >= self._d_mid_cut
            m_mid = (~m_sm) & (cp_del >= self._d_sinh_cut)
            m_sh = cp_del < self._d_sinh_cut
            sm_i, sm_j, sm_a = (
                np.concatenate([sm_d_i, pi_g[m_sm]]),
                np.concatenate([sm_d_j, pj_g[m_sm]]),
                np.concatenate([sm_d_a, na_g[m_sm]]),
            )
            mid_i, mid_j, mid_a = pi_g[m_mid], pj_g[m_mid], na_g[m_mid]
            sh_i, sh_j, sh_a = pi_g[m_sh], pj_g[m_sh], na_g[m_sh]
            sh_u, sh_v, sh_d = (
                cp_u0[m_sh],
                cp_v0[m_sh],
                np.maximum(cp_del[m_sh], 1e-6),
            )
        else:
            sm_i, sm_j, sm_a = sm_d_i, sm_d_j, sm_d_a
            mid_i = mid_j = mid_a = sh_i = sh_j = sh_a = np.empty(0, dtype=np.int32)
            sh_u = sh_v = sh_d = np.empty(0, dtype=np.float64)

        self._sinh_ptr, sh_p = _pack_csr_rows_generic(
            n_p, sh_i, sh_a, sh_j, sh_u, sh_v, sh_d
        )
        (
            self._sinh_tgt_loc,
            self._sinh_src_pan,
            self._sinh_u0,
            self._sinh_v0,
            self._sinh_del,
        ) = sh_p
        self._mid_ptr, mid_p = _pack_csr_rows_generic(n_p, mid_i, mid_a, mid_j)
        self._mid_tgt_loc, self._mid_src_pan = mid_p
        self._sm_ptr, sm_p = _pack_csr_rows_generic(n_p, sm_i, sm_a, sm_j)
        self._sm_tgt_loc, self._sm_src_pan = sm_p

    def _upsample_density_mid(self, dens_pan: np.ndarray) -> np.ndarray:
        """Separably upsample patch density to ``q_mid x q_mid`` via BLAS."""
        n_p, q = self.surface.n_panels, self.surface.quad_order
        tmp = np.matmul(self._mid_l1d[None, :, :], dens_pan.reshape(n_p, q, q))
        return (
            np.matmul(tmp, self._mid_l1d.T[None, :, :]).reshape(n_p, self._m_mid)
            * self._mid_weights
        )

    def _apply_far_l2p(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        lib: Any,
        nt: int,
    ) -> float:
        """Run octree far-field FMM + fused leaf-box L2P, returning wall ms."""
        t0 = time.perf_counter()
        if self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
            p_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            p_li = (
                np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if (leaf_li is not None and out_i is not None)
                else None
            )
            _loopty_l2p_add(
                self._leaf_reg_mats,
                p_lr,
                p_li,
                out_r,
                out_i,
                nt,
                use_compiled=(lib is not None),
            )
        return (time.perf_counter() - t0) * 1e3

    def _apply_row_rules(
        self,
        dens: np.ndarray,
        sw: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        ke_counter: np.ndarray,
        lib: Any,
        nt: int,
        *,
        include_self: bool,
        sinh_csr: tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ],
        mid_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
        sm_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> float:
        """Unified compiled + NumPy evaluator for self, sinh, mid, smooth rows."""
        t0 = time.perf_counter()
        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_cplx = out_i is not None
        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        sh_ptr, sh_loc, sh_pan, sh_u0, sh_v0, sh_del = sinh_csr
        m_ptr, m_loc, m_pan = mid_csr
        s_ptr, s_loc, s_pan = sm_csr
        if include_self:
            ke_counter[0] += int(n_p * self._self_table.total_quad_pts_per_panel)

        if lib is not None and (not is_cplx or self.spec.family == "helmholtz"):
            dt = np.complex128 if is_cplx else np.float64
            d_arr = np.ascontiguousarray(dens, dtype=dt)
            b_v: Any = bc if is_cplx else float(bc.real)
            g_v: Any = gc if is_cplx else float(gc.real)
            out_s = np.zeros(surf.n_nodes, dtype=dt) if is_cplx else out_r
            if include_self:
                lib.self_apply(
                    q,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_v,
                    g_v,
                    self._self_table,
                    surf.panel_nodes,
                    d_arr,
                    out_s,
                    nt,
                )
            if sh_loc.size > 0:
                lib.touching_sinh_apply(
                    q,
                    self._n_sinh,
                    self._sinh_pw,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_v,
                    g_v,
                    surf.gl_x,
                    self._bary_w,
                    self._gl_n,
                    self._gw_n,
                    sh_ptr,
                    sh_loc,
                    sh_pan,
                    sh_u0,
                    sh_v0,
                    sh_del,
                    surf.panel_nodes,
                    d_arr,
                    out_s,
                    ke_counter,
                    nt,
                )
            if is_cplx and out_i is not None and (include_self or sh_loc.size > 0):
                out_r += out_s.real
                out_i += out_s.imag
            for ptr, t_loc, s_pan_i, m_src, sx, sy, sz, snx, sny, snz, w_a in (
                (
                    m_ptr,
                    m_loc,
                    m_pan,
                    self._m_mid,
                    self._mid_x,
                    self._mid_y,
                    self._mid_z,
                    self._mid_nx,
                    self._mid_ny,
                    self._mid_nz,
                    self._upsample_density_mid(d_arr).ravel()
                    if m_loc.size > 0
                    else np.empty(0, dtype=dt),
                ),
                (
                    s_ptr,
                    s_loc,
                    s_pan,
                    n_b,
                    self._octree._sx,
                    self._octree._sy,
                    self._octree._sz,
                    self._octree._snx,
                    self._octree._sny,
                    self._octree._snz,
                    sw.astype(dt, copy=False),
                ),
            ):
                if t_loc.size > 0:
                    _apply_smooth_rows_rc(
                        n_p,
                        n_b,
                        m_src,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        bc,
                        gc,
                        ptr,
                        t_loc,
                        s_pan_i,
                        self._octree._sx,
                        self._octree._sy,
                        self._octree._sz,
                        sx,
                        sy,
                        sz,
                        snx,
                        sny,
                        snz,
                        w_a,
                        out_r,
                        out_i,
                        ke_counter,
                        nt,
                    )
        else:
            ke_counter[0] += self._row_rules_numpy(
                dens,
                out_r,
                out_i,
                include_self=include_self,
                sinh_csr=sinh_csr,
                mid_csr=mid_csr,
                sm_csr=sm_csr,
            )
        return (time.perf_counter() - t0) * 1e3

    def _apply_singular_rules(
        self,
        dens: np.ndarray,
        sw: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        ke_counter: np.ndarray,
        lib: Any,
        nt: int,
    ) -> float:
        """Apply matrix-free self, sinh-touching, mid-upsampled, and smooth rows."""
        return self._apply_row_rules(
            dens,
            sw,
            out_r,
            out_i,
            ke_counter,
            lib,
            nt,
            include_self=True,
            sinh_csr=(
                self._sinh_ptr,
                self._sinh_tgt_loc,
                self._sinh_src_pan,
                self._sinh_u0,
                self._sinh_v0,
                self._sinh_del,
            ),
            mid_csr=(self._mid_ptr, self._mid_tgt_loc, self._mid_src_pan),
            sm_csr=(self._sm_ptr, self._sm_tgt_loc, self._sm_src_pan),
        )

    def _row_rules_numpy(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
        *,
        include_self: bool,
        sinh_csr: tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ],
        mid_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
        sm_csr: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> int:
        """Pure-NumPy fallback for self + sinh + mid + smooth row rules."""
        from volumential.fmm.compressed_bbq import (
            _build_self_patch_blocks,
            _eval_separable_sinh_row,
        )

        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_c = out_i is not None
        d_pan = dens.reshape(n_p, n_b).astype(
            np.complex128 if is_c else np.float64, copy=False
        )
        acc = np.zeros((n_p, n_b), dtype=d_pan.dtype)
        bc: Any = (
            complex(self.spec.beta_dl)
            if is_c
            else float(complex(self.spec.beta_dl).real)
        )
        gc: Any = (
            complex(self.spec.gamma_sl)
            if is_c
            else float(complex(self.spec.gamma_sl).real)
        )
        sh_ptr, sh_loc, sh_pan, sh_u0, sh_v0, sh_del = sinh_csr
        m_ptr, m_loc, m_pan = mid_csr
        s_ptr, s_loc, s_pan = sm_csr
        mid_sw = self._upsample_density_mid(d_pan)
        mid_pts = np.stack([self._mid_x, self._mid_y, self._mid_z], axis=-1).reshape(
            n_p, self._m_mid, 3
        )
        mid_nrm = np.stack(
            [self._mid_nx, self._mid_ny, self._mid_nz], axis=-1
        ).reshape(n_p, self._m_mid, 3)
        sw_p = d_pan * surf.panel_weights
        tot_ke = 0

        for coeff, lk in ((bc, "double"), (gc, "single")):
            if abs(coeff) == 0.0:
                continue
            lk_t: Literal["single", "double"] = (
                "double" if lk == "double" else "single"
            )
            ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
            if include_self:
                sb = _build_self_patch_blocks(
                    surf,
                    ks,
                    part="full",
                    n_rad=self._n_rad,
                    n_ang=self._n_ang,
                    psi_panel_width=self._psi_pw,
                )[0]
                acc += coeff * np.einsum("pab,pb->pa", sb, d_pan)
            for i in range(n_p):
                for k in range(int(sh_ptr[i]), int(sh_ptr[i + 1])):
                    a, j = int(sh_loc[k]), int(sh_pan[k])
                    rv, nq_u, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a],
                        np.ascontiguousarray(surf.panel_nodes[j].reshape(q, q * 3)),
                        surf.gl_x,
                        float(sh_u0[k]),
                        float(sh_v0[k]),
                        float(sh_del[k]),
                        ks,
                        part="full",
                        n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    acc[i, a] += coeff * np.dot(rv, d_pan[j])
                    tot_ke += int(nq_u)
                for ptr, t_loc, s_pan_i, pts, nrms, wts, m_cnt in (
                    (m_ptr, m_loc, m_pan, mid_pts, mid_nrm, mid_sw, self._m_mid),
                    (
                        s_ptr,
                        s_loc,
                        s_pan,
                        surf.panel_nodes,
                        surf.panel_normals,
                        sw_p,
                        n_b,
                    ),
                ):
                    for k in range(int(ptr[i]), int(ptr[i + 1])):
                        a, j = int(t_loc[k]), int(s_pan_i[k])
                        kv = eval_windowed_kernel(
                            surf.panel_nodes[i, a : a + 1] - pts[j],
                            nrms[j] if lk == "double" else None,
                            ks,
                            part="full",
                        )
                        acc[i, a] += coeff * np.dot(kv, wts[j])
                        tot_ke += m_cnt
        out_r += acc.real.ravel()
        if is_c and out_i is not None:
            out_i += acc.imag.ravel()
        return tot_ke


class BallLocalExpansionBBQ(_BBQMatrixFreeBase):
    """GIGAQBX-style Ball-Expansion-to-Local BBQ (Ball + RKE) evaluator."""

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        ball_order: int | None = None,
        p2l_ratio_cutoff: float | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        t_setup0 = time.perf_counter()
        lib = self._init_matrix_free_common(
            surface,
            spec,
            tol=tol,
            ball_order=ball_order,
            p2l_ratio_cutoff=p2l_ratio_cutoff,
            n_threads=n_threads,
            use_compiled=use_compiled,
        )
        n_p, n_b = surface.n_panels, surface.n_b
        self.n_balls = n_p
        self._ball_centers = np.ascontiguousarray(
            surface.panel_centers, dtype=np.float64
        )
        self._ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        self._reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        self._eval_reg_mats_into(
            lib, self._ball_centers, self._ball_radii, self._reg_mats
        )

        p2l_ptr = np.zeros(n_p + 1, dtype=np.int32)
        p2l_src: list[int] = []
        close_tgt: list[int] = []
        close_src: list[int] = []
        sm_direct: list[tuple[int, int]] = []
        near_filter = (
            0.65 * self._d_mid_cut * max(1.0, min(surface.metric_anisotropy, 3.5))
        )

        for i in range(n_p):
            ci, ri, touch_i = (
                self._ball_centers[i],
                float(self._ball_radii[i]),
                set(surface.touching_neighbors[i]),
            )
            near_i = self._octree.near_panels[i]
            c_dists = (
                np.linalg.norm(
                    surface.panel_centers[np.asarray(near_i, dtype=np.int32)]
                    - ci[None, :],
                    axis=-1,
                )
                if near_i
                else np.empty(0)
            )
            for idx_n, j in enumerate(near_i):
                c_dist, rj = float(c_dists[idx_n]), float(surface.panel_radii[j])
                lb_min = c_dist - rj
                if (lb_min > 0.0 and (ri / lb_min) <= self.p2l_ratio_cutoff) or (
                    (
                        d_min := float(
                            np.min(
                                np.linalg.norm(
                                    surface.panel_nodes[j] - ci[None, :], axis=-1
                                )
                            )
                        )
                    )
                    > 0.0
                    and (ri / d_min) <= self.p2l_ratio_cutoff
                ):
                    p2l_src.append(j)
                elif (j not in touch_i) and (c_dist - ri - rj) > near_filter * float(
                    surface.panel_widths[j]
                ):
                    sm_direct.append((i, j))
                else:
                    close_tgt.append(i)
                    close_src.append(j)
            p2l_ptr[i + 1] = len(p2l_src)

        self._p2l_ptr, self._p2l_src = (
            p2l_ptr,
            np.ascontiguousarray(p2l_src, dtype=np.int32),
        )
        self._pack_close_pairs(lib, close_tgt, close_src, sm_direct)
        self.storage_floats = int(
            self._reg_mats.size
            + (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via Ball-Expansion-to-Local BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            if is_cplx and out_i is not None:
                v_c = dens.astype(np.complex128, copy=False) * alpha_c
                out_r[:], out_i[:] = v_c.real, v_c.imag
            else:
                out_r[:] = dens.astype(np.float64, copy=False) * float(alpha_c.real)

        far_ms = self._apply_far_l2p(dens, out_r, out_i, lib, nt)

        t_p2l0 = time.perf_counter()
        sw = dens * surf.quad_weights
        p2l_kevals = int(self._p2l_src.size * n_b)
        ball_loc_r = np.zeros((n_p, self.n_modes), dtype=np.float64)
        ball_loc_i = np.zeros_like(ball_loc_r) if is_cplx else None
        if self._p2l_src.size > 0:
            bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
            if lib is not None and (not is_cplx or self.spec.family == "helmholtz"):
                dt = np.complex128 if is_cplx else np.float64
                loc_buf = (
                    np.zeros((n_p, self.n_modes), dtype=dt)
                    if is_cplx
                    else ball_loc_r
                )
                lib.p2l_surface(
                    self.ball_order,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    bc if is_cplx else float(bc.real),
                    gc if is_cplx else float(gc.real),
                    self._ball_centers,
                    self._ball_radii,
                    self._p2l_ptr,
                    self._p2l_src,
                    self._octree._sx2,
                    self._octree._sy2,
                    self._octree._sz2,
                    self._octree._snx2,
                    self._octree._sny2,
                    self._octree._snz2,
                    sw.astype(dt, copy=False).reshape(n_p, n_b),
                    loc_buf,
                    nt,
                )
                if is_cplx and ball_loc_i is not None:
                    ball_loc_r[:], ball_loc_i[:] = loc_buf.real, loc_buf.imag
            else:
                self._p2l_numpy(sw, ball_loc_r, ball_loc_i)
        p2l_ms = (time.perf_counter() - t_p2l0) * 1e3

        t_l2p0 = time.perf_counter()
        _loopty_l2p_add(
            self._reg_mats,
            ball_loc_r,
            ball_loc_i,
            out_r,
            out_i,
            nt,
            use_compiled=(lib is not None),
        )
        l2p_ms = (time.perf_counter() - t_l2p0) * 1e3

        ke_counter = np.array([p2l_kevals], dtype=np.int64)
        sing_ms = self._apply_singular_rules(
            dens, sw, out_r, out_i, ke_counter, lib, nt
        )
        tot_ms = (time.perf_counter() - t_all0) * 1e3

        self.last_stats = FastBBQApplyStats(
            method="ball_local_expansion_bbq",
            setup_ms=float(self.setup_ms),
            apply_ms=float(tot_ms),
            far_apply_ms=float(far_ms),
            p2l_apply_ms=float(p2l_ms),
            l2p_apply_ms=float(l2p_ms),
            singular_apply_ms=float(sing_ms),
            near_apply_ms=float(p2l_ms + l2p_ms + sing_ms),
            runtime_near_kernel_evals=int(ke_counter[0]),
            runtime_far_kernel_evals=0,
            n_balls=int(self.n_balls),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        return (out_r + 1j * out_i) if (is_cplx and out_i is not None) else out_r

    def _p2l_numpy(
        self, sw: np.ndarray, loc_r: np.ndarray, loc_i: np.ndarray | None
    ) -> None:
        """Pure-NumPy fallback for near-smooth P2L into BBQ balls."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        sw_p = sw.reshape(n_p, n_b)
        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        is_c = loc_i is not None
        for i in range(n_p):
            ps, pe = int(self._p2l_ptr[i]), int(self._p2l_ptr[i + 1])
            if ps >= pe:
                continue
            pids = self._p2l_src[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - self._ball_centers[i]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = sw_p[pids].reshape(-1)
            ov, og = eval_bbq_outgoing_and_grad(
                pts,
                float(self._ball_radii[i]),
                self.ball_order,
                family=self.spec.family,
                param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, dtype=np.complex128 if is_c else np.float64)
            if abs(gc) > 0.0:
                acc += (gc if is_c else float(gc.real)) * (ov.T @ w)
            if abs(bc) > 0.0:
                acc += (bc if is_c else float(bc.real)) * (
                    np.sum(og * nrm[:, None, :], axis=-1).T @ w
                )
            loc_r[i] += np.real(acc)
            if loc_i is not None:
                loc_i[i] += np.imag(acc)
