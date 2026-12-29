# SPDX-License-Identifier: MIT
"""GIGAQBX-style ball-expansion-to-local Fast BBQ evaluator."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.bbq_fast_eval._backend import (
    _can_use_compiled,
    _f64p,
    _get_bbq_fast_lib,
    _i32p,
    _i64p,
    _loopty_bbq_l2p_add_c128,
    _loopty_bbq_l2p_add_f64,
    _loopty_bbq_smooth_rows_apply_c128,
    _loopty_bbq_smooth_rows_apply_f64,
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


class BallLocalExpansionBBQ:
    """GIGAQBX-style Ball-Expansion-to-Local BBQ (Ball + RKE) evaluator.

    Single-evaluation accelerator that replaces the ``O(M_b * N_near_src)``
    per-target smooth kernel summation with a compact spherical-harmonic /
    spherical-Bessel local PDE expansion inside each surface patch ball:

    1. **Far-field octree M2L/L2L into BBQ balls**: Translates well-separated
       octree boxes directly into each ball's local expansion ``L_b``.
    2. **Near smooth P2L into BBQ balls**: Accumulates all well-separated
       List-1 non-self panels directly into ``L_b`` once per ball center.
    3. **Fused compiled L2P**: Evaluates all ``M_b`` targets in each ball via
       one small real-basis matrix-vector product ``E_b @ L_b``.
    4. **Matrix-free compiled BBQ (Ball + RKE) singular quadrature**: Applies
       self-patch polar-sinh RKE and close touching-panel sinh-graded RKE
       directly to the density vector without assembling dense blocks.
    """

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
        self.n_modes = (self.ball_order + 1) * (self.ball_order + 1)
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        self.n_balls = n_p

        # 1. Compiled 3D Octree FMM far-field engine
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # 2. Quadrature parameters & cached geometry-independent self polar-sinh
        # table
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
        self._gl_n = np.ascontiguousarray(gl_n, dtype=np.float64)
        self._gw_n = np.ascontiguousarray(gw_n, dtype=np.float64)

        # 3. Moderate upsampling table for intermediate close rows
        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid * self._q_mid
        (
            self._mid_l1d,
            mid_nodes,
            mid_nrms,
            mid_wts,
        ) = _build_panel_upsampling_geometry(surface, self._q_mid)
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

        # 4. Precompute real L2P regular basis matrices E_b (n_p, n_b, n_modes)
        #    and leaf-box L2P matrices E_leaf (n_p, n_b, n_modes) for O(1) far L2P!
        self._ball_centers = np.ascontiguousarray(
            surface.panel_centers, dtype=np.float64
        )
        self._ball_radii = np.ascontiguousarray(
            np.maximum(surface.panel_radii, 1e-12), dtype=np.float64
        )
        self._reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes), dtype=np.float64)
        leaf_c_per_panel = np.ascontiguousarray(
            self._octree.leaf_centers[self._octree.panel_to_leaf], dtype=np.float64
        )
        leaf_r_per_panel = np.full(
            n_p, float(self._octree.leaf_radius), dtype=np.float64
        )
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if lib is not None:
            lib.bbq_eval_reg_basis_balls_f64(
                n_p,
                n_b,
                self.ball_order,
                spec.kernel_code,
                float(spec.param),
                _f64p(self._ball_centers),
                _f64p(self._ball_radii),
                _f64p(self._octree._sx),
                _f64p(self._octree._sy),
                _f64p(self._octree._sz),
                _f64p(self._reg_mats),
                self.n_threads,
            )
            if self._octree.enabled:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_per_panel),
                    _f64p(leaf_r_per_panel),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
        else:
            for b in range(n_p):
                rv, _ = eval_bbq_regular_basis(
                    surface.panel_nodes[b] - self._ball_centers[b][None, :],
                    float(self._ball_radii[b]),
                    self.ball_order,
                    family=spec.family,
                    param=spec.param,
                )
                self._reg_mats[b] = rv
                if self._octree.enabled:
                    lrv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_per_panel[b][None, :],
                        float(leaf_r_per_panel[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = lrv

        # 5. Partition List-1 near panels using compiled C99+OpenMP closest-point!
        p2l_ptr = np.zeros(n_p + 1, dtype=np.int32)
        p2l_src: list[int] = []
        close_pairs_tgt: list[int] = []
        close_pairs_src: list[int] = []
        sm_direct_pairs: list[tuple[int, int]] = []

        p_radii = surface.panel_radii
        p_widths = surface.panel_widths
        p_centers = surface.panel_centers
        aniso_scale = max(1.0, min(surface.metric_anisotropy, 3.5))
        near_filter_mult = 0.65 * self._d_mid_cut * aniso_scale

        for i in range(n_p):
            ci = self._ball_centers[i]
            ri = float(self._ball_radii[i])
            touch_i = set(surface.touching_neighbors[i])
            near_i = self._octree.near_panels[i]
            if near_i:
                near_arr = np.asarray(near_i, dtype=np.int32)
                c_dists = np.linalg.norm(
                    p_centers[near_arr] - p_centers[i][None, :], axis=-1
                )
            else:
                c_dists = np.empty(0, dtype=np.float64)
            for idx_n, j in enumerate(near_i):
                c_dist = float(c_dists[idx_n])
                lb_min = c_dist - float(p_radii[j])
                if lb_min > 0.0 and (ri / lb_min) <= self.p2l_ratio_cutoff:
                    p2l_src.append(j)
                    continue
                pts_j = surface.panel_nodes[j]
                d_min = float(np.min(np.linalg.norm(pts_j - ci[None, :], axis=-1)))
                if d_min > 0.0 and (ri / d_min) <= self.p2l_ratio_cutoff:
                    p2l_src.append(j)
                    continue

                hj = float(p_widths[j])
                gap_lb = c_dist - ri - float(p_radii[j])
                if (j not in touch_i) and gap_lb > near_filter_mult * hj:
                    sm_direct_pairs.append((i, j))
                else:
                    close_pairs_tgt.append(i)
                    close_pairs_src.append(j)
            p2l_ptr[i + 1] = len(p2l_src)

        n_cp = len(close_pairs_tgt)
        cp_tgt_arr = np.ascontiguousarray(close_pairs_tgt, dtype=np.int32)
        cp_src_arr = np.ascontiguousarray(close_pairs_src, dtype=np.int32)
        cp_u0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_v0 = np.empty((n_cp, n_b), dtype=np.float64)
        cp_dist = np.empty((n_cp, n_b), dtype=np.float64)
        cp_del = np.empty((n_cp, n_b), dtype=np.float64)
        if n_cp > 0:
            if lib is not None:
                lib.bbq_closest_point_pairs_c(
                    n_cp,
                    q,
                    8,
                    _f64p(surface.gl_x),
                    _f64p(self._bary_w),
                    _i32p(cp_tgt_arr),
                    _i32p(cp_src_arr),
                    _f64p(surface.panel_nodes),
                    _f64p(cp_u0),
                    _f64p(cp_v0),
                    _f64p(cp_dist),
                    _f64p(cp_del),
                    self.n_threads,
                )
            else:
                for idx_p in range(n_cp):
                    u_s, v_s, ds, dl = closest_point_on_patch_batch(
                        surface.panel_nodes[close_pairs_tgt[idx_p]],
                        surface.panel_nodes[close_pairs_src[idx_p]],
                        surface.gl_x,
                        n_iter=8,
                    )
                    cp_u0[idx_p] = u_s
                    cp_v0[idx_p] = v_s
                    cp_dist[idx_p] = ds
                    cp_del[idx_p] = dl

        # Vectorized CSR packing of sinh / mid / smooth row tasks (zero Python row
        # loops)
        if sm_direct_pairs:
            sm_d_arr = np.asarray(sm_direct_pairs, dtype=np.int32)
            sm_d_i = np.repeat(sm_d_arr[:, 0], n_b)
            sm_d_j = np.repeat(sm_d_arr[:, 1], n_b)
            sm_d_a = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sm_d_i = np.empty(0, dtype=np.int32)
            sm_d_j = np.empty(0, dtype=np.int32)
            sm_d_a = np.empty(0, dtype=np.int32)

        if n_cp > 0:
            pair_i_grid = np.broadcast_to(cp_tgt_arr[:, None], (n_cp, n_b))
            pair_j_grid = np.broadcast_to(cp_src_arr[:, None], (n_cp, n_b))
            node_a_grid = np.broadcast_to(
                np.arange(n_b, dtype=np.int32)[None, :], (n_cp, n_b)
            )
            mask_sm = cp_del >= self._d_mid_cut
            mask_mid = (~mask_sm) & (cp_del >= self._d_sinh_cut)
            mask_sh = cp_del < self._d_sinh_cut

            sm_all_i = np.concatenate([sm_d_i, pair_i_grid[mask_sm]])
            sm_all_j = np.concatenate([sm_d_j, pair_j_grid[mask_sm]])
            sm_all_a = np.concatenate([sm_d_a, node_a_grid[mask_sm]])

            mid_all_i = pair_i_grid[mask_mid]
            mid_all_j = pair_j_grid[mask_mid]
            mid_all_a = node_a_grid[mask_mid]

            sh_all_i = pair_i_grid[mask_sh]
            sh_all_j = pair_j_grid[mask_sh]
            sh_all_a = node_a_grid[mask_sh]
            sh_all_u = cp_u0[mask_sh]
            sh_all_v = cp_v0[mask_sh]
            sh_all_d = np.maximum(cp_del[mask_sh], 1e-6)
        else:
            sm_all_i, sm_all_j, sm_all_a = sm_d_i, sm_d_j, sm_d_a
            mid_all_i = mid_all_j = mid_all_a = np.empty(0, dtype=np.int32)
            sh_all_i = sh_all_j = sh_all_a = np.empty(0, dtype=np.int32)
            sh_all_u = sh_all_v = sh_all_d = np.empty(0, dtype=np.float64)

        def _pack_csr_rows(
            i_arr: np.ndarray, *payloads: np.ndarray
        ) -> tuple[np.ndarray, list[np.ndarray]]:
            ptr = np.zeros(n_p + 1, dtype=np.int32)
            if i_arr.size == 0:
                return ptr, [np.ascontiguousarray(p) for p in payloads]
            ord_idx = np.argsort(i_arr, kind="stable")
            cnts = np.bincount(i_arr, minlength=n_p).astype(np.int32)
            np.cumsum(cnts, out=ptr[1:])
            return ptr, [np.ascontiguousarray(p[ord_idx]) for p in payloads]

        self._p2l_ptr = p2l_ptr
        self._p2l_src = np.ascontiguousarray(p2l_src, dtype=np.int32)
        self._sinh_ptr, sh_packed = _pack_csr_rows(
            sh_all_i, sh_all_a, sh_all_j, sh_all_u, sh_all_v, sh_all_d
        )
        (
            self._sinh_tgt_loc,
            self._sinh_src_pan,
            self._sinh_u0,
            self._sinh_v0,
            self._sinh_del,
        ) = sh_packed
        self._mid_ptr, mid_packed = _pack_csr_rows(mid_all_i, mid_all_a, mid_all_j)
        self._mid_tgt_loc, self._mid_src_pan = mid_packed
        self._sm_ptr, sm_packed = _pack_csr_rows(sm_all_i, sm_all_a, sm_all_j)
        self._sm_tgt_loc, self._sm_src_pan = sm_packed

        self.storage_floats = int(
            self._reg_mats.size
            + (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None

    def _upsample_density_mid(self, dens_pan: np.ndarray) -> np.ndarray:
        """Separably upsample patch density to ``q_mid x q_mid`` via BLAS."""
        n_p = self.surface.n_panels
        q = self.surface.quad_order
        grid = dens_pan.reshape(n_p, q, q)
        tmp = np.matmul(self._mid_l1d[None, :, :], grid)
        out = np.matmul(tmp, self._mid_l1d.T[None, :, :])
        return out.reshape(n_p, self._m_mid) * self._mid_weights

    def apply(
        self,
        density: np.ndarray,
        *,
        n_threads: int | None = None,
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via Ball-Expansion-to-Local BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        # Allocate ball local expansions and output vector
        ball_loc_r = np.zeros((n_p, self.n_modes), dtype=np.float64)
        ball_loc_i = np.zeros_like(ball_loc_r) if is_cplx else None
        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None

        # Identity term alpha * I
        alpha_c = complex(self.spec.alpha)
        if abs(alpha_c) > 0.0:
            if is_cplx and out_i is not None:
                v_c = dens.astype(np.complex128, copy=False) * alpha_c
                out_r[:] = v_c.real
                out_i[:] = v_c.imag
            else:
                out_r[:] = dens.astype(np.float64, copy=False) * float(alpha_c.real)

        # 1. Far field: Octree FMM M2L/L2L + fast fused real-basis L2P
        t_far0 = time.perf_counter()
        leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
        if self._octree.enabled:
            panel_leaf_lr = np.ascontiguousarray(
                leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
            )
            if not is_cplx:
                if lib is not None:
                    _loopty_bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_leaf_lr),
                        _f64p(out_r),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_lr
                    ).ravel()
            else:
                assert leaf_li is not None and out_i is not None
                panel_leaf_li = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    _loopty_bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(panel_leaf_lr),
                        _f64p(panel_leaf_li),
                        _f64p(out_r),
                        _f64p(out_i),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_lr
                    ).ravel()
                    out_i += np.einsum(
                        "bam,bm->ba", self._leaf_reg_mats, panel_leaf_li
                    ).ravel()
        far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. Near smooth non-self panels: P2L directly into BBQ ball locals
        t_p2l0 = time.perf_counter()
        sw = dens * surf.quad_weights
        p2l_kevals = int(self._p2l_src.size * n_b)
        if self._p2l_src.size > 0:
            if not is_cplx:
                sw_r = np.ascontiguousarray(sw, dtype=np.float64)
                if lib is not None:
                    lib.bbq_p2l_surface_f64(
                        n_p,
                        n_b,
                        self.ball_order,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(complex(self.spec.beta_dl).real),
                        float(complex(self.spec.gamma_sl).real),
                        _f64p(self._ball_centers),
                        _f64p(self._ball_radii),
                        _i32p(self._p2l_ptr),
                        _i32p(self._p2l_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(ball_loc_r),
                        nt,
                    )
                else:
                    self._p2l_numpy(sw_r, ball_loc_r, None)
            else:
                assert ball_loc_i is not None
                sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
                sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
                sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
                bc = complex(self.spec.beta_dl)
                gc = complex(self.spec.gamma_sl)
                if lib is not None and self.spec.family == "helmholtz":
                    lib.bbq_p2l_surface_c128(
                        n_p,
                        n_b,
                        self.ball_order,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(self._ball_centers),
                        _f64p(self._ball_radii),
                        _i32p(self._p2l_ptr),
                        _i32p(self._p2l_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_i),
                        _f64p(ball_loc_r),
                        _f64p(ball_loc_i),
                        nt,
                    )
                else:
                    self._p2l_numpy(sw_c, ball_loc_r, ball_loc_i)
        p2l_ms = (time.perf_counter() - t_p2l0) * 1e3

        # 3. Fused L2P evaluation across all balls
        t_l2p0 = time.perf_counter()
        if not is_cplx:
            if lib is not None:
                _loopty_bbq_l2p_add_f64(
                    n_p,
                    n_b,
                    self.n_modes,
                    _f64p(self._reg_mats),
                    _f64p(ball_loc_r),
                    _f64p(out_r),
                    nt,
                )
            else:
                out_r += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_r).ravel()
        else:
            assert ball_loc_i is not None and out_i is not None
            if lib is not None:
                _loopty_bbq_l2p_add_c128(
                    n_p,
                    n_b,
                    self.n_modes,
                    _f64p(self._reg_mats),
                    _f64p(ball_loc_r),
                    _f64p(ball_loc_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
            else:
                out_r += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_r).ravel()
                out_i += np.einsum("bam,bm->ba", self._reg_mats, ball_loc_i).ravel()
        l2p_ms = (time.perf_counter() - t_l2p0) * 1e3

        # 4. Self + close touching BBQ (Ball + RKE) matrix-free singular rules
        t_sing0 = time.perf_counter()
        st = self._self_table
        near_kevals = int(n_p * st.total_quad_pts_per_panel) + p2l_kevals
        ke_sinh = np.zeros(1, dtype=np.int64)
        ke_mid = np.zeros(1, dtype=np.int64)
        ke_sm = np.zeros(1, dtype=np.int64)

        if not is_cplx:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            b_dl = float(complex(self.spec.beta_dl).real)
            g_sl = float(complex(self.spec.gamma_sl).real)
            if lib is not None:
                lib.bbq_self_apply_f64(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    b_dl,
                    g_sl,
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(out_r),
                    nt,
                )
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_f64(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(out_r),
                        _i64p(ke_sinh),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    mid_sw = np.ascontiguousarray(
                        self._upsample_density_mid(d_r).ravel(), dtype=np.float64
                    )
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        self._m_mid,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(mid_sw),
                        _f64p(out_r),
                        _i64p(ke_mid),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        b_dl,
                        g_sl,
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_sm),
                        nt,
                    )
            else:
                self._singular_numpy(d_r, out_r, None)
        else:
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_i = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_i = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            bc = complex(self.spec.beta_dl)
            gc = complex(self.spec.gamma_sl)
            if lib is not None and self.spec.family == "helmholtz":
                lib.bbq_self_apply_c128(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    float(self.spec.param),
                    float(bc.real),
                    float(bc.imag),
                    float(gc.real),
                    float(gc.imag),
                    _i32p(st.tri_tgt_node),
                    _i32p(st.tri_is_u_perp),
                    _i32p(st.tri_n_rad),
                    _i32p(st.tri_n_psi),
                    _i64p(st.tri_lp_off),
                    _i64p(st.tri_lpar_off),
                    _i64p(st.tri_w_off),
                    _f64p(st.all_l_perp),
                    _f64p(st.all_d_perp),
                    _f64p(st.all_l_par),
                    _f64p(st.all_d_par),
                    _f64p(st.all_w_tri),
                    _f64p(surf.panel_nodes),
                    _f64p(d_r),
                    _f64p(d_i),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_c128(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(surf.gl_x),
                        _f64p(self._bary_w),
                        _f64p(self._gl_n),
                        _f64p(self._gw_n),
                        _i32p(self._sinh_ptr),
                        _i32p(self._sinh_tgt_loc),
                        _i32p(self._sinh_src_pan),
                        _f64p(self._sinh_u0),
                        _f64p(self._sinh_v0),
                        _f64p(self._sinh_del),
                        _f64p(surf.panel_nodes),
                        _f64p(d_r),
                        _f64p(d_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_sinh),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    mid_sw_c = self._upsample_density_mid(d_c).ravel()
                    msw_r = np.ascontiguousarray(np.real(mid_sw_c), dtype=np.float64)
                    msw_i = np.ascontiguousarray(np.imag(mid_sw_c), dtype=np.float64)
                    _loopty_bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        self._m_mid,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._mid_ptr),
                        _i32p(self._mid_tgt_loc),
                        _i32p(self._mid_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._mid_x),
                        _f64p(self._mid_y),
                        _f64p(self._mid_z),
                        _f64p(self._mid_nx),
                        _f64p(self._mid_ny),
                        _f64p(self._mid_nz),
                        _f64p(msw_r),
                        _f64p(msw_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_mid),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_c128(
                        n_p,
                        n_b,
                        n_b,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _i32p(self._sm_ptr),
                        _i32p(self._sm_tgt_loc),
                        _i32p(self._sm_src_pan),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_i),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_sm),
                        nt,
                    )
            else:
                self._singular_numpy(d_c, out_r, out_i)

        near_kevals += int(ke_sinh[0] + ke_mid[0] + ke_sm[0])
        sing_ms = (time.perf_counter() - t_sing0) * 1e3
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
            runtime_near_kernel_evals=int(near_kevals),
            runtime_far_kernel_evals=0,
            n_balls=int(self.n_balls),
            ball_order=int(self.ball_order),
            n_modes=int(self.n_modes),
            storage_floats=int(self.storage_floats),
            storage_mb=float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        if is_cplx and out_i is not None:
            return out_r + 1j * out_i
        return out_r

    def _p2l_numpy(
        self,
        sw: np.ndarray,
        loc_r: np.ndarray,
        loc_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for near-smooth P2L into BBQ balls."""
        n_p, n_b = self.surface.n_panels, self.surface.n_b
        sw_p = sw.reshape(n_p, n_b)
        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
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
            acc = np.zeros(
                self.n_modes,
                dtype=np.complex128 if loc_i is not None else np.float64,
            )
            if abs(gc) > 0.0:
                acc += (gc if loc_i is not None else float(gc.real)) * (ov.T @ w)
            if abs(bc) > 0.0:
                dn = np.sum(og * nrm[:, None, :], axis=-1)
                acc += (bc if loc_i is not None else float(bc.real)) * (dn.T @ w)
            if loc_i is not None:
                loc_r[i] += np.real(acc)
                loc_i[i] += np.imag(acc)
            else:
                loc_r[i] += np.real(acc)

    def _singular_numpy(
        self,
        dens: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray | None,
    ) -> None:
        """Pure-NumPy fallback for self + touching singular rules."""
        from volumential.fmm.compressed_bbq import (
            _build_self_patch_blocks,
            _eval_separable_sinh_row,
        )

        surf = self.surface
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        is_c = out_i is not None
        d_pan = dens.reshape(n_p, n_b)
        acc = np.zeros((n_p, n_b), dtype=np.complex128 if is_c else np.float64)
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

        for coeff, lk in ((bc, "double"), (gc, "single")):
            if abs(coeff) == 0.0:
                continue
            lk_t: Literal["single", "double"] = (
                "double" if lk == "double" else "single"
            )
            ks = BBQKernelSpec(self.spec.family, lk_t, self.spec.param)
            sb, _, _ = _build_self_patch_blocks(
                surf,
                ks,
                part="full",
                n_rad=self._n_rad,
                n_ang=self._n_ang,
                psi_panel_width=self._psi_pw,
            )
            acc += coeff * np.einsum("pab,pb->pa", sb, d_pan)
            for i in range(n_p):
                for k in range(int(self._sinh_ptr[i]), int(self._sinh_ptr[i + 1])):
                    a = int(self._sinh_tgt_loc[k])
                    j = int(self._sinh_src_pan[k])
                    y_mat = np.ascontiguousarray(
                        surf.panel_nodes[j].reshape(q, q * 3)
                    )
                    rv, _, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a],
                        y_mat,
                        surf.gl_x,
                        float(self._sinh_u0[k]),
                        float(self._sinh_v0[k]),
                        float(self._sinh_del[k]),
                        ks,
                        part="full",
                        n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    acc[i, a] += coeff * np.dot(rv, d_pan[j])
            mid_sw = self._upsample_density_mid(d_pan)
            mid_pts = np.stack(
                [self._mid_x, self._mid_y, self._mid_z], axis=-1
            ).reshape(n_p, self._m_mid, 3)
            mid_nrm = np.stack(
                [self._mid_nx, self._mid_ny, self._mid_nz], axis=-1
            ).reshape(n_p, self._m_mid, 3)
            for i in range(n_p):
                for k in range(int(self._mid_ptr[i]), int(self._mid_ptr[i + 1])):
                    a = int(self._mid_tgt_loc[k])
                    j = int(self._mid_src_pan[k])
                    kv = eval_windowed_kernel(
                        surf.panel_nodes[i, a : a + 1] - mid_pts[j],
                        mid_nrm[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    acc[i, a] += coeff * np.dot(kv, mid_sw[j])
            sw_p = d_pan * surf.panel_weights
            for i in range(n_p):
                for k in range(int(self._sm_ptr[i]), int(self._sm_ptr[i + 1])):
                    a = int(self._sm_tgt_loc[k])
                    j = int(self._sm_src_pan[k])
                    kv = eval_windowed_kernel(
                        surf.panel_nodes[i, a : a + 1] - surf.panel_nodes[j],
                        surf.panel_normals[j] if lk == "double" else None,
                        ks,
                        part="full",
                    )
                    acc[i, a] += coeff * np.dot(kv, sw_p[j])

        if is_c and out_i is not None:
            out_r += acc.real.ravel()
            out_i += acc.imag.ravel()
        else:
            out_r += np.real(acc).ravel()
