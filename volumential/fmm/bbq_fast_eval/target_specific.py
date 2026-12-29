# SPDX-License-Identifier: MIT
"""Target-specific O(p) addition-theorem BBQ evaluator and reducible PDEs."""

from __future__ import annotations

import math
import time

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
from volumential.fmm.bbq_fast_eval.ball_local import BallLocalExpansionBBQ
from volumential.fmm.bbq_fast_eval.specs import (
    BallCenterMode,
    FastBBQApplyStats,
    FastBBQOperatorSpec,
    ReduciblePDEKind,
)
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    closest_point_on_patch_batch,
    eval_bbq_regular_basis,
)
from volumential.kernels.greens import eval_addition_theorem_layer_3d


def _eval_addthm_numpy_pair(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    src_normals: np.ndarray,
    src_weights: np.ndarray,
    spec: FastBBQOperatorSpec,
    order: int,
) -> np.ndarray:
    """Pure-NumPy ``O(p)`` Legendre addition-theorem fallback evaluator."""
    return eval_addition_theorem_layer_3d(
        targets,
        centers,
        sources,
        src_normals,
        src_weights,
        family=spec.family,
        param=float(spec.param),
        beta_dl=spec.beta_dl,
        gamma_sl=spec.gamma_sl,
        order=order,
        is_complex=spec.is_complex,
    )


def eval_reducible_pde_addition_theorem(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    weights: np.ndarray,
    *,
    pde: ReduciblePDEKind,
    order: int = 14,
    param: float = 2.0,
    aniso_matrix: np.ndarray | None = None,
    drift_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ``O(p)`` Legendre addition-theorem sums for reducible 3D PDEs.

    Demonstrates that the same ``O(p)`` spherical-harmonic addition-theorem
    reduction (collapsing ``(p + 1)^2`` orthonormal sphere harmonics into a 1D
    ``p + 1`` Legendre recurrence ``P_l(a_hat . b_hat)``) extends directly
    beyond Laplace, Yukawa, and Helmholtz to other isotropic and reducible
    orthonormal sphere bases:

    - ``"biharmonic"`` (``Delta^2 G = delta``, ``G(x, y) = -|x - y| / (8*pi)``):
      ``G = -(r_y / (8*pi)) * sum_l [rho^(l+2)/(2l+3) - rho^l/(2l-1)] P_l(mu)``.
    - ``"modified_biharmonic"`` (``(Delta - kappa^2) Delta G = delta``):
      ``G = (G_Laplace - G_Yukawa(kappa)) / kappa^2``.
    - ``"anisotropic_diffusion"`` (``-div(A grad G) = delta``, SPD ``A``):
      Coordinate whitening ``x~ = A^{-1/2} x``, ``y~ = A^{-1/2} y``,
      ``c~ = A^{-1/2} c`` reduces identically to ``O(p)`` Laplace divided by
      ``sqrt(det A)``.
    - ``"advection_diffusion"`` (``-Delta G + 2 b . grad G + c0 G = delta``):
      Diagonal exponential gauge ``exp(b . (x - y)) * G_Yukawa(kappa)`` with
      ``kappa = sqrt(|b|^2 + c0)`` reduces identically to ``O(p)`` Yukawa.
    """
    from scipy.special import spherical_in, spherical_kn

    x = np.asarray(targets, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64)
    y = np.asarray(sources, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if c.ndim == 1:
        c = np.broadcast_to(c[None, :], x.shape)

    if pde == "anisotropic_diffusion":
        if aniso_matrix is None:
            raise ValueError("aniso_matrix is required for anisotropic_diffusion")
        a_mat = np.asarray(aniso_matrix, dtype=np.float64)
        eigvals, eigvecs = np.linalg.eigh(a_mat)
        if np.any(eigvals <= 0.0):
            raise ValueError("aniso_matrix must be symmetric positive definite")
        a_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
        det_inv_half = float(1.0 / np.sqrt(np.prod(eigvals)))
        xw = x @ a_inv_half.T
        cw = c @ a_inv_half.T
        yw = y @ a_inv_half.T
        spec_lap = FastBBQOperatorSpec(
            "laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        return det_inv_half * _eval_addthm_numpy_pair(
            xw, cw, yw, np.zeros_like(yw), w, spec_lap, order
        )

    if pde == "advection_diffusion":
        if drift_vec is None:
            raise ValueError("drift_vec is required for advection_diffusion")
        b_vec = np.asarray(drift_vec, dtype=np.float64).reshape(3)
        kap = math.sqrt(float(np.dot(b_vec, b_vec)) + float(param))
        spec_yuk = FastBBQOperatorSpec(
            "yukawa", kap, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        w_scaled = w * np.exp(-(y @ b_vec))
        pot = _eval_addthm_numpy_pair(
            x, c, y, np.zeros_like(y), w_scaled, spec_yuk, order
        )
        return np.exp(x @ b_vec) * pot

    a = x - c
    rx = np.linalg.norm(a, axis=-1)
    safe_rx = np.where(rx > 1e-15, rx, 1.0)
    a_hat = np.where(rx[:, None] > 1e-15, a / safe_rx[:, None], 0.0)
    b = y[None, :, :] - c[:, None, :]
    ry = np.linalg.norm(b, axis=-1)
    inv_ry = 1.0 / np.maximum(ry, 1e-30)
    b_hat = b * inv_ry[:, :, None]
    mu = np.clip(np.sum(a_hat[:, None, :] * b_hat, axis=-1), -1.0, 1.0)
    rho = rx[:, None] * inv_ry

    if pde == "biharmonic":
        acc = np.zeros_like(ry)
        rhol = np.ones_like(rho)
        rho2 = rho * rho
        pl_m2 = np.zeros_like(mu)
        pl_m1 = np.ones_like(mu)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
            elif ell == 1:
                pl = mu
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            acc += rhol * (rho2 / float(2 * ell + 3) - 1.0 / float(2 * ell - 1)) * pl
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
        return (-(ry / (8.0 * math.pi)) * acc) @ w

    if pde == "modified_biharmonic":
        kap = float(param)
        if kap <= 0.0:
            raise ValueError("param (kappa) must be > 0 for modified_biharmonic")
        lap_acc = np.zeros_like(ry)
        yuk_acc = np.zeros_like(ry)
        rhol = np.ones_like(rho)
        pl_m2 = np.zeros_like(mu)
        pl_m1 = np.ones_like(mu)
        pref_y = kap / (2.0 * math.pi * math.pi)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
            elif ell == 1:
                pl = mu
            else:
                pl = ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            lap_acc += rhol * pl
            rg = pref_y * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None]
            yuk_acc += rg * spherical_kn(ell, kap * ry) * pl
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
        g_lap = (1.0 / (4.0 * math.pi)) * inv_ry * lap_acc
        return ((g_lap - yuk_acc) / (kap * kap)) @ w

    raise ValueError(f"Unsupported reducible PDE kind: {pde!r}")


class TargetSpecificBBQ:
    """Per-node ``O(p)`` Target-Specific Addition-Theorem BBQ (Ball + RKE) evaluator.

    Collapses the ``(p + 1)^2`` spherical-harmonic local expansion into a 1D
    ``p + 1`` Legendre recurrence ``P_l(a_hat . b_hat)`` whenever each target
    node ``x_i`` uses its own ball center ``c_i`` (either curvature-safe
    one-sided off-surface centers ``c_i = x_i + r_i n_i`` or patch centers
    ``c_i = c_{b(i)}``), while retaining native-panel compiled C99+OpenMP BBQ
    (Ball + RKE) polar-sinh / sinh-graded quadrature on self and singular
    touching panels (zero surface upsampling of touching panels!) and the
    matched compiled Octree FMM far field.

    Notes
    -----
    **Complexity comparison against shared-ball expansion**:
    For a ball containing ``M`` target nodes and ``N_s`` exterior smooth source
    nodes at expansion order ``p``:

    - :class:`BallLocalExpansionBBQ` (shared ball) costs ``O((N_s + M) p^2)``.
    - :class:`TargetSpecificBBQ` (per-node addition theorem) costs ``O(N_s M p)``.
    - :class:`CompiledQBXBaseline` (``O(p)`` TSQBX) costs ``O(N_{up} M p)`` over
      high-order upsampled touching panels (``N_{up} >> N_{touch}``).

    **Extension to other isotropic and reducible orthonormal sphere bases**:
    Because the Legendre addition theorem holds for every SO(3)-invariant
    orthonormal spherical-harmonic basis, the identical ``O(p)`` 1D summation
    applies directly to biharmonic (``Delta^2 G = delta``), modified biharmonic
    (``(Delta - kappa^2) Delta G = delta``), rotated anisotropic diffusion
    (whitened via ``A^{-1/2}`` to Laplace), and constant-velocity
    advection-diffusion (exponentially rescaled via ``exp(b . (x - y))`` to
    Yukawa); see :func:`eval_reducible_pde_addition_theorem`.
    """

    def __init__(
        self,
        surface: IntrinsicPatchSurface,
        spec: FastBBQOperatorSpec,
        *,
        tol: float = 1e-9,
        ball_order: int | None = None,
        ball_center_mode: BallCenterMode = "off_surface",
        radius_factor: float = 0.16,
        p2l_ratio_cutoff: float | None = None,
        target_ball_centers: np.ndarray | None = None,
        n_threads: int = 0,
        use_compiled: bool = True,
    ) -> None:
        if ball_center_mode not in ("off_surface", "patch_center"):
            raise ValueError(f"Unsupported ball_center_mode: {ball_center_mode!r}")

        t_setup0 = time.perf_counter()
        self.surface = surface
        self.spec = spec
        self.tol = float(tol)
        self.ball_center_mode: BallCenterMode = ball_center_mode
        self.n_threads = int(n_threads)
        self.ball_order = (
            _select_ball_order(tol) if ball_order is None else int(ball_order)
        )
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None
            else float(p2l_ratio_cutoff)
        )

        n_p = surface.n_panels
        q = surface.quad_order
        n_b = surface.n_b
        n_tot = surface.n_nodes
        self.n_balls = n_tot if ball_center_mode == "off_surface" else n_p

        # 1. Matched compiled 3D Octree FMM far-field engine
        self._octree = _CompiledOctreeFarField(
            surface,
            spec,
            tol=tol,
            order_fmm=self.ball_order,
            n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )

        # 2. Quadrature parameters + cached self polar-sinh table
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

        # 4. Leaf-box L2P matrices for fast far-field evaluation
        self._leaf_reg_mats = np.empty(
            (n_p, n_b, (self.ball_order + 1) ** 2), dtype=np.float64
        )
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if self._octree.enabled:
            leaf_c_p = np.ascontiguousarray(
                self._octree.leaf_centers[self._octree.panel_to_leaf],
                dtype=np.float64,
            )
            leaf_r_p = np.full(
                n_p, float(self._octree.leaf_radius), dtype=np.float64
            )
            if lib is not None:
                lib.bbq_eval_reg_basis_balls_f64(
                    n_p,
                    n_b,
                    self.ball_order,
                    spec.kernel_code,
                    float(spec.param),
                    _f64p(leaf_c_p),
                    _f64p(leaf_r_p),
                    _f64p(self._octree._sx),
                    _f64p(self._octree._sy),
                    _f64p(self._octree._sz),
                    _f64p(self._leaf_reg_mats),
                    self.n_threads,
                )
            else:
                for b in range(n_p):
                    lrv, _ = eval_bbq_regular_basis(
                        surface.panel_nodes[b] - leaf_c_p[b][None, :],
                        float(leaf_r_p[b]),
                        self.ball_order,
                        family=spec.family,
                        param=spec.param,
                    )
                    self._leaf_reg_mats[b] = lrv

        # 5. Construct per-target ball centers c_t and radii r_t = ||x_t - c_t||
        nodes = surface.nodes
        if target_ball_centers is not None:
            centers = np.ascontiguousarray(target_ball_centers, dtype=np.float64)
            if centers.shape != (n_tot, 3):
                raise ValueError(
                    f"target_ball_centers must have shape ({n_tot}, 3), "
                    f"got {centers.shape}"
                )
            t_rad = np.linalg.norm(nodes - centers, axis=-1)
        elif ball_center_mode == "patch_center":
            centers = np.repeat(surface.panel_centers, n_b, axis=0)
            t_rad = np.repeat(
                np.maximum(surface.panel_radii, 1e-12), n_b, axis=0
            )
        else:
            # Per-node one-sided off-surface ball centers c_t = x_t + r_t n_t
            r_panel = float(radius_factor) * np.maximum(surface.panel_widths, 1e-12)
            t_rad = np.repeat(r_panel, n_b)
            centers = nodes + t_rad[:, None] * surface.normals

        self._tx = np.ascontiguousarray(nodes[:, 0], dtype=np.float64)
        self._ty = np.ascontiguousarray(nodes[:, 1], dtype=np.float64)
        self._tz = np.ascontiguousarray(nodes[:, 2], dtype=np.float64)
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._t_rad = np.ascontiguousarray(t_rad, dtype=np.float64)

        # 6. Partition List-1 near panels into O(p) addition-theorem panels vs
        #    close singular/near-singular BBQ (Ball + RKE) panels
        p_radii = surface.panel_radii
        p_widths = surface.panel_widths
        p_centers = surface.panel_centers
        aniso_scale = max(1.0, min(surface.metric_anisotropy, 3.5))
        near_filter_mult = 0.65 * self._d_mid_cut * aniso_scale

        ts_pan_by_i: list[list[int]] = [[] for _ in range(n_p)]
        close_pairs_tgt: list[int] = []
        close_pairs_src: list[int] = []
        sm_direct_pairs: list[tuple[int, int]] = []

        for i in range(n_p):
            touch_i = set(surface.touching_neighbors[i])
            c_i_nodes = centers[i * n_b : (i + 1) * n_b]
            r_i_max = float(np.max(t_rad[i * n_b : (i + 1) * n_b]))
            ri_pan = float(p_radii[i])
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
                if j not in touch_i:
                    if ball_center_mode == "patch_center":
                        lb_min = c_dist - float(p_radii[j])
                        if (
                            lb_min > 0.0
                            and (ri_pan / lb_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                        d_min = float(
                            np.min(
                                np.linalg.norm(
                                    surface.panel_nodes[j] - p_centers[i][None, :],
                                    axis=-1,
                                )
                            )
                        )
                        if d_min > 0.0 and (ri_pan / d_min) <= self.p2l_ratio_cutoff:
                            ts_pan_by_i[i].append(j)
                            continue
                    else:
                        # Worst-case lower bound on ||y - c_t|| for t in patch i,
                        # y in patch j: c_dist - (ri_pan + r_i_max) - r_j
                        lb_min = c_dist - (ri_pan + r_i_max) - float(p_radii[j])
                        if (
                            lb_min > 0.0
                            and (r_i_max / lb_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                        # Exact min distance between c_t (n_b) and panel_nodes[j]
                        nodes_j = surface.panel_nodes[j]
                        diff_cj = c_i_nodes[:, None, :] - nodes_j[None, :, :]
                        d_min = float(np.min(np.linalg.norm(diff_cj, axis=-1)))
                        if (
                            d_min > 0.0
                            and (r_i_max / d_min) <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue

                hj = float(p_widths[j])
                gap_lb = c_dist - ri_pan - float(p_radii[j])
                if (j not in touch_i) and gap_lb > near_filter_mult * hj:
                    sm_direct_pairs.append((i, j))
                else:
                    close_pairs_tgt.append(i)
                    close_pairs_src.append(j)

        # Expand per-patch addition-theorem panel lists into per-target CSR
        ts_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        ts_src_list: list[int] = []
        for i in range(n_p):
            lst = ts_pan_by_i[i]
            for a in range(n_b):
                t_idx = i * n_b + a
                ts_src_list.extend(lst)
                ts_ptr[t_idx + 1] = len(ts_src_list)
        self._ts_ptr = ts_ptr
        self._ts_src = np.ascontiguousarray(ts_src_list, dtype=np.int32)
        self._n_ts_panel_pairs = sum(len(lst) for lst in ts_pan_by_i)

        # Closest-point classification on close touching/near-singular pairs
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
            (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
            + n_tot * 4
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_runtime_near_kernel_evals: int = 0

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
        """Apply ``alpha*I + beta*D + gamma*S`` via ``O(p)`` Target-Specific BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None

        bc = complex(self.spec.beta_dl)
        gc = complex(self.spec.gamma_sl)
        sw = dens * surf.quad_weights
        dens_pan = dens.reshape(n_p, n_b)
        mid_sw = self._upsample_density_mid(dens_pan).ravel()

        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None
        ke_counter = np.zeros(1, dtype=np.int64)

        # 1. Far-field octree FMM + leaf L2P
        t_far0 = time.perf_counter()
        if self._octree.enabled:
            leaf_lr, leaf_li = self._octree.compute_leaf_locals(dens, n_threads=nt)
            if not is_cplx:
                l_pan = np.ascontiguousarray(
                    leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    _loopty_bbq_l2p_add_f64(
                        n_p,
                        n_b,
                        self._octree.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(l_pan),
                        _f64p(out_r),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, l_pan
                    ).ravel()
            else:
                assert leaf_li is not None and out_i is not None
                lr_p = np.ascontiguousarray(
                    leaf_lr[self._octree.panel_to_leaf], dtype=np.float64
                )
                li_p = np.ascontiguousarray(
                    leaf_li[self._octree.panel_to_leaf], dtype=np.float64
                )
                if lib is not None:
                    _loopty_bbq_l2p_add_c128(
                        n_p,
                        n_b,
                        self._octree.n_modes,
                        _f64p(self._leaf_reg_mats),
                        _f64p(lr_p),
                        _f64p(li_p),
                        _f64p(out_r),
                        _f64p(out_i),
                        nt,
                    )
                else:
                    out_r += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, lr_p
                    ).ravel()
                    out_i += np.einsum(
                        "pbm,pm->pb", self._leaf_reg_mats, li_p
                    ).ravel()
        far_ms = (time.perf_counter() - t_far0) * 1e3

        # 2. O(p) Target-Specific Addition-Theorem summation on near exterior panels
        t_ts0 = time.perf_counter()
        if self._ts_src.size > 0:
            if not is_cplx:
                sw_r = np.ascontiguousarray(sw, dtype=np.float64)
                if lib is not None:
                    lib.bbq_target_specific_addthm_f64(
                        n_tot,
                        n_b,
                        self.ball_order,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._cx),
                        _f64p(self._cy),
                        _f64p(self._cz),
                        _i32p(self._ts_ptr),
                        _i32p(self._ts_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                else:
                    centers_all = np.column_stack([self._cx, self._cy, self._cz])
                    for i in range(n_p):
                        ps = int(self._ts_ptr[i * n_b])
                        pe = int(self._ts_ptr[i * n_b + 1])
                        if ps >= pe:
                            continue
                        src_pans = self._ts_src[ps:pe]
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_w = sw_r.reshape(n_p, n_b)[src_pans].ravel()
                        val_i = _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            s_pts,
                            s_nrm,
                            s_w,
                            self.spec,
                            self.ball_order,
                        )
                        out_r[i * n_b : (i + 1) * n_b] += np.real(val_i)
                        ke_counter[0] += n_b * len(s_w)
            else:
                assert out_i is not None
                sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
                sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
                sw_im = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
                if lib is not None and self.spec.family == "helmholtz":
                    lib.bbq_target_specific_addthm_c128(
                        n_tot,
                        n_b,
                        self.ball_order,
                        float(self.spec.param),
                        float(bc.real),
                        float(bc.imag),
                        float(gc.real),
                        float(gc.imag),
                        _f64p(self._tx),
                        _f64p(self._ty),
                        _f64p(self._tz),
                        _f64p(self._cx),
                        _f64p(self._cy),
                        _f64p(self._cz),
                        _i32p(self._ts_ptr),
                        _i32p(self._ts_src),
                        _f64p(self._octree._sx),
                        _f64p(self._octree._sy),
                        _f64p(self._octree._sz),
                        _f64p(self._octree._snx),
                        _f64p(self._octree._sny),
                        _f64p(self._octree._snz),
                        _f64p(sw_r),
                        _f64p(sw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                else:
                    centers_all = np.column_stack([self._cx, self._cy, self._cz])
                    for i in range(n_p):
                        ps = int(self._ts_ptr[i * n_b])
                        pe = int(self._ts_ptr[i * n_b + 1])
                        if ps >= pe:
                            continue
                        src_pans = self._ts_src[ps:pe]
                        s_pts = surf.panel_nodes[src_pans].reshape(-1, 3)
                        s_nrm = surf.panel_normals[src_pans].reshape(-1, 3)
                        s_w = sw_c.reshape(n_p, n_b)[src_pans].ravel()
                        val_i = _eval_addthm_numpy_pair(
                            surf.panel_nodes[i],
                            centers_all[i * n_b : (i + 1) * n_b],
                            s_pts,
                            s_nrm,
                            s_w,
                            self.spec,
                            self.ball_order,
                        )
                        out_r[i * n_b : (i + 1) * n_b] += np.real(val_i)
                        out_i[i * n_b : (i + 1) * n_b] += np.imag(val_i)
                        ke_counter[0] += n_b * len(s_w)
        ts_ms = (time.perf_counter() - t_ts0) * 1e3

        # 3. Matrix-free compiled BBQ (Ball + RKE) self + touching singular rules
        t_sing0 = time.perf_counter()
        st = self._self_table
        if not is_cplx:
            d_r = np.ascontiguousarray(dens, dtype=np.float64)
            sw_r = np.ascontiguousarray(sw, dtype=np.float64)
            msw_r = np.ascontiguousarray(mid_sw, dtype=np.float64)
            if lib is not None:
                lib.bbq_self_apply_f64(
                    n_p,
                    surf.quad_order,
                    st.n_tris,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    float(bc.real),
                    float(gc.real),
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
                ke_counter[0] += int(n_p * st.all_w_tri.size)
                if self._sinh_tgt_loc.size > 0:
                    lib.bbq_touching_sinh_apply_f64(
                        n_p,
                        surf.quad_order,
                        self._n_sinh,
                        self._sinh_pw,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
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
                        _i64p(ke_counter),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        self._m_mid,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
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
                        _f64p(out_r),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._sm_tgt_loc.size > 0:
                    _loopty_bbq_smooth_rows_apply_f64(
                        n_p,
                        n_b,
                        n_b,
                        self.spec.kernel_code,
                        float(self.spec.param),
                        float(bc.real),
                        float(gc.real),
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
                        _i64p(ke_counter),
                        nt,
                    )
            else:
                BallLocalExpansionBBQ._singular_numpy(
                    self, d_r, out_r, None  # type: ignore[arg-type]
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
            alpha_r = float(complex(self.spec.alpha).real)
            if alpha_r != 0.0:
                out_r += alpha_r * d_r
            res: np.ndarray = out_r
        else:
            assert out_i is not None
            d_c = np.ascontiguousarray(dens, dtype=np.complex128)
            d_r = np.ascontiguousarray(d_c.real, dtype=np.float64)
            d_im = np.ascontiguousarray(d_c.imag, dtype=np.float64)
            sw_c = np.ascontiguousarray(sw, dtype=np.complex128)
            sw_r = np.ascontiguousarray(sw_c.real, dtype=np.float64)
            sw_im = np.ascontiguousarray(sw_c.imag, dtype=np.float64)
            msw_c = np.ascontiguousarray(mid_sw, dtype=np.complex128)
            msw_r = np.ascontiguousarray(msw_c.real, dtype=np.float64)
            msw_im = np.ascontiguousarray(msw_c.imag, dtype=np.float64)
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
                    _f64p(d_im),
                    _f64p(out_r),
                    _f64p(out_i),
                    nt,
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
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
                        _f64p(d_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
                if self._mid_tgt_loc.size > 0:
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
                        _f64p(msw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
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
                        _f64p(sw_im),
                        _f64p(out_r),
                        _f64p(out_i),
                        _i64p(ke_counter),
                        nt,
                    )
            else:
                BallLocalExpansionBBQ._singular_numpy(
                    self, d_c, out_r, out_i  # type: ignore[arg-type]
                )
                ke_counter[0] += int(n_p * st.all_w_tri.size)
            res = out_r + 1j * out_i
            alpha_c = complex(self.spec.alpha)
            if alpha_c != 0.0:
                res = res + alpha_c * d_c

        sing_ms = (time.perf_counter() - t_sing0) * 1e3
        total_ms = (time.perf_counter() - t_all0) * 1e3
        ke_val = int(ke_counter[0])
        self.total_runtime_near_kernel_evals += ke_val
        self.last_stats = FastBBQApplyStats(
            method=f"target_specific_{self.ball_center_mode}",
            setup_ms=self.setup_ms,
            apply_ms=total_ms,
            far_apply_ms=far_ms,
            p2l_apply_ms=ts_ms,
            l2p_apply_ms=0.0,
            singular_apply_ms=sing_ms,
            near_apply_ms=ts_ms + sing_ms,
            runtime_near_kernel_evals=ke_val,
            runtime_far_kernel_evals=0,
            n_balls=self.n_balls,
            ball_order=self.ball_order,
            n_modes=self.ball_order + 1,
            storage_floats=self.storage_floats,
            storage_mb=self.storage_floats * 8.0 / (1024.0 * 1024.0),
        )
        return res
