# SPDX-License-Identifier: MIT
"""Target-specific O(p) addition-theorem BBQ evaluator and reducible PDEs."""

from __future__ import annotations

import math
import time

import numpy as np

from volumential.fmm.bbq_fast_eval._backend import _get_bbq_fast_lib
from volumential.fmm.bbq_fast_eval.ball_local import _BBQMatrixFreeBase
from volumential.fmm.bbq_fast_eval.specs import (
    BallCenterMode,
    FastBBQApplyStats,
    FastBBQOperatorSpec,
    ReduciblePDEKind,
)
from volumential.fmm.compressed_bbq import IntrinsicPatchSurface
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

    Supports ``"biharmonic"``, ``"modified_biharmonic"``,
    ``"anisotropic_diffusion"``, and ``"advection_diffusion"``.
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
        eigvals, eigvecs = np.linalg.eigh(np.asarray(aniso_matrix, dtype=np.float64))
        if np.any(eigvals <= 0.0):
            raise ValueError("aniso_matrix must be symmetric positive definite")
        a_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
        spec_lap = FastBBQOperatorSpec(
            "laplace", 0.0, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        return float(1.0 / np.sqrt(np.prod(eigvals))) * _eval_addthm_numpy_pair(
            x @ a_inv_half.T,
            c @ a_inv_half.T,
            y @ a_inv_half.T,
            np.zeros_like(y),
            w,
            spec_lap,
            order,
        )

    if pde == "advection_diffusion":
        if drift_vec is None:
            raise ValueError("drift_vec is required for advection_diffusion")
        b_vec = np.asarray(drift_vec, dtype=np.float64).reshape(3)
        kap = math.sqrt(float(np.dot(b_vec, b_vec)) + float(param))
        spec_yuk = FastBBQOperatorSpec(
            "yukawa", kap, alpha=0.0, beta_dl=0.0, gamma_sl=1.0
        )
        return np.exp(x @ b_vec) * _eval_addthm_numpy_pair(
            x, c, y, np.zeros_like(y), w * np.exp(-(y @ b_vec)), spec_yuk, order
        )

    a = x - c
    rx = np.linalg.norm(a, axis=-1)
    a_hat = np.where(
        rx[:, None] > 1e-15, a / np.where(rx > 1e-15, rx, 1.0)[:, None], 0.0
    )
    b = y[None, :, :] - c[:, None, :]
    ry = np.linalg.norm(b, axis=-1)
    inv_ry = 1.0 / np.maximum(ry, 1e-30)
    mu = np.clip(
        np.sum(a_hat[:, None, :] * (b * inv_ry[:, :, None]), axis=-1), -1.0, 1.0
    )
    rho = rx[:, None] * inv_ry

    if pde not in ("biharmonic", "modified_biharmonic"):
        raise ValueError(f"Unsupported reducible PDE kind: {pde!r}")
    if pde == "modified_biharmonic" and float(param) <= 0.0:
        raise ValueError("param (kappa) must be > 0 for modified_biharmonic")

    kap = float(param)
    pref_y = kap / (2.0 * math.pi * math.pi)
    acc = np.zeros_like(ry)
    yuk_acc = np.zeros_like(ry)
    rhol, rho2 = np.ones_like(rho), rho * rho
    pl_m2, pl_m1 = np.zeros_like(mu), np.ones_like(mu)
    for ell in range(order + 1):
        pl = (
            np.ones_like(mu)
            if ell == 0
            else (
                mu
                if ell == 1
                else ((2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2) / float(ell)
            )
        )
        if pde == "biharmonic":
            acc += rhol * (rho2 / float(2 * ell + 3) - 1.0 / float(2 * ell - 1)) * pl
        else:
            acc += rhol * pl
            yuk_acc += (
                (pref_y * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None])
                * spherical_kn(ell, kap * ry)
                * pl
            )
        rhol = rhol * rho
        pl_m2, pl_m1 = pl_m1, pl
    if pde == "biharmonic":
        return (-(ry / (8.0 * math.pi)) * acc) @ w
    return (((1.0 / (4.0 * math.pi)) * inv_ry * acc - yuk_acc) / (kap * kap)) @ w


class TargetSpecificBBQ(_BBQMatrixFreeBase):
    """Per-node ``O(p)`` Target-Specific Addition-Theorem BBQ evaluator."""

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
        self.ball_center_mode: BallCenterMode = ball_center_mode
        lib = self._init_matrix_free_common(
            surface,
            spec,
            tol=tol,
            ball_order=ball_order,
            p2l_ratio_cutoff=p2l_ratio_cutoff,
            n_threads=n_threads,
            use_compiled=use_compiled,
        )
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        self.n_balls = n_tot if ball_center_mode == "off_surface" else n_p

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
            t_rad = np.repeat(np.maximum(surface.panel_radii, 1e-12), n_b, axis=0)
        else:
            t_rad = np.repeat(
                float(radius_factor) * np.maximum(surface.panel_widths, 1e-12), n_b
            )
            centers = nodes + t_rad[:, None] * surface.normals

        self._tx, self._ty, self._tz = (
            self._octree._sx,
            self._octree._sy,
            self._octree._sz,
        )
        self._cx = np.ascontiguousarray(centers[:, 0], dtype=np.float64)
        self._cy = np.ascontiguousarray(centers[:, 1], dtype=np.float64)
        self._cz = np.ascontiguousarray(centers[:, 2], dtype=np.float64)
        self._t_rad = np.ascontiguousarray(t_rad, dtype=np.float64)

        near_filter = (
            0.65 * self._d_mid_cut * max(1.0, min(surface.metric_anisotropy, 3.5))
        )
        ts_pan_by_i: list[list[int]] = [[] for _ in range(n_p)]
        close_tgt: list[int] = []
        close_src: list[int] = []
        sm_direct: list[tuple[int, int]] = []

        for i in range(n_p):
            touch_i = set(surface.touching_neighbors[i])
            c_i_nodes = centers[i * n_b : (i + 1) * n_b]
            r_i_max, ri_pan = (
                float(np.max(t_rad[i * n_b : (i + 1) * n_b])),
                float(surface.panel_radii[i]),
            )
            near_i = self._octree.near_panels[i]
            c_dists = (
                np.linalg.norm(
                    surface.panel_centers[np.asarray(near_i, dtype=np.int32)]
                    - surface.panel_centers[i][None, :],
                    axis=-1,
                )
                if near_i
                else np.empty(0)
            )
            for idx_n, j in enumerate(near_i):
                c_dist, rj = float(c_dists[idx_n]), float(surface.panel_radii[j])
                if j not in touch_i:
                    if ball_center_mode == "patch_center":
                        lb, r_num = c_dist - rj, ri_pan
                        if (lb > 0.0 and r_num / lb <= self.p2l_ratio_cutoff) or (
                            (
                                dm := float(
                                    np.min(
                                        np.linalg.norm(
                                            surface.panel_nodes[j]
                                            - surface.panel_centers[i][None, :],
                                            axis=-1,
                                        )
                                    )
                                )
                            )
                            > 0.0
                            and r_num / dm <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                    else:
                        lb, r_num = c_dist - (ri_pan + r_i_max) - rj, r_i_max
                        if (lb > 0.0 and r_num / lb <= self.p2l_ratio_cutoff) or (
                            (
                                dm := float(
                                    np.min(
                                        np.linalg.norm(
                                            c_i_nodes[:, None, :]
                                            - surface.panel_nodes[j][None, :, :],
                                            axis=-1,
                                        )
                                    )
                                )
                            )
                            > 0.0
                            and r_num / dm <= self.p2l_ratio_cutoff
                        ):
                            ts_pan_by_i[i].append(j)
                            continue
                if (j not in touch_i) and (
                    c_dist - ri_pan - rj
                ) > near_filter * float(surface.panel_widths[j]):
                    sm_direct.append((i, j))
                else:
                    close_tgt.append(i)
                    close_src.append(j)

        ts_ptr = np.zeros(n_tot + 1, dtype=np.int32)
        ts_src: list[int] = []
        for i in range(n_p):
            lst = ts_pan_by_i[i]
            for a in range(n_b):
                ts_src.extend(lst)
                ts_ptr[i * n_b + a + 1] = len(ts_src)
        self._ts_ptr, self._ts_src = (
            ts_ptr,
            np.ascontiguousarray(ts_src, dtype=np.int32),
        )
        self._n_ts_panel_pairs = sum(len(lst) for lst in ts_pan_by_i)
        self._pack_close_pairs(lib, close_tgt, close_src, sm_direct)

        self.storage_floats = int(
            (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats
            + self._mid_weights.size * 7
            + n_tot * 4
        )
        self.setup_ms = (time.perf_counter() - t_setup0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_runtime_near_kernel_evals: int = 0

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via ``O(p)`` Target-Specific BBQ."""
        t_all0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_cplx = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        sw = dens * surf.quad_weights
        out_r = np.zeros(n_tot, dtype=np.float64)
        out_i = np.zeros(n_tot, dtype=np.float64) if is_cplx else None
        ke_counter = np.zeros(1, dtype=np.int64)

        far_ms = self._apply_far_l2p(dens, out_r, out_i, lib, nt)

        t_ts0 = time.perf_counter()
        if self._ts_src.size > 0:
            bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
            if lib is not None and (not is_cplx or self.spec.family == "helmholtz"):
                dt = np.complex128 if is_cplx else np.float64
                out_ts = np.zeros(n_tot, dtype=dt) if is_cplx else out_r
                lib.target_specific_addthm(
                    self.ball_order,
                    self.spec.kernel_code,
                    float(self.spec.param),
                    bc if is_cplx else float(bc.real),
                    gc if is_cplx else float(gc.real),
                    self._tx,
                    self._ty,
                    self._tz,
                    self._cx,
                    self._cy,
                    self._cz,
                    self._ts_ptr,
                    self._ts_src,
                    self._octree._sx2,
                    self._octree._sy2,
                    self._octree._sz2,
                    self._octree._snx2,
                    self._octree._sny2,
                    self._octree._snz2,
                    sw.astype(dt, copy=False).reshape(n_p, n_b),
                    out_ts,
                    ke_counter,
                    nt,
                )
                if is_cplx and out_i is not None:
                    out_r += out_ts.real
                    out_i += out_ts.imag
            else:
                centers_all = np.column_stack([self._cx, self._cy, self._cz])
                sw_pan = sw.astype(
                    np.complex128 if is_cplx else np.float64, copy=False
                ).reshape(n_p, n_b)
                for i in range(n_p):
                    ps, pe = (
                        int(self._ts_ptr[i * n_b]),
                        int(self._ts_ptr[i * n_b + 1]),
                    )
                    if ps >= pe:
                        continue
                    src_pans = self._ts_src[ps:pe]
                    s_w = sw_pan[src_pans].ravel()
                    val_i = _eval_addthm_numpy_pair(
                        surf.panel_nodes[i],
                        centers_all[i * n_b : (i + 1) * n_b],
                        surf.panel_nodes[src_pans].reshape(-1, 3),
                        surf.panel_normals[src_pans].reshape(-1, 3),
                        s_w,
                        self.spec,
                        self.ball_order,
                    )
                    out_r[i * n_b : (i + 1) * n_b] += np.real(val_i)
                    if is_cplx and out_i is not None:
                        out_i[i * n_b : (i + 1) * n_b] += np.imag(val_i)
                    ke_counter[0] += n_b * len(s_w)
        ts_ms = (time.perf_counter() - t_ts0) * 1e3

        sing_ms = self._apply_singular_rules(
            dens, sw, out_r, out_i, ke_counter, lib, nt
        )
        alpha_c = complex(self.spec.alpha)
        if is_cplx and out_i is not None:
            res: np.ndarray = out_r + 1j * out_i
            if alpha_c != 0.0:
                res = res + alpha_c * dens.astype(np.complex128, copy=False)
        else:
            if alpha_c.real != 0.0:
                out_r += float(alpha_c.real) * dens.astype(np.float64, copy=False)
            res = out_r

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
