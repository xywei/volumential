# SPDX-License-Identifier: MIT
"""Matrix-free BBQ base, BallLocal, TargetSpecific, and CompiledQBX evaluators."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from volumential.fmm._bie_common.dispatch import as_f64, as_i32
from volumential.fmm._bie_common.quadrature import cached_leggauss
from volumential.fmm.bbq_fast_eval._backend import (
    _apply_smooth_rows_rc,
    _barycentric_weights_1d,
    _build_panel_upsampling_geometry,
    _build_self_polar_sinh_table,
    _can_use_compiled,
    _get_bbq_fast_lib,
    _loopty_l2p_add,
    _select_ball_order,
    _select_quadrature_params,
)
from volumential.fmm.bbq_fast_eval._octree_fmm import _CompiledOctreeFarField
from volumential.fmm.bbq_fast_eval.specs import (
    BallCenterMode,
    FastBBQApplyStats,
    FastBBQOperatorSpec,
    ReduciblePDEKind,
)
from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    IntrinsicPatchSurface,
    closest_point_on_patch_batch,
    eval_bbq_outgoing_and_grad,
    eval_bbq_regular_basis,
    eval_windowed_kernel,
)
from volumential.kernels.greens import eval_addition_theorem_layer_3d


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


def _init_out_alpha(
    n_tot: int, dens: np.ndarray, alpha: complex | float, is_c: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Allocate ``(out_r, out_i)`` initialized to ``alpha * dens``."""
    out_r, out_i = np.zeros(n_tot), (np.zeros(n_tot) if is_c else None)
    ac = complex(alpha)
    if abs(ac) > 0.0:
        if is_c and out_i is not None:
            vc = dens.astype(np.complex128, copy=False) * ac
            out_r[:], out_i[:] = vc.real, vc.imag
        else:
            out_r[:] = dens.astype(np.float64, copy=False) * ac.real
    return out_r, out_i


def _add_rc(
    out_r: np.ndarray, out_i: np.ndarray | None, val: np.ndarray,
    sl: slice | None = None,
) -> None:
    """Accumulate real or complex ``val`` into ``(out_r, out_i)``."""
    s = slice(None) if sl is None else sl
    out_r[s] += np.real(val)
    if out_i is not None:
        out_i[s] += np.imag(val)


def _eval_addthm_numpy_pair(
    targets: np.ndarray, centers: np.ndarray, sources: np.ndarray,
    src_normals: np.ndarray, src_weights: np.ndarray,
    spec: FastBBQOperatorSpec, order: int,
) -> np.ndarray:
    """Pure-NumPy ``O(p)`` Legendre addition-theorem fallback evaluator."""
    return eval_addition_theorem_layer_3d(
        targets, centers, sources, src_normals, src_weights,
        family=spec.family, param=float(spec.param),
        beta_dl=spec.beta_dl, gamma_sl=spec.gamma_sl,
        order=order, is_complex=spec.is_complex,
    )


def eval_reducible_pde_addition_theorem(
    targets: np.ndarray, centers: np.ndarray, sources: np.ndarray,
    weights: np.ndarray, *, pde: ReduciblePDEKind, order: int = 14,
    param: float = 2.0, aniso_matrix: np.ndarray | None = None,
    drift_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate ``O(p)`` Legendre addition-theorem sums for reducible 3D PDEs."""
    from scipy.special import spherical_in, spherical_kn

    x, c, y = (np.asarray(a, float) for a in (targets, centers, sources))
    w = np.asarray(weights, float).reshape(-1)
    if c.ndim == 1:
        c = np.broadcast_to(c[None], x.shape)
    if pde == "anisotropic_diffusion":
        if aniso_matrix is None:
            raise ValueError("aniso_matrix is required for anisotropic_diffusion")
        ev, eq = np.linalg.eigh(np.asarray(aniso_matrix, float))
        if np.any(ev <= 0.0):
            raise ValueError("aniso_matrix must be symmetric positive definite")
        aih = (eq * (1.0 / np.sqrt(ev))[None]) @ eq.T
        return float(1.0 / np.sqrt(np.prod(ev))) * _eval_addthm_numpy_pair(
            x @ aih.T, c @ aih.T, y @ aih.T, np.zeros_like(y), w,
            FastBBQOperatorSpec("laplace", 0.0, 0.0, 0.0, 1.0), order,
        )
    if pde == "advection_diffusion":
        if drift_vec is None:
            raise ValueError("drift_vec is required for advection_diffusion")
        bv = np.asarray(drift_vec, float).reshape(3)
        kap = math.sqrt(float(np.dot(bv, bv)) + float(param))
        return np.exp(x @ bv) * _eval_addthm_numpy_pair(
            x, c, y, np.zeros_like(y), w * np.exp(-(y @ bv)),
            FastBBQOperatorSpec("yukawa", kap, 0.0, 0.0, 1.0), order,
        )
    if pde not in ("biharmonic", "modified_biharmonic"):
        raise ValueError(f"Unsupported reducible PDE kind: {pde!r}")
    if pde == "modified_biharmonic" and float(param) <= 0.0:
        raise ValueError("param (kappa) must be > 0 for modified_biharmonic")
    a, b = x - c, y[None] - c[:, None]
    rx, ry = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ahat = np.where(rx[:, None] > 1e-15, a / np.maximum(rx, 1e-15)[:, None], 0.0)
    iry = 1.0 / np.maximum(ry, 1e-30)
    mu = np.clip(np.sum(ahat[:, None] * (b * iry[:, :, None]), axis=-1), -1.0, 1.0)
    rho, kap = rx[:, None] * iry, float(param)
    pref_y = kap / (2.0 * math.pi**2)
    acc, yacc = np.zeros_like(ry), np.zeros_like(ry)
    rl, r2 = np.ones_like(rho), rho * rho
    pm2, pm1 = np.zeros_like(mu), np.ones_like(mu)
    for ell in range(order + 1):
        pl = (
            np.ones_like(mu) if ell == 0 else (
                mu if ell == 1
                else ((2 * ell - 1) * mu * pm1 - (ell - 1) * pm2) / float(ell)
            )
        )
        if pde == "biharmonic":
            acc += rl * (r2 / (2 * ell + 3) - 1.0 / (2 * ell - 1)) * pl
        else:
            acc += rl * pl
            yacc += (
                (pref_y * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None])
                * spherical_kn(ell, kap * ry) * pl
            )
        rl, pm2, pm1 = rl * rho, pm1, pl
    if pde == "biharmonic":
        return (-(ry / (8.0 * math.pi)) * acc) @ w
    return (((1.0 / (4.0 * math.pi)) * iry * acc - yacc) / (kap * kap)) @ w


def _iter_active_layers(
    spec: FastBBQOperatorSpec, is_c: bool
) -> list[tuple[Any, Literal["single", "double"]]]:
    """Return active ``(coeff, layer_kind)`` pairs for pure-NumPy fallbacks."""
    out: list[tuple[Any, Literal["single", "double"]]] = []
    for raw, kind in ((spec.beta_dl, "double"), (spec.gamma_sl, "single")):
        c = complex(raw)
        if abs(c) > 0.0:
            out.append((c if is_c else c.real, kind))  # type: ignore[arg-type]
    return out


class _BBQMatrixFreeBase:
    """Shared octree, upsampling, closest-point, and singular-rule BBQ base."""

    def _init_octree_leaf_reg(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float, order: int | None, cache_m2l: bool = False,
        build_leaf_reg: bool = True, n_threads: int = 0, use_compiled: bool = True,
    ) -> Any:
        """Initialize octree far field and leaf regular basis matrices."""
        self.surface, self.spec, self.tol = surface, spec, float(tol)
        self.n_threads = int(n_threads)
        self.ball_order = _select_ball_order(tol) if order is None else int(order)
        self.n_modes = (self.ball_order + 1) ** 2
        self.use_compiled = _can_use_compiled(
            surface, self.ball_order, bool(use_compiled)
        )
        self._octree = _CompiledOctreeFarField(
            surface, spec, tol=tol, order_fmm=self.ball_order,
            cache_m2l=cache_m2l, n_threads=self.n_threads,
            use_compiled=self.use_compiled,
        )
        n_p, n_b = surface.n_panels, surface.n_b
        self._leaf_reg_mats = np.empty((n_p, n_b, self.n_modes))
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        if build_leaf_reg and self._octree.enabled:
            self._eval_reg_mats_into(
                lib, as_f64(self._octree.leaf_centers[self._octree.panel_to_leaf]),
                np.full(n_p, float(self._octree.leaf_radius)), self._leaf_reg_mats,
            )
        return lib

    def _init_matrix_free_common(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float, ball_order: int | None, p2l_ratio_cutoff: float | None = None,
        cache_m2l: bool = False, build_leaf_reg: bool = True,
        build_mid_flat: bool = True, n_threads: int = 0, use_compiled: bool = True,
    ) -> Any:
        """Initialize octree, polar-sinh/mid-upsampling tables, and leaf L2P."""
        lib = self._init_octree_leaf_reg(
            surface, spec, tol=tol, order=ball_order, cache_m2l=cache_m2l,
            build_leaf_reg=build_leaf_reg, n_threads=n_threads,
            use_compiled=use_compiled,
        )
        self.p2l_ratio_cutoff = (
            (0.35 if tol <= 5e-9 else 0.42)
            if p2l_ratio_cutoff is None else float(p2l_ratio_cutoff)
        )
        q = surface.quad_order
        (
            self._n_rad, self._n_ang, self._psi_pw, self._n_sinh,
            self._sinh_pw, self._d_sinh_cut, self._d_mid_cut,
        ) = _select_quadrature_params(surface, tol)
        self._self_table = _build_self_polar_sinh_table(
            q, self._n_rad, self._n_ang, self._psi_pw
        )
        self._bary_w = _barycentric_weights_1d(surface.gl_x)
        self._gl_n, self._gw_n = (as_f64(a) for a in cached_leggauss(self._n_sinh))
        self._q_mid = q + (6 if tol <= 5e-8 else 4)
        self._m_mid = self._q_mid**2
        self._mid_l1d, mn, mnrm, mw = _build_panel_upsampling_geometry(
            surface, self._q_mid
        )
        self._mid_nodes, self._mid_nrms, self._mid_weights = mn, mnrm, as_f64(mw)
        self._mid_src6: tuple[np.ndarray, ...] = (
            (*(as_f64(mn[:, :, a].ravel()) for a in range(3)),
             *(as_f64(mnrm[:, :, a].ravel()) for a in range(3)))
            if build_mid_flat else (np.empty(0),) * 6
        )
        return lib

    def _eval_reg_mats_into(
        self, lib: Any, centers: np.ndarray, radii: np.ndarray, out: np.ndarray
    ) -> None:
        """Populate ``(n_p, n_b, n_modes)`` regular basis matrices for all panels."""
        if lib is not None:
            lib.eval_reg_basis_balls(
                self.ball_order, self.spec.kernel_code, float(self.spec.param),
                centers, radii, self._octree._s_src6[:3], out, self.n_threads,
            )
            return
        for b in range(self.surface.n_panels):
            out[b] = eval_bbq_regular_basis(
                self.surface.panel_nodes[b] - centers[b][None], float(radii[b]),
                self.ball_order, family=self.spec.family, param=self.spec.param,
            )[0]

    def _pack_close_pairs(
        self, lib: Any, close_tgt: list[int], close_src: list[int],
        sm_direct_pairs: list[tuple[int, int]],
    ) -> None:
        """Classify close pairs via closest-point Newton and pack near CSR."""
        surf, n_cp = self.surface, len(close_tgt)
        n_p, q, n_b = surf.n_panels, surf.quad_order, surf.n_b
        cp_tgt, cp_src = as_i32(close_tgt), as_i32(close_src)
        u0, v0, dist, dl = (np.empty((n_cp, n_b)) for _ in range(4))
        if n_cp > 0:
            if lib is not None:
                lib.closest_point_pairs(
                    q, 8, surf.gl_x, self._bary_w, cp_tgt, cp_src,
                    surf.panel_nodes, (u0, v0, dist, dl), self.n_threads,
                )
            else:
                for p in range(n_cp):
                    u0[p], v0[p], dist[p], dl[p] = closest_point_on_patch_batch(
                        surf.panel_nodes[close_tgt[p]],
                        surf.panel_nodes[close_src[p]], surf.gl_x, n_iter=8,
                    )
        if sm_direct_pairs:
            sd = np.asarray(sm_direct_pairs, np.int32)
            sdi, sdj = np.repeat(sd[:, 0], n_b), np.repeat(sd[:, 1], n_b)
            sda = np.tile(np.arange(n_b, dtype=np.int32), len(sm_direct_pairs))
        else:
            sdi = sdj = sda = np.empty(0, np.int32)
        if n_cp > 0:
            pig = np.broadcast_to(cp_tgt[:, None], (n_cp, n_b))
            pjg = np.broadcast_to(cp_src[:, None], (n_cp, n_b))
            nag = np.broadcast_to(np.arange(n_b, dtype=np.int32)[None], (n_cp, n_b))
            msm = dl >= self._d_mid_cut
            mmid, msh = (~msm) & (dl >= self._d_sinh_cut), dl < self._d_sinh_cut
            smi, smj, sma = (
                np.concatenate([sdi, pig[msm]]), np.concatenate([sdj, pjg[msm]]),
                np.concatenate([sda, nag[msm]]),
            )
            mi, mj, ma = pig[mmid], pjg[mmid], nag[mmid]
            shi, shj, sha = pig[msh], pjg[msh], nag[msh]
            shu, shv, shd = u0[msh], v0[msh], np.maximum(dl[msh], 1e-6)
        else:
            smi, smj, sma = sdi, sdj, sda
            mi = mj = ma = shi = shj = sha = np.empty(0, np.int32)
            shu = shv = shd = np.empty(0)
        sh_p, sh_v = _pack_csr_rows_generic(n_p, shi, sha, shj, shu, shv, shd)
        m_p, m_v = _pack_csr_rows_generic(n_p, mi, ma, mj)
        s_p, s_v = _pack_csr_rows_generic(n_p, smi, sma, smj)
        self._near_csrs = ((sh_p, *sh_v), (m_p, *m_v), (s_p, *s_v))

    def _upsample_density(
        self, dens_pan: np.ndarray, l1d: np.ndarray, weights: np.ndarray
    ) -> np.ndarray:
        """Separably upsample patch density via BLAS and scale by weights."""
        n_p, q = self.surface.n_panels, self.surface.quad_order
        tmp = np.matmul(l1d[None], dens_pan.reshape(n_p, q, q))
        return np.matmul(tmp, l1d.T[None]).reshape(n_p, weights.shape[1]) * weights

    def _apply_far_l2p(
        self, dens: np.ndarray, out_r: np.ndarray, out_i: np.ndarray | None,
        lib: Any, nt: int,
    ) -> float:
        """Run octree far-field FMM + fused leaf-box L2P, returning wall ms."""
        t0 = time.perf_counter()
        if self._octree.enabled:
            llr, lli = self._octree.compute_leaf_locals(dens, n_threads=nt)
            p2l = self._octree.panel_to_leaf
            pli = (
                as_f64(lli[p2l]) if (lli is not None and out_i is not None) else None
            )
            _loopty_l2p_add(
                self._leaf_reg_mats, as_f64(llr[p2l]), pli, out_r, out_i, nt,
                use_compiled=(lib is not None),
            )
        return (time.perf_counter() - t0) * 1e3

    def _apply_addthm_stage(
        self, order: int, ptr: np.ndarray, src_idx: np.ndarray,
        tgt3: tuple[np.ndarray, ...], ctr3: tuple[np.ndarray, ...],
        src6: tuple[np.ndarray, ...], src_nodes: np.ndarray,
        src_nrms: np.ndarray, swp: np.ndarray, out_r: np.ndarray,
        out_i: np.ndarray | None, ke: np.ndarray, lib: Any, nt: int,
    ) -> None:
        """Dispatch compiled or NumPy ``O(p)`` addition-theorem stage."""
        if src_idx.size == 0:
            return
        surf, is_c = self.surface, out_i is not None
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dt = np.complex128 if is_c else np.float64
        if lib is not None and (not is_c or self.spec.family == "helmholtz"):
            buf = np.zeros(n_tot, dt) if is_c else out_r
            lib.target_specific_addthm(
                order, self.spec.layer_tuple(is_c), tgt3, ctr3, ptr, src_idx,
                src6, swp.astype(dt, copy=False), buf, ke, nt,
            )
            if is_c:
                _add_rc(out_r, out_i, buf)
            return
        ctrs = np.column_stack(ctr3)
        for i in range(n_p):
            ps, pe = int(ptr[i * n_b]), int(ptr[i * n_b + 1])
            if ps < pe:
                sp = src_idx[ps:pe]
                sw_, sl = swp[sp].ravel(), slice(i * n_b, (i + 1) * n_b)
                vi = _eval_addthm_numpy_pair(
                    surf.panel_nodes[i], ctrs[sl],
                    src_nodes[sp].reshape(-1, 3), src_nrms[sp].reshape(-1, 3),
                    sw_, self.spec, order,
                )
                _add_rc(out_r, out_i, vi, sl)
                ke[0] += n_b * len(sw_)

    def _apply_row_rules(
        self, dens: np.ndarray, sw: np.ndarray, out_r: np.ndarray,
        out_i: np.ndarray | None, ke_counter: np.ndarray, lib: Any, nt: int, *,
        include_self: bool, csrs: tuple[tuple[np.ndarray, ...], ...],
    ) -> float:
        """Unified compiled + NumPy evaluator for self, sinh, mid, smooth rows."""
        t0 = time.perf_counter()
        surf, is_c = self.surface, out_i is not None
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        sinh_csr, mid_csr, sm_csr = csrs
        if include_self:
            ke_counter[0] += int(n_p * self._self_table.total_quad_pts_per_panel)
        if lib is not None and (not is_c or self.spec.family == "helmholtz"):
            dt = np.complex128 if is_c else np.float64
            da, ly = np.ascontiguousarray(dens, dt), self.spec.layer_tuple(is_c)
            os_ = np.zeros(surf.n_nodes, dt) if is_c else out_r
            if include_self:
                lib.self_apply(
                    q, ly, self._self_table, surf.panel_nodes, da, os_, nt
                )
            if sinh_csr[1].size > 0:
                lib.touching_sinh_apply(
                    q, self._n_sinh, self._sinh_pw, ly, surf.gl_x, self._bary_w,
                    self._gl_n, self._gw_n, sinh_csr, surf.panel_nodes, da, os_,
                    ke_counter, nt,
                )
            if is_c and (include_self or sinh_csr[1].size > 0):
                _add_rc(out_r, out_i, os_)
            mw_u = (
                self._upsample_density(da, self._mid_l1d, self._mid_weights).ravel()
                if mid_csr[1].size > 0 else np.empty(0, dt)
            )
            f_src6 = (*self._octree._s_xyz, *self._octree._s_nrm)
            for c3, ms, s6, wa in (
                (mid_csr, self._m_mid, self._mid_src6, mw_u),
                (sm_csr, n_b, f_src6, sw.astype(dt, copy=False)),
            ):
                if c3[1].size > 0:
                    _apply_smooth_rows_rc(
                        n_p, n_b, ms, ly, c3, self._octree._s_xyz, s6, wa,
                        out_r, out_i, ke_counter, nt,
                    )
        else:
            ke_counter[0] += self._row_rules_numpy(
                dens, out_r, out_i, include_self=include_self, csrs=csrs,
            )
        return (time.perf_counter() - t0) * 1e3

    def _row_rules_numpy(
        self, dens: np.ndarray, out_r: np.ndarray, out_i: np.ndarray | None, *,
        include_self: bool, csrs: tuple[tuple[np.ndarray, ...], ...],
    ) -> int:
        """Pure-NumPy fallback for self + sinh + mid + smooth row rules."""
        from volumential.fmm.compressed_bbq import (
            _build_self_patch_blocks,
            _eval_separable_sinh_row,
        )

        surf, is_c = self.surface, out_i is not None
        n_p, n_b, q = surf.n_panels, surf.n_b, surf.quad_order
        dt = np.complex128 if is_c else np.float64
        dp = dens.reshape(n_p, n_b).astype(dt, copy=False)
        acc = np.zeros((n_p, n_b), dt)
        (sh_p, sh_l, sh_j, sh_u, sh_v, sh_d), mid_c, sm_c = csrs
        msw = self._upsample_density(dp, self._mid_l1d, self._mid_weights)
        swp, tot_ke = dp * surf.panel_weights, 0
        for coeff, lkt in _iter_active_layers(self.spec, is_c):
            ks = BBQKernelSpec(self.spec.family, lkt, self.spec.param)
            if include_self:
                sb = _build_self_patch_blocks(
                    surf, ks, part="full", n_rad=self._n_rad,
                    n_ang=self._n_ang, psi_panel_width=self._psi_pw,
                )[0]
                acc += coeff * np.einsum("pab,pb->pa", sb, dp)
            for i in range(n_p):
                for k in range(int(sh_p[i]), int(sh_p[i + 1])):
                    a, j = int(sh_l[k]), int(sh_j[k])
                    ym = as_f64(surf.panel_nodes[j].reshape(q, q * 3))
                    rv, nqu, _ = _eval_separable_sinh_row(
                        surf.panel_nodes[i, a], ym, surf.gl_x,
                        float(sh_u[k]), float(sh_v[k]), float(sh_d[k]),
                        ks, part="full", n_pts=self._n_sinh,
                        panel_width=self._sinh_pw,
                    )
                    acc[i, a] += coeff * np.dot(rv, dp[j])
                    tot_ke += int(nqu)
                for (ptr, tl, sp_), pts, nrms, wts, mc in (
                    (mid_c, self._mid_nodes, self._mid_nrms, msw, self._m_mid),
                    (sm_c, surf.panel_nodes, surf.panel_normals, swp, n_b),
                ):
                    for k in range(int(ptr[i]), int(ptr[i + 1])):
                        a, j = int(tl[k]), int(sp_[k])
                        kv = eval_windowed_kernel(
                            surf.panel_nodes[i, a : a + 1] - pts[j],
                            nrms[j] if lkt == "double" else None, ks, part="full",
                        )
                        acc[i, a] += coeff * np.dot(kv, wts[j])
                        tot_ke += mc
        _add_rc(out_r, out_i, acc.ravel())
        return tot_ke

    def _classify_near_panels(
        self, accept_fn: Any
    ) -> tuple[list[list[int]], list[int], list[int], list[tuple[int, int]]]:
        """Partition near panels into accepted ball/TS, smooth-direct, and close."""
        surf = self.surface
        n_p = surf.n_panels
        nf = 0.65 * self._d_mid_cut * max(1.0, min(surf.metric_anisotropy, 3.5))
        acc_by_i: list[list[int]] = [[] for _ in range(n_p)]
        cl_t, cl_s, sm_d = [], [], []
        for i in range(n_p):
            ti, ni = set(surf.touching_neighbors[i]), self._octree.near_panels[i]
            ci, ri = surf.panel_centers[i], float(surf.panel_radii[i])
            cds = (
                np.linalg.norm(surf.panel_centers[as_i32(ni)] - ci[None], axis=-1)
                if ni else np.empty(0)
            )
            for idx_n, j in enumerate(ni):
                cd, rj = float(cds[idx_n]), float(surf.panel_radii[j])
                if accept_fn(i, j, j in ti, cd, rj):
                    acc_by_i[i].append(j)
                elif (j not in ti) and (cd - ri - rj) > nf * float(
                    surf.panel_widths[j]
                ):
                    sm_d.append((i, j))
                else:
                    cl_t.append(i)
                    cl_s.append(j)
        return acc_by_i, cl_t, cl_s, sm_d


class BallLocalExpansionBBQ(_BBQMatrixFreeBase):
    """GIGAQBX-style Ball-Expansion-to-Local BBQ (Ball + RKE) evaluator."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float = 1e-9, ball_order: int | None = None,
        p2l_ratio_cutoff: float | None = None,
        n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        lib = self._init_matrix_free_common(
            surface, spec, tol=tol, ball_order=ball_order,
            p2l_ratio_cutoff=p2l_ratio_cutoff,
            n_threads=n_threads, use_compiled=use_compiled,
        )
        n_p, n_b = surface.n_panels, surface.n_b
        self.n_balls = n_p
        self._ball_centers = as_f64(surface.panel_centers)
        self._ball_radii = as_f64(np.maximum(surface.panel_radii, 1e-12))
        self._reg_mats = np.empty((n_p, n_b, self.n_modes))
        self._eval_reg_mats_into(
            lib, self._ball_centers, self._ball_radii, self._reg_mats
        )

        def _ok_p2l(i: int, j: int, _t: bool, cd: float, rj: float) -> bool:
            ri, lb = float(self._ball_radii[i]), cd - rj
            if lb > 0.0 and (ri / lb) <= self.p2l_ratio_cutoff:
                return True
            df = surface.panel_nodes[j] - self._ball_centers[i][None]
            dm = float(np.min(np.linalg.norm(df, axis=-1)))
            return dm > 0.0 and (ri / dm) <= self.p2l_ratio_cutoff

        p2l_by_i, cl_t, cl_s, sm_d = self._classify_near_panels(_ok_p2l)
        p2l_ptr, p2l_src = np.zeros(n_p + 1, np.int32), []
        for i, lst in enumerate(p2l_by_i):
            p2l_src.extend(lst)
            p2l_ptr[i + 1] = len(p2l_src)
        self._p2l_ptr, self._p2l_src = p2l_ptr, as_i32(p2l_src)
        self._pack_close_pairs(lib, cl_t, cl_s, sm_d)
        self.storage_floats = int(
            self._reg_mats.size
            + (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats + self._mid_weights.size * 7
        )
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via Ball-Expansion-to-Local BBQ."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        out_r, out_i = _init_out_alpha(n_tot, dens, self.spec.alpha, is_c)
        far_ms = self._apply_far_l2p(dens, out_r, out_i, lib, nt)
        tp0, sw = time.perf_counter(), dens * surf.quad_weights
        blr = np.zeros((n_p, self.n_modes))
        bli = np.zeros_like(blr) if is_c else None
        if self._p2l_src.size > 0:
            if lib is not None and (not is_c or self.spec.family == "helmholtz"):
                dt = np.complex128 if is_c else np.float64
                lb = np.zeros((n_p, self.n_modes), dt) if is_c else blr
                lib.p2l_surface(
                    self.ball_order, self.spec.layer_tuple(is_c),
                    self._ball_centers, self._ball_radii, self._p2l_ptr,
                    self._p2l_src, self._octree._s_src6,
                    sw.astype(dt, copy=False).reshape(n_p, n_b), lb, nt,
                )
                if is_c and bli is not None:
                    blr[:], bli[:] = lb.real, lb.imag
            else:
                self._p2l_numpy(sw, blr, bli)
        p2l_ms, tl0 = (time.perf_counter() - tp0) * 1e3, time.perf_counter()
        _loopty_l2p_add(
            self._reg_mats, blr, bli, out_r, out_i, nt,
            use_compiled=(lib is not None),
        )
        l2p_ms = (time.perf_counter() - tl0) * 1e3
        ke = np.array([int(self._p2l_src.size * n_b)], dtype=np.int64)
        sing_ms = self._apply_row_rules(
            dens, sw, out_r, out_i, ke, lib, nt,
            include_self=True, csrs=self._near_csrs,
        )
        self.last_stats = FastBBQApplyStats(
            "ball_local_expansion_bbq", float(self.setup_ms),
            float((time.perf_counter() - t0) * 1e3), float(far_ms), float(p2l_ms),
            float(l2p_ms), float(sing_ms), float(p2l_ms + l2p_ms + sing_ms),
            int(ke[0]), 0, int(self.n_balls), int(self.ball_order),
            int(self.n_modes), int(self.storage_floats),
            float(self.storage_floats * 8 / (1024.0 * 1024.0)),
        )
        return (out_r + 1j * out_i) if (is_c and out_i is not None) else out_r

    def _p2l_numpy(
        self, sw: np.ndarray, loc_r: np.ndarray, loc_i: np.ndarray | None
    ) -> None:
        """Pure-NumPy fallback for near-smooth P2L into BBQ balls."""
        n_p, n_b, is_c = self.surface.n_panels, self.surface.n_b, loc_i is not None
        swp = sw.reshape(n_p, n_b)
        bc, gc = complex(self.spec.beta_dl), complex(self.spec.gamma_sl)
        for i in range(n_p):
            ps, pe = int(self._p2l_ptr[i]), int(self._p2l_ptr[i + 1])
            if ps >= pe:
                continue
            pids = self._p2l_src[ps:pe]
            pts = (
                self.surface.panel_nodes[pids].reshape(-1, 3) - self._ball_centers[i]
            )
            nrm = self.surface.panel_normals[pids].reshape(-1, 3)
            w = swp[pids].reshape(-1)
            ov, og = eval_bbq_outgoing_and_grad(
                pts, float(self._ball_radii[i]), self.ball_order,
                family=self.spec.family, param=self.spec.param,
            )
            acc = np.zeros(self.n_modes, np.complex128 if is_c else np.float64)
            if abs(gc) > 0.0:
                acc += (gc if is_c else gc.real) * (ov.T @ w)
            if abs(bc) > 0.0:
                dn = np.sum(og * nrm[:, None, :], axis=-1)
                acc += (bc if is_c else bc.real) * (dn.T @ w)
            loc_r[i] += np.real(acc)
            if loc_i is not None:
                loc_i[i] += np.imag(acc)


class TargetSpecificBBQ(_BBQMatrixFreeBase):
    """Per-node ``O(p)`` Target-Specific Addition-Theorem BBQ evaluator."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float = 1e-9, ball_order: int | None = None,
        ball_center_mode: BallCenterMode = "off_surface",
        radius_factor: float = 0.16, p2l_ratio_cutoff: float | None = None,
        target_ball_centers: np.ndarray | None = None,
        n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        if ball_center_mode not in ("off_surface", "patch_center"):
            raise ValueError(f"Unsupported ball_center_mode: {ball_center_mode!r}")
        t0 = time.perf_counter()
        self.ball_center_mode: BallCenterMode = ball_center_mode
        lib = self._init_matrix_free_common(
            surface, spec, tol=tol, ball_order=ball_order,
            p2l_ratio_cutoff=p2l_ratio_cutoff,
            n_threads=n_threads, use_compiled=use_compiled,
        )
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        self.n_balls = n_tot if ball_center_mode == "off_surface" else n_p
        if target_ball_centers is not None:
            ctrs = as_f64(target_ball_centers)
            if ctrs.shape != (n_tot, 3):
                raise ValueError(f"target_ball_centers must be ({n_tot}, 3)")
            trad = np.linalg.norm(surface.nodes - ctrs, axis=-1)
        elif ball_center_mode == "patch_center":
            ctrs = np.repeat(surface.panel_centers, n_b, axis=0)
            trad = np.repeat(np.maximum(surface.panel_radii, 1e-12), n_b, axis=0)
        else:
            trad = np.repeat(
                float(radius_factor) * np.maximum(surface.panel_widths, 1e-12), n_b
            )
            ctrs = surface.nodes + trad[:, None] * surface.normals
        self._ctr3 = tuple(as_f64(ctrs[:, a]) for a in range(3))
        self._t_rad, is_pc = as_f64(trad), (ball_center_mode == "patch_center")
        rmax = np.max(trad.reshape(n_p, n_b), axis=1)

        def _ok_ts(i: int, j: int, touch: bool, cd: float, rj: float) -> bool:
            if touch:
                return False
            rip, rim = float(surface.panel_radii[i]), float(rmax[i])
            lb = (cd - rj) if is_pc else (cd - (rip + rim) - rj)
            rn = rip if is_pc else rim
            if lb > 0.0 and rn / lb <= self.p2l_ratio_cutoff:
                return True
            ci_sl = ctrs[i * n_b : (i + 1) * n_b, None]
            df = (
                surface.panel_nodes[j] - surface.panel_centers[i][None]
                if is_pc else (ci_sl - surface.panel_nodes[j][None])
            )
            dm = float(np.min(np.linalg.norm(df, axis=-1)))
            return dm > 0.0 and rn / dm <= self.p2l_ratio_cutoff

        ts_by_i, cl_t, cl_s, sm_d = self._classify_near_panels(_ok_ts)
        ts_ptr, ts_src = np.zeros(n_tot + 1, np.int32), []
        for i, lst in enumerate(ts_by_i):
            for a in range(n_b):
                ts_src.extend(lst)
                ts_ptr[i * n_b + a + 1] = len(ts_src)
        self._ts_ptr, self._ts_src = ts_ptr, as_i32(ts_src)
        self._n_ts_panel_pairs = sum(len(lst) for lst in ts_by_i)
        self._pack_close_pairs(lib, cl_t, cl_s, sm_d)
        self.storage_floats = int(
            (self._leaf_reg_mats.size if self._octree.enabled else 0)
            + self._octree.storage_floats + self._mid_weights.size * 7 + n_tot * 4
        )
        self.setup_ms = (time.perf_counter() - t0) * 1e3
        self.last_stats: FastBBQApplyStats | None = None
        self.total_runtime_near_kernel_evals: int = 0

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply ``alpha*I + beta*D + gamma*S`` via ``O(p)`` Target-Specific BBQ."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        sw = dens * surf.quad_weights
        out_r, out_i = _init_out_alpha(n_tot, dens, self.spec.alpha, is_c)
        ke = np.zeros(1, dtype=np.int64)
        far_ms = self._apply_far_l2p(dens, out_r, out_i, lib, nt)
        tts0 = time.perf_counter()
        self._apply_addthm_stage(
            self.ball_order, self._ts_ptr, self._ts_src, self._octree._s_xyz,
            self._ctr3, self._octree._s_src6, surf.panel_nodes,
            surf.panel_normals, sw.reshape(n_p, n_b), out_r, out_i, ke, lib, nt,
        )
        ts_ms = (time.perf_counter() - tts0) * 1e3
        sing_ms = self._apply_row_rules(
            dens, sw, out_r, out_i, ke, lib, nt,
            include_self=True, csrs=self._near_csrs,
        )
        kev = int(ke[0])
        self.total_runtime_near_kernel_evals += kev
        self.last_stats = FastBBQApplyStats(
            f"target_specific_{self.ball_center_mode}", self.setup_ms,
            (time.perf_counter() - t0) * 1e3, far_ms, ts_ms, 0.0, sing_ms,
            ts_ms + sing_ms, kev, 0, self.n_balls, self.ball_order,
            self.ball_order + 1, self.storage_floats,
            self.storage_floats * 8.0 / (1024.0 * 1024.0),
        )
        return (out_r + 1j * out_i) if (is_c and out_i is not None) else out_r


class CompiledQBXBaseline(_BBQMatrixFreeBase):
    """Honest compiled ``O(p)`` Target-Specific QBX (TSQBX) baseline."""

    def __init__(
        self, surface: IntrinsicPatchSurface, spec: FastBBQOperatorSpec, *,
        tol: float = 1e-9, order_qbx: int | None = None, q_up: int | None = None,
        radius_factor: float = 0.40, n_threads: int = 0, use_compiled: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self._init_octree_leaf_reg(
            surface, spec, tol=tol, order=order_qbx,
            n_threads=n_threads, use_compiled=use_compiled,
        )
        self.order_qbx = self.ball_order
        self.q_up = (
            max(2 * surface.quad_order + 10, 32 if tol <= 5e-9 else 24)
            if q_up is None else int(q_up)
        )
        self.m_up = self.q_up**2
        n_p, n_b, n_tot = surface.n_panels, surface.n_b, surface.n_nodes
        self._up_l1d, un, unrm, uw = _build_panel_upsampling_geometry(
            surface, self.q_up
        )
        self._up_src6 = (
            *(as_f64(un[:, :, a]) for a in range(3)),
            *(as_f64(unrm[:, :, a]) for a in range(3)),
        )
        self._up_nodes, self._up_nrms, self._up_weights = un, unrm, as_f64(uw)
        nptr, sptr = np.zeros(n_tot + 1, np.int32), np.zeros(n_p + 1, np.int32)
        npans, smt, sms, qrad = [], [], [], np.empty(n_tot)
        for i in range(n_p):
            ti = sorted({i, *surface.touching_neighbors[i]})
            tset = set(ti)
            for j in self._octree.near_panels[i]:
                if j not in tset:
                    smt.extend(range(n_b))
                    sms.extend([j] * n_b)
            sptr[i + 1] = len(smt)
            wi = float(surface.panel_widths[i])
            rc = float(radius_factor) * wi
            chk = surface.panel_nodes[ti].reshape(-1, 3)
            for a in range(n_b):
                tidx, xt, ntv, ru = (
                    i * n_b + a, surface.panel_nodes[i, a],
                    surface.panel_normals[i, a], rc,
                )
                for _ in range(6):
                    dm = float(
                        np.min(np.linalg.norm(chk - (xt + ru * ntv)[None], axis=-1))
                    )
                    if dm >= 0.96 * ru:
                        break
                    ru *= 0.72
                qrad[tidx] = max(ru, 0.05 * wi)
                npans.extend(ti)
                nptr[tidx + 1] = len(npans)
        ctrs = surface.nodes + qrad[:, None] * surface.normals
        self._ctr3 = tuple(as_f64(ctrs[:, a]) for a in range(3))
        self._near_ptr, self._near_panels = nptr, as_i32(npans)
        self._sm_csr = (sptr, as_i32(smt), as_i32(sms))
        self.setup_ms, self.last_apply_ms = (time.perf_counter() - t0) * 1e3, 0.0

    def apply(
        self, density: np.ndarray, *, n_threads: int | None = None
    ) -> np.ndarray:
        """Apply the one-sided compiled QBX baseline."""
        t0 = time.perf_counter()
        nt = self.n_threads if n_threads is None else int(n_threads)
        surf = self.surface
        n_p, n_b, n_tot = surf.n_panels, surf.n_b, surf.n_nodes
        dens = np.asarray(density).reshape(n_tot)
        is_c = self.spec.is_complex or bool(np.iscomplexobj(dens))
        dt = np.complex128 if is_c else np.float64
        lib = _get_bbq_fast_lib() if self.use_compiled else None
        usw = self._upsample_density(dens, self._up_l1d, self._up_weights).astype(
            dt, copy=False
        )
        sw = (dens * surf.quad_weights).astype(dt, copy=False)
        out_r, out_i = _init_out_alpha(n_tot, dens, 0.0, is_c)
        self._apply_far_l2p(dens, out_r, out_i, lib, nt)
        ked = np.zeros(1, np.int64)
        if lib is not None and (not is_c or self.spec.family == "helmholtz"):
            if self._sm_csr[1].size > 0:
                f_src6 = (*self._octree._s_xyz, *self._octree._s_nrm)
                _apply_smooth_rows_rc(
                    n_p, n_b, n_b, self.spec.layer_tuple(is_c), self._sm_csr,
                    self._octree._s_xyz, f_src6, sw, out_r, out_i, ked, nt,
                )
        else:
            swp, layers = sw.reshape(n_p, n_b), _iter_active_layers(self.spec, is_c)
            sptr, _, ssrc = self._sm_csr
            for i in range(n_p):
                s0, s1 = int(sptr[i]), int(sptr[i + 1])
                if s0 < s1:
                    sp = np.unique(ssrc[s0:s1])
                    df = (
                        surf.panel_nodes[i][:, None]
                        - surf.panel_nodes[sp].reshape(-1, 3)[None]
                    )
                    swt, nrm_sp = (
                        swp[sp].ravel(), surf.panel_normals[sp].reshape(-1, 3)[None]
                    )
                    vsm = np.zeros(n_b, dt)
                    for coeff, lkt in layers:
                        vsm += coeff * (eval_windowed_kernel(
                            df, nrm_sp if lkt == "double" else None,
                            BBQKernelSpec(self.spec.family, lkt, self.spec.param),
                            part="full",
                        ) @ swt)
                    _add_rc(out_r, out_i, vsm, slice(i * n_b, (i + 1) * n_b))
        self._apply_addthm_stage(
            self.order_qbx, self._near_ptr, self._near_panels, self._octree._s_xyz,
            self._ctr3, self._up_src6, self._up_nodes, self._up_nrms, usw,
            out_r, out_i, ked, lib, nt,
        )
        corr = complex(self.spec.alpha) - 0.5 * complex(self.spec.beta_dl)
        self.last_apply_ms = (time.perf_counter() - t0) * 1e3
        if is_c and out_i is not None:
            return (
                (out_r + 1j * out_i)
                + corr * dens.astype(np.complex128, copy=False)
            )
        return out_r + corr.real * dens.astype(np.float64, copy=False)
