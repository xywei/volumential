# SPDX-License-Identifier: MIT
"""Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D domains."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any, Literal

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    eval_windowed_kernel,
    greens_boundary_data_3d,
)
from volumential.fmm.compressed_bbq._off_surface import (
    _apply_sym6_vec,
    _evaluate_off_surface_impl,
)
from volumential.fmm.fast_surface_bie import (
    CompiledSurfaceBIEOperator,
    TwoLevelCoarseBIEPreconditioner,
    solve_surface_bie_gmres,
)
from volumential.fmm.recursive_3d_rcip import (
    ChebyshevWedgeRCIPTable,
    RecursiveVertexDomain3D,
    RidgeChebyshevRCIPOperator,
    SphericalLens3D,
    VariableDihedralRidge3D,
    _assemble_axi_panel_modes,
    _build_2side_step_ops,
    _dlp_axi_3d,
    barycentric_lagrange_matrix,
    build_3d_ridge_chebyshev_rcip_operator,
    compute_ridge_equivalent_fine_matvecs,
    free_space_green_3d,
    gl_panel,
    schur_rcip_step,
    sinh_quad_1d,
    trigonometric_interp_matrix,
)
from volumential.fmm.unified_bbq._patches import (
    _PATCH_ANALYTIC_REGISTRY,
    BBQFeatureClassification,
    GeometryInput,
    _ensure_hardened_vertex_domain,
    _make_ridge_patch_surface,
    _make_vertex_domain_patch_surface,
    classify_surface_features,
    make_five_exterior_sources_for_geometry,
    make_lens_patch_surface,
    sample_stratified_targets_for_geometry,
)
from volumential.fmm.vertex_rcip_hardening import (
    TARGET_DISTANCE_BANDS,
    HardenedVertexDomain3D,
    solve_hardened_3d_vertex_rcip,
)


def _cat_2x2(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray
) -> np.ndarray:
    """Assemble batched 2x2 block matrix along axes (-2, -1)."""
    return np.concatenate(
        [np.concatenate([a, b], -1), np.concatenate([c, d], -1)], -2
    )


class _AxisymmetricLensRKERecipBackend:
    """Reusable multi-source nested RKE-shell RCIP solver for SphericalLens3D."""

    def __init__(
        self, lens: SphericalLens3D, pde: str, param: float,
        *, n_phi: int = 32, p_u: int = 10, n_sub: int = 22,
    ) -> None:
        self.lens, self.pde, self.param = lens, pde, float(param)
        self.n_phi, self.p_u, self.n_sub = int(n_phi), int(p_u), int(n_sub)
        self.u_edge, self.caps_u = 0.5, ((0.5, 0.75), (0.75, 1.0))
        dt: Any = np.complex128 if pde == "helmholtz" else np.float64
        self.dtype = dt
        t0, nm = time.perf_counter(), self.n_phi // 2 + 1
        modes = np.arange(nm, dtype=float)
        self.p2, pw2 = _build_2side_step_ops(self.p_u)
        n_sh = self.n_sh = 2 * self.p_u

        def _sh(
            uat: float, ubt: float, uas: float, ubs: float,
            same: bool = False, adj: bool = False,
        ) -> np.ndarray:
            ut = gl_panel(self.p_u, uat, ubt)[0]
            bpp = _assemble_axi_panel_modes(
                lens, +1, ut, +1, uas, ubs, self.p_u, modes, pde, self.param,
                same=same, adj=adj,
            )
            bpm = _assemble_axi_panel_modes(
                lens, +1, ut, -1, uas, ubs, self.p_u, modes, pde, self.param,
                same=False, adj=(same or adj),
            )
            return _cat_2x2(bpp, bpm, bpm, bpp).astype(dt, copy=False)

        h0 = self.h0 = self.u_edge * (2.0 ** (-self.n_sub))
        e2s, es = np.eye(2 * n_sh, dtype=dt), np.eye(n_sh, dtype=dt)
        m_base = e2s - 2.0 * _cat_2x2(
            _sh(0, h0, 0, h0, same=True), _sh(0, h0, h0, 2 * h0, adj=True),
            _sh(h0, 2 * h0, 0, h0, adj=True), _sh(h0, 2 * h0, h0, 2 * h0, same=True),
        )
        r_cb, recon, rad = np.linalg.inv(m_base), [], h0
        for _ in range(self.n_sub - 1):
            r2, r4 = 2 * rad, 4 * rad
            kc_m = -2.0 * np.concatenate(
                [_sh(0, rad, r2, r4), _sh(rad, r2, r2, r4, adj=True)], 1
            )
            ko_m = -2.0 * np.concatenate(
                [_sh(r2, r4, 0, rad), _sh(r2, r4, rad, r2, adj=True)], 2
            )
            moo = es - 2.0 * _sh(r2, r4, r2, r4, same=True)
            x2_m = np.empty((nm, n_sh, 2 * n_sh), dt)
            for m in range(nm):
                r_cb[m], x2_m[m] = schur_rcip_step(
                    r_cb[m], kc_m[m], ko_m[m], moo[m], self.p2, pw2
                )
            recon.append((x2_m, kc_m, r2, r4))
            rad = r2
        nc, uh = len(self.caps_u), 0.5 * self.u_edge
        self.n_c_mode = (2 + nc) * n_sh
        dec = np.concatenate([
            np.concatenate(
                [_sh(0, uh, ua, ub), _sh(uh, self.u_edge, ua, ub, adj=(i == 0))], 1
            ) for i, (ua, ub) in enumerate(self.caps_u)
        ], 2)
        dce = np.concatenate([
            np.concatenate(
                [_sh(ua, ub, 0, uh), _sh(ua, ub, uh, self.u_edge, adj=(i == 0))], 2
            ) for i, (ua, ub) in enumerate(self.caps_u)
        ], 1)
        dcp = np.concatenate([
            np.concatenate([
                _sh(uat, ubt, uas, ubs, same=(i == j), adj=(abs(i - j) == 1))
                for j, (uas, ubs) in enumerate(self.caps_u)
            ], 2) for i, (uat, ubt) in enumerate(self.caps_u)
        ], 1)
        a_m = _cat_2x2(
            np.broadcast_to(e2s, (nm, 2 * n_sh, 2 * n_sh)), -2.0 * dec,
            -2.0 * (dce @ r_cb), np.eye(nc * n_sh, dtype=dt) - 2.0 * dcp,
        )
        self.m_base, self.r_cb, self.recon, self.a_modes = m_base, r_cb, recon, a_m
        self.n_coarse = self.n_phi * self.n_c_mode
        self.n_fine = self.n_phi * (self.n_sub + 1 + nc) * n_sh
        self.setup_time_s = time.perf_counter() - t0

    def solve_and_evaluate(
        self, source_coords: Sequence[np.ndarray], targets: np.ndarray,
        *, rtol: float = 1e-13,
    ) -> tuple[np.ndarray, list[int], float, float]:
        """Solve modal GMRES for all sources and evaluate batched close targets."""
        ns, nph, pu = len(source_coords), self.n_phi, self.p_u
        nsh, ncm = self.n_sh, self.n_c_mode
        phis = 2.0 * np.pi * np.arange(nph) / nph
        ivs = [
            (0.0, 0.5 * self.u_edge), (0.5 * self.u_edge, self.u_edge), *self.caps_u
        ]
        iv_pos = [
            (
                self.lens.eval_surface(+1, pp, uu)[0],
                self.lens.eval_surface(-1, pp, uu)[0],
            )
            for ua, ub in ivs
            for pp, uu in (
                np.meshgrid(phis, gl_panel(pu, ua, ub)[0], indexing="ij"),
            )
        ]
        ts0, iters = time.perf_counter(), []
        s_hat = np.zeros((ns, nph, ncm), np.complex128)
        for si, xs_raw in enumerate(source_coords):
            xs, rhs = np.asarray(xs_raw, float), np.zeros((nph, ncm), self.dtype)
            for k, (pp_, pm_) in enumerate(iv_pos):
                rhs[:, k * nsh : (k + 1) * nsh] = np.hstack([
                    -2.0 * free_space_green_3d(pp_, xs, self.pde, self.param),
                    -2.0 * free_space_green_3d(pm_, xs, self.pde, self.param),
                ])
            r_hat, mit = np.fft.fft(rhs, axis=0), 0
            for kf in range(nph):
                mi, itm = min(kf, nph - kf), [0]
                sk, info = gmres(
                    self.a_modes[mi], r_hat[kf], rtol=rtol, atol=0.0,
                    restart=min(60, ncm),
                    callback=lambda _r, _i=itm: _i.__setitem__(0, _i[0] + 1),
                    callback_type="pr_norm",
                )
                if info != 0:
                    raise RuntimeError(f"Lens mode {kf} GMRES failed (info={info})")
                s_hat[si, kf], mit = sk, max(mit, itm[0])
            iters.append(mit)
        solve_s, te0 = time.perf_counter() - ts0, time.perf_counter()

        def _ifp(a: np.ndarray) -> np.ndarray:
            v = np.fft.ifft(a, axis=1)
            return v.real if self.dtype is np.float64 else v

        mi_idx = np.minimum(np.arange(nph), nph - np.arange(nph))
        sh_sh = (ns, nph, 2, pu)
        shells, th = [], s_hat[:, :, : 2 * nsh].copy()
        for x2m, kcm, oa, ob in reversed(self.recon):
            soh = np.einsum("ska,kba->skb", th, x2m[mi_idx])
            th = (
                np.einsum("ska,ba->skb", th[:, :, :nsh], self.p2)
                - np.einsum("ska,kba->skb", soh, kcm[mi_idx])
            )
            shells.append((oa, ob, _ifp(soh).reshape(sh_sh)))
        sbh = np.linalg.solve(
            self.m_base[mi_idx], th.transpose(1, 2, 0)
        ).transpose(2, 0, 1)
        sbp, sp = _ifp(sbh), _ifp(s_hat)
        shells.extend([
            (self.h0, 2.0 * self.h0, sbp[:, :, nsh:].reshape(sh_sh)),
            (0.0, self.h0, sbp[:, :, :nsh].reshape(sh_sh)),
            *((ua, ub, sp[:, :, (2 + ic) * nsh : (3 + ic) * nsh].reshape(sh_sh))
              for ic, (ua, ub) in enumerate(self.caps_u)),
        ])
        ta, sy = np.atleast_2d(np.asarray(targets, float)), self.lens.arc_scale
        u_out = np.zeros((ns, len(ta)), self.dtype)
        pgl = [gl_panel(pu, ua, ub) for ua, ub, _ in shells]
        for ti, xt in enumerate(ta):
            rt, zt = math.hypot(float(xt[0]), float(xt[1])), float(xt[2])
            pht = math.atan2(float(xt[1]), float(xt[0]))
            acc = np.zeros(ns, self.dtype)
            for (ua, ub, sig), (un, wn) in zip(shells, pgl, strict=True):
                du = ub - ua
                for ic, cap in enumerate((+1, -1)):
                    uc = np.concatenate([[ua], un, [ub]])
                    rc, zc = self.lens.eval_meridian(cap, uc)[:2]
                    ucl = float(uc[int(np.argmin((rc - rt) ** 2 + (zc - zt) ** 2))])
                    eu = 1e-6 * du
                    for _ in range(10):
                        up_, um_ = min(ub, ucl + eu), max(ua, ucl - eu)
                        u3 = np.array([ucl, up_, um_])
                        r3, z3 = self.lens.eval_meridian(cap, u3)[:2]
                        iv = 1.0 / max(up_ - um_, 1e-30)
                        dr, dz = float(r3[1] - r3[2]) * iv, float(z3[1] - z3[2]) * iv
                        den = dr * dr + dz * dz
                        if den < 1e-30:
                            break
                        stp = (
                            (rt - float(r3[0])) * dr + (zt - float(z3[0])) * dz
                        ) / den
                        ucl = float(np.clip(ucl + stp, ua, ub))
                        if abs(stp) < 1e-13 * du:
                            break
                    rcl, zcl = self.lens.eval_meridian(cap, np.array([ucl]))[:2]
                    md = math.hypot(rt - float(rcl[0]), zt - float(zcl[0]))
                    rsc = max(float(rcl[0]), 0.05 * self.lens.radius)
                    dph = min(0.5 * math.pi, max(md / rsc, 1e-13))
                    n_ph = 96 if dph < 1e-3 else 64
                    dphi, wphi = sinh_quad_1d(-math.pi, math.pi, 0.0, dph, n_ph)
                    lph = trigonometric_interp_matrix(nph, pht + dphi)
                    close = md < 2.0 * sy * du
                    if close:
                        nu = 40 if md < 0.2 * sy * du else 28
                        uq, wuq = sinh_quad_1d(
                            ua, ub, ucl, max(md / sy, 1e-13 * du), nu
                        )
                    else:
                        uq, wuq = un, wn
                    rs, zs, nrs, nzs, js = self.lens.eval_meridian(cap, uq)
                    kv = _dlp_axi_3d(
                        rt, zt, rs[None], zs[None], nrs[None], nzs[None],
                        dphi[:, None], self.pde, self.param,
                    )
                    kp = lph.T @ (kv * js[None] * wphi[:, None] * wuq[None])
                    if close:
                        kp = kp @ barycentric_lagrange_matrix(un, uq)
                    acc += np.einsum("spu,pu->s", sig[:, :, ic, :], kp)
            u_out[:, ti] = acc
        return u_out, iters, solve_s, time.perf_counter() - te0


@dataclass(frozen=True)
class UnifiedBBQConfig:
    """Configuration for :class:`UnifiedBBQSurfaceSolver`."""

    kernel: BBQKernelSpec = field(
        default_factory=lambda: BBQKernelSpec("laplace", "double", 0.0)
    )
    bvp_kind: str = "dirichlet"
    tol: float = 1e-10
    use_preconditioner: bool = True
    q_coarse: int = 4
    bbq_order: int | None = None
    ball_radius_scale: float = 0.24
    use_compiled: bool = True
    n_threads: int = 0
    n_phi: int = 32
    p_u: int = 10
    n_sub: int = 22
    l_top: int = 6
    m_theta: int = 12
    m_gamma: int | None = None
    p_shell: int = 5
    p_core: int | None = None
    use_doubling: bool = True
    reuse_congruent_clusters: bool = True
    gmres_tol: float = 1e-12
    gmres_restart: int = 60
    gmres_maxiter: int = 200
    allow_unrefined_bbq: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.tol <= 0.1):
            raise ValueError(f"tol must lie in (0, 0.1], got {self.tol!r}")
        if not (0.05 <= self.ball_radius_scale <= 0.45):
            raise ValueError("ball_radius_scale must lie in [0.05, 0.45]")
        if self.bvp_kind not in ("dirichlet", "neumann"):
            raise ValueError(f"Invalid bvp_kind: {self.bvp_kind!r}")


@dataclass(frozen=True)
class UnifiedBBQResult:
    """Unified accuracy, iteration, timing, and cost summary for all geometries."""

    geometry_name: str
    classification: BBQFeatureClassification
    kernel: BBQKernelSpec
    n_coarse_dofs: int
    n_fine_equivalent_dofs: int
    compression_ratio: float
    gmres_iters: int
    gmres_iters_per_source: tuple[int, ...]
    setup_time_s: float
    solve_time_s: float
    eval_time_s: float
    potentials: np.ndarray
    rel_errors: np.ndarray | None
    err_interior: float | None
    err_near_feature: float | None
    overall_median_err: float | None
    overall_p95_err: float | None
    overall_max_err: float | None
    near_0_5h_source_median_err: float | None
    near_0_5h_source_max_err: float | None
    distance_band_summary: dict[str, dict[str, float]]
    n_local_balls: int
    cost_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize scalar metrics and cost diagnostics to a JSON-friendly dict."""
        skip = {
            "classification", "kernel", "gmres_iters_per_source",
            "potentials", "rel_errors",
        }
        d: dict[str, Any] = {
            f.name: getattr(self, f.name) for f in fields(self) if f.name not in skip
        }
        d["classification"] = self.classification.to_dict()
        d["kernel"] = {
            "family": self.kernel.family, "layer_kind": self.kernel.layer_kind,
            "param": float(self.kernel.param),
        }
        d["gmres_iters_per_source"] = list(self.gmres_iters_per_source)
        return d


def _apply_adjoint_dl_operator(
    op_dl: CompressedBBQOperator, sigma: np.ndarray
) -> np.ndarray:
    """Apply discrete adjoint double-layer operator ``K* = W^{-1} D^T W``."""
    s = op_dl.surface
    np_, nb, nt = s.n_panels, s.n_b, s.n_nodes
    is_c = op_dl.spec.is_complex or bool(np.iscomplexobj(sigma))
    dt = np.complex128 if is_c else np.float64
    w = s.quad_weights
    ws = (np.asarray(sigma, dt).reshape(nt) * w).reshape(np_, nb)
    yt = np.einsum("pba,pb->pa", op_dl.self_blocks, ws).astype(dt, copy=False)
    for b in op_dl.near_blocks:
        if b.rank == 0:
            continue
        vi = ws[b.target_patch, b.row_idx]
        if b.is_dense_active or b.v_factor is None:
            yt[b.source_patch, b.col_idx] += b.u_factor.T @ vi
        elif b.skel_rows is not None and b.rest_rows is not None:
            z = vi[b.skel_rows].copy()
            if len(b.rest_rows) > 0:
                z = z + b.u_factor.T @ vi[b.rest_rows]
            yt[b.source_patch, b.col_idx] += b.v_factor.T @ z
        else:
            yt[b.source_patch, b.col_idx] += b.v_factor.T @ (b.u_factor.T @ vi)
    out = yt.reshape(nt) / np.maximum(w, 1e-30)
    op = out.reshape(np_, nb)
    for i in range(np_):
        if op_dl._far_neighbors[i]:
            fa = np.asarray(op_dl._far_neighbors[i], np.int32)
            ka = eval_windowed_kernel(
                s.panel_nodes[fa].reshape(-1, 3)[None] - s.panel_nodes[i][:, None],
                s.panel_normals[i][:, None], op_dl.spec, part="full",
            )
            op[i] += ka @ ws[fa].reshape(-1)
    return out


class UnifiedBBQSurfaceSolver:
    """Unified BBQ (Ball + RKE) solver across smooth, edge, and vertex 3D."""

    def __init__(
        self, geometry: GeometryInput, config: UnifiedBBQConfig | None = None,
        *, cheb_table: ChebyshevWedgeRCIPTable | None = None,
    ) -> None:
        self.geometry = geometry
        self.config = UnifiedBBQConfig() if config is None else config
        self.spec = self.config.kernel
        self.classification = classify_surface_features(geometry)
        self._cheb_table = cheb_table
        self._mode: Literal[
            "smooth_bbq", "stokeslet_bbq", "lens_rke_rcip",
            "ridge_cheb_rke_rcip", "vertex_rke_rcip",
        ]
        self._bbq_op: CompressedBBQOperator | None = None
        self._sl_bbq_op: CompressedBBQOperator | None = None
        self._bie_op: CompiledSurfaceBIEOperator | None = None
        self._precond: TwoLevelCoarseBIEPreconditioner | None = None
        self._lens_backend: _AxisymmetricLensRKERecipBackend | None = None
        self._ridge_op: RidgeChebyshevRCIPOperator | None = None
        self._vertex_hdom: HardenedVertexDomain3D | None = None
        t0 = time.perf_counter()
        if self.spec.is_stokeslet:
            self._init_smooth_bbq(self._to_patch_surface(geometry))
            if self.classification.dominant_class != "smooth":
                self._mode = "stokeslet_bbq"
        elif isinstance(geometry, IntrinsicPatchSurface):
            an = _PATCH_ANALYTIC_REGISTRY.get(geometry)
            if (
                self.classification.dominant_class == "smooth"
                or self.config.allow_unrefined_bbq
                or self.config.bvp_kind == "neumann" or an is None
            ):
                self._init_smooth_bbq(geometry)
            elif isinstance(an, SphericalLens3D):
                self._init_lens_rke_rcip(an)
            else:
                self._init_ridge_rke_rcip(an)
        elif isinstance(geometry, SphericalLens3D):
            self._init_lens_rke_rcip(geometry)
        elif isinstance(geometry, VariableDihedralRidge3D):
            self._init_ridge_rke_rcip(geometry)
        elif isinstance(geometry, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
            self._mode = "vertex_rke_rcip"
            self._vertex_hdom = _ensure_hardened_vertex_domain(geometry)
        else:
            raise TypeError(f"Unsupported geometry type: {type(geometry).__name__}")
        self.setup_time_s = time.perf_counter() - t0

    def _to_patch_surface(self, g: GeometryInput) -> IntrinsicPatchSurface:
        """Return an ``IntrinsicPatchSurface`` representation for any geometry."""
        if isinstance(g, IntrinsicPatchSurface):
            return g
        q_ed = max(6, min(self.config.p_u, 8))
        if isinstance(g, SphericalLens3D):
            return make_lens_patch_surface(g, subdivisions=1, quad_order=q_ed)
        if isinstance(g, VariableDihedralRidge3D):
            return _make_ridge_patch_surface(g, subdivisions=1, quad_order=q_ed)
        if isinstance(g, (HardenedVertexDomain3D, RecursiveVertexDomain3D)):
            return _make_vertex_domain_patch_surface(
                g, quad_order=max(4, min(self.config.p_shell + 1, 6))
            )
        raise TypeError(f"Unsupported geometry type: {type(g).__name__}")

    def _make_bbq_op(
        self, surf: IntrinsicPatchSurface, spec: BBQKernelSpec
    ) -> CompressedBBQOperator:
        """Build a single-level ``CompressedBBQOperator`` with solver config."""
        bo = self.config.bbq_order
        p = int(bo) if bo is not None else (20 if self.config.tol <= 1e-9 else 16)
        return CompressedBBQOperator(
            surf, CompressedBBQConfig(
                kernel=spec, tol=self.config.tol, windowed_dmk=False, bbq_order=p
            )
        )

    def _init_smooth_bbq(self, surface: IntrinsicPatchSurface) -> None:
        """Assemble single-level CompressedBBQ and optional coarse preconditioner."""
        self._mode = "smooth_bbq"
        ospec = (
            BBQKernelSpec(self.spec.family, "double", self.spec.param)
            if (self.config.bvp_kind == "neumann" and not self.spec.is_stokeslet)
            else self.spec
        )
        self._bbq_op = self._make_bbq_op(surface, ospec)
        if (
            not self.spec.is_stokeslet and ospec.is_double
            and self.config.bvp_kind == "dirichlet"
        ):
            kw: dict[str, Any] = {
                "alpha": -0.5, "op_dl": self._bbq_op, "beta": 1.0,
                "n_threads": self.config.n_threads,
                "use_compiled": self.config.use_compiled,
            }
            self._bie_op = CompiledSurfaceBIEOperator(near_mode="hybrid", **kw)
            qc = self.config.q_coarse
            if self.config.use_preconditioner and surface.quad_order > qc >= 2:
                self._precond = TwoLevelCoarseBIEPreconditioner(
                    q_coarse=qc, use_self_smoother=True, **kw
                )

    def _init_lens_rke_rcip(self, lens: SphericalLens3D) -> None:
        """Assemble reusable nested dyadic RKE-shell RCIP for SphericalLens3D."""
        self._mode = "lens_rke_rcip"
        self._lens_backend = _AxisymmetricLensRKERecipBackend(
            lens, pde=self.spec.family, param=self.spec.param,
            n_phi=self.config.n_phi, p_u=self.config.p_u, n_sub=self.config.n_sub,
        )

    def _init_ridge_rke_rcip(self, ridge: VariableDihedralRidge3D) -> None:
        """Assemble hybrid top-L_top + Chebyshev-in-(theta, log gamma) RKE-RCIP."""
        self._mode = "ridge_cheb_rke_rcip"
        self._ridge_op = build_3d_ridge_chebyshev_rcip_operator(
            ridge, pde=self.spec.family, param=self.spec.param,
            n_phi=self.config.n_phi, p_u=self.config.p_u, n_sub=self.config.n_sub,
            l_top=self.config.l_top, m_theta=self.config.m_theta,
            m_gamma=self.config.m_gamma, residual_correction=True,
            include_unwind=True, cheb_table=self._cheb_table,
        )

    @property
    def active_backend(self) -> str:
        """Return the internal unified BBQ backend selected for this geometry."""
        return self._mode

    def _eval_off(
        self, op: CompressedBBQOperator, targets: np.ndarray, densities: np.ndarray
    ) -> tuple[np.ndarray, int]:
        """Evaluate close & far targets for 1+ densities via shared BBQ core."""
        out, nb = _evaluate_off_surface_impl(
            op, targets, densities, order=op._bbq_order,
            return_ball_count=True, ball_radius_scale=self.config.ball_radius_scale,
        )
        return out, int(nb)

    def evaluate_smooth_layer_potential(
        self, density: np.ndarray, targets: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """Evaluate a BBQ layer potential on & off surface (scalar or Stokeslet)."""
        if self._bbq_op is None:
            raise RuntimeError("Requires a patch BBQ operator.")
        on_s = self._bbq_op.evaluate(density)
        if targets is None:
            return on_s, None, 0
        if self.spec.is_stokeslet:
            off_s, nb = self._bbq_op.evaluate_off_surface(
                targets, density, return_ball_count=True
            )
            return on_s, off_s, int(nb)
        off_s, nb = self._eval_off(self._bbq_op, targets, density)
        return on_s, off_s, int(nb)

    def _norm_st(
        self, sources: Sequence[dict[str, Any] | np.ndarray], targets: np.ndarray,
        ci: np.ndarray | None, cn: np.ndarray | None,
    ) -> tuple[Any, ...]:
        """Normalize source dicts/coords and prepend optional canonical targets."""
        sc, sd = [], []
        for idx, s in enumerate(sources):
            raw = s["coord"] if isinstance(s, dict) else s
            co = np.asarray(raw, float).reshape(3)
            sc.append(co)
            sd.append(dict(s) if isinstance(s, dict) else {
                "name": f"source_{idx}", "coord": co,
                "dist_to_boundary": float("nan"), "dist_over_h": float("nan"),
            })
        if not sc:
            raise ValueError("sources must be non-empty")
        tr = np.atleast_2d(np.asarray(targets, float))
        pre = [np.asarray(x, float).reshape(1, 3) for x in (ci, cn) if x is not None]
        all_t = np.vstack([*pre, tr]) if pre else tr
        ctx = {
            "offset_rand": len(pre), "has_int": ci is not None,
            "has_near": cn is not None,
        }
        return sc, sd, all_t, ctx, len(tr)

    def _assemble_result(
        self, *, n_coarse: int, n_fine: int, iters_list: list[int],
        setup_s: float, solve_s: float, eval_s: float, potentials: np.ndarray,
        rel_all: np.ndarray | None, offset_rand: int = 0, has_int: bool = False,
        has_near: bool = False, band_labels: Sequence[str] | None = None,
        n_local_balls: int = 0, cost_summary: dict[str, Any],
        precomputed_errs: tuple[Any, ...] | None = None,
    ) -> UnifiedBBQResult:
        """Assemble a ``UnifiedBBQResult`` from errors, timings, and cost dict."""
        if precomputed_errs is not None:
            rr = None
            ei, en, me, p95, mxe, s0m, s0x, bands = precomputed_errs
        elif rel_all is not None:
            ei = float(np.mean(rel_all[:, 0])) if has_int else None
            en = float(np.max(rel_all[:, 1 if has_int else 0])) if has_near else None
            rr = rel_all[:, offset_rand:]
            fl = rr.ravel()
            me, p95 = float(np.median(fl)), float(np.percentile(fl, 95.0))
            mxe = float(np.max(fl))
            s0m, s0x = float(np.median(rr[0])), float(np.max(rr[0]))
            bands: dict[str, dict[str, float]] = {}
            if band_labels:
                ba = np.asarray(band_labels)
                for bn, _, _ in TARGET_DISTANCE_BANDS:
                    m = ba == bn
                    if np.any(m):
                        v = rr[:, m].ravel()
                        bands[bn] = {
                            "count": float(len(v)), "median": float(np.median(v)),
                            "p95": float(np.percentile(v, 95.0)),
                            "max": float(np.max(v)),
                        }
        else:
            rr = ei = en = me = p95 = mxe = s0m = s0x = None
            bands = {}
        cs = {
            "mean_gmres_iters": float(np.mean(iters_list)),
            "max_gmres_iters": int(max(iters_list)), **cost_summary,
        }
        return UnifiedBBQResult(
            self.classification.geometry_name, self.classification, self.spec,
            n_coarse, n_fine, float(n_fine) / float(max(n_coarse, 1)),
            int(max(iters_list)), tuple(iters_list), setup_s, solve_s, eval_s,
            potentials, rr, ei, en, me, p95, mxe, s0m, s0x, bands,
            int(n_local_balls), cs,
        )

    def _scalar_rel_errors(
        self, u_num: np.ndarray, sc: Sequence[np.ndarray], all_t: np.ndarray
    ) -> np.ndarray:
        """Compute exact scalar Green's function relative errors."""
        rel = np.empty((len(sc), len(all_t)))
        for i, xs in enumerate(sc):
            ue = free_space_green_3d(
                all_t, xs, pde=self.spec.family, param=self.spec.param
            )
            rel[i] = np.abs(u_num[i] - ue) / np.maximum(np.abs(ue), 1e-30)
        return rel

    def _gmres_one(
        self, linop: LinearOperator, rhs: np.ndarray,
        *, rtol: float, check_info: bool,
    ) -> tuple[np.ndarray, int]:
        """Run GMRES on one RHS and return ``(solution, iterations)``."""
        cnt = [0]
        sol, info = gmres(
            linop, rhs, rtol=rtol, atol=0.0, restart=self.config.gmres_restart,
            maxiter=self.config.gmres_maxiter,
            callback=lambda _r, _c=cnt: _c.__setitem__(0, _c[0] + 1),
            callback_type="pr_norm",
        )
        if check_info and info != 0:
            raise RuntimeError(f"GMRES failed to converge (info={info})")
        return sol, cnt[0]

    def solve_dirichlet_for_sources(
        self, sources: Sequence[dict[str, Any] | np.ndarray], targets: np.ndarray,
        *, canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
        band_labels: Sequence[str] | None = None,
    ) -> UnifiedBBQResult:
        """Solve the interior Dirichlet BIE for exterior point sources."""
        sc, sd, all_t, ctx, n_rand = self._norm_st(
            sources, targets, canonical_interior, canonical_near_feature
        )
        ctx["band_labels"] = band_labels
        if self.spec.is_stokeslet:
            return self._solve_stokeslet_dirichlet(sc, sd, all_t, ctx)
        if self._mode == "smooth_bbq":
            return self._solve_smooth_bbq(sc, all_t, ctx)
        if self._mode == "lens_rke_rcip":
            return self._solve_lens_rke_rcip(sc, all_t, ctx)
        if self._mode == "ridge_cheb_rke_rcip":
            return self._solve_ridge_cheb_rke_rcip(sc, all_t, ctx)
        return self._solve_vertex_rke_rcip(sd, max(1, n_rand // 4))

    def solve_dirichlet_bvp(
        self, source_coord: np.ndarray, targets: np.ndarray, **kw: Any
    ) -> UnifiedBBQResult:
        """Convenience wrapper solving a single-source interior Dirichlet BVP."""
        return self.solve_dirichlet_for_sources(
            [np.asarray(source_coord, float)], targets, **kw
        )

    def solve_neumann_for_sources(
        self, sources: Sequence[dict[str, Any] | np.ndarray], targets: np.ndarray,
        *, canonical_interior: np.ndarray | None = None,
        canonical_near_feature: np.ndarray | None = None,
        band_labels: Sequence[str] | None = None,
    ) -> UnifiedBBQResult:
        """Solve the 2nd-kind interior Neumann BIE ``(0.5*I + K*) sigma = dn_u``."""
        if self.spec.is_stokeslet:
            raise ValueError("Neumann BVP is defined for scalar PDEs only.")
        sc, _, all_t, ctx, _ = self._norm_st(
            sources, targets, canonical_interior, canonical_near_feature
        )
        ctx["band_labels"] = band_labels
        surf = (
            self._bbq_op.surface
            if self._bbq_op else self._to_patch_surface(self.geometry)
        )
        dl_sp = BBQKernelSpec(self.spec.family, "double", self.spec.param)
        sl_sp = BBQKernelSpec(self.spec.family, "single", self.spec.param)
        op_dl = (
            self._bbq_op if (self._bbq_op and self._bbq_op.spec.is_double)
            else self._make_bbq_op(surf, dl_sp)
        )
        if self._sl_bbq_op is None:
            self._sl_bbq_op = self._make_bbq_op(surf, sl_sp)
        op_sl, nt = self._sl_bbq_op, surf.n_nodes
        dt = np.complex128 if op_dl.spec.is_complex else np.float64
        w, is_lap = surf.quad_weights, self.spec.family == "laplace"
        area = float(np.sum(w))
        linop_cls: Any = LinearOperator
        linop: LinearOperator = linop_cls(
            (nt, nt),
            matvec=lambda v: (
                0.5 * v + _apply_adjoint_dl_operator(op_dl, v)
                + ((np.dot(w, v) / area) if is_lap else 0.0)
            ),
            dtype=dt,
        )
        ts0, ub_l, its = time.perf_counter(), [], []
        dens = np.empty((len(sc), nt), dt)
        for i, xs in enumerate(sc):
            ub, dudn = greens_boundary_data_3d(surf.nodes, surf.normals, sl_sp, xs)
            ub_l.append(ub)
            sol, ni = self._gmres_one(
                linop, dudn.astype(dt, copy=False),
                rtol=self.config.gmres_tol, check_info=True,
            )
            dens[i] = sol
            its.append(ni)
        solve_s, te0 = time.perf_counter() - ts0, time.perf_counter()
        un, nb = self._eval_off(op_sl, all_t, dens)
        if is_lap:
            for i in range(len(sc)):
                un[i] += float(
                    np.dot(w, np.real(ub_l[i] - op_sl.evaluate(dens[i]))) / area
                )
        return self._assemble_result(
            n_coarse=nt, n_fine=nt, iters_list=its, setup_s=self.setup_time_s,
            solve_s=solve_s, eval_s=time.perf_counter() - te0,
            potentials=un[:, ctx["offset_rand"] :],
            rel_all=self._scalar_rel_errors(un, sc, all_t), n_local_balls=nb,
            cost_summary={"bvp_kind": "neumann", "n_local_balls": int(nb)}, **ctx,
        )

    def solve_neumann_bvp(
        self, source_coord: np.ndarray, targets: np.ndarray, **kw: Any
    ) -> UnifiedBBQResult:
        """Convenience wrapper solving a single-source interior Neumann BVP."""
        return self.solve_neumann_for_sources(
            [np.asarray(source_coord, float)], targets, **kw
        )

    def _solve_stokeslet_dirichlet(
        self, sc: Sequence[np.ndarray], sd: list[dict[str, Any]],
        all_t: np.ndarray, ctx: dict[str, Any],
    ) -> UnifiedBBQResult:
        """Solve 1st-kind 3D Stokeslet interior Dirichlet BVP on any geometry."""
        assert self._bbq_op is not None
        op, surf = self._bbq_op, self._bbq_op.surface
        nd = 3 * surf.n_nodes
        linop_cls: Any = LinearOperator
        linop: LinearOperator = linop_cls(
            (nd, nd),
            matvec=lambda v: op.evaluate(v.reshape(surf.n_nodes, 3)).ravel(),
            dtype=np.float64,
        )
        ts0, dens, forces, its = time.perf_counter(), [], [], []
        df0 = np.array([1.0, -0.5, 0.25])
        for i, xs in enumerate(sc):
            f0 = np.asarray(sd[i].get("force", df0), float).reshape(3)
            forces.append(f0)
            k6 = eval_windowed_kernel(
                surf.nodes[:, None] - xs[None, None], None, self.spec, part="full"
            )
            sol, ni = self._gmres_one(
                linop, _apply_sym6_vec(k6, f0[None]).ravel(),
                rtol=max(self.config.gmres_tol, 1e-10), check_info=False,
            )
            dens.append(sol.reshape(surf.n_nodes, 3))
            its.append(ni)
        solve_s, te0 = time.perf_counter() - ts0, time.perf_counter()
        un, nb = np.empty((len(sc), len(all_t), 3)), 0
        rel = np.empty((len(sc), len(all_t)))
        for i, (xs, f0, sig) in enumerate(zip(sc, forces, dens, strict=True)):
            ui, nbi = op.evaluate_off_surface(all_t, sig, return_ball_count=True)
            un[i], nb = ui, max(nb, int(nbi))
            kt = eval_windowed_kernel(
                all_t[:, None] - xs[None, None], None, self.spec, part="full"
            )
            ue = _apply_sym6_vec(kt, f0[None])
            rel[i] = np.linalg.norm(ui - ue, axis=-1) / np.maximum(
                np.linalg.norm(ue, axis=-1), 1e-30
            )
        return self._assemble_result(
            n_coarse=nd, n_fine=nd, iters_list=its, setup_s=self.setup_time_s,
            solve_s=solve_s, eval_s=time.perf_counter() - te0,
            potentials=un[:, ctx["offset_rand"] :, :], rel_all=rel,
            n_local_balls=nb,
            cost_summary={"mode": self._mode, "n_local_balls": int(nb)}, **ctx,
        )

    def _solve_smooth_bbq(
        self, sc: Sequence[np.ndarray], all_t: np.ndarray, ctx: dict[str, Any]
    ) -> UnifiedBBQResult:
        """Execute smooth single-level BBQ + two-level preconditioned GMRES."""
        assert self._bbq_op is not None and self._bie_op is not None
        surf = self._bbq_op.surface
        sp_ev = BBQKernelSpec(self.spec.family, "single", self.spec.param)
        dt = np.complex128 if self._bie_op.is_complex else np.float64
        ts0, its, mvs = time.perf_counter(), [], []
        dens = np.empty((len(sc), surf.n_nodes), dt)
        for i, xs in enumerate(sc):
            rhs, _ = greens_boundary_data_3d(surf.nodes, surf.normals, sp_ev, xs)
            res = solve_surface_bie_gmres(
                self._bie_op, rhs, preconditioner=self._precond,
                tol=self.config.gmres_tol, restart=self.config.gmres_restart,
                maxiter=self.config.gmres_maxiter,
            )
            dens[i] = res.solution
            its.append(int(res.n_iterations))
            mvs.append(int(res.n_matvecs))
        solve_s, te0 = time.perf_counter() - ts0, time.perf_counter()
        un, nb = self._eval_off(self._bbq_op, all_t, dens)
        m = self._bbq_op.cost_metrics
        return self._assemble_result(
            n_coarse=surf.n_nodes, n_fine=surf.n_nodes, iters_list=its,
            setup_s=self.setup_time_s, solve_s=solve_s,
            eval_s=time.perf_counter() - te0, potentials=un[:, ctx["offset_rand"] :],
            rel_all=self._scalar_rel_errors(un, sc, all_t), n_local_balls=nb,
            cost_summary={
                "preconditioned": self._precond is not None,
                "q_coarse": self.config.q_coarse if self._precond else 0,
                "total_matvecs": int(sum(mvs)),
                "mean_block_rank": float(m.mean_rank),
                "near_apply_flops": int(m.near_apply_flops),
                "far_apply_flops": int(m.far_apply_flops),
                "total_apply_flops": int(m.total_apply_flops),
                "total_setup_flops": int(m.total_setup_flops),
                "n_local_balls": int(nb), "bbq_order": int(self._bbq_op._bbq_order),
            },
            **ctx,
        )

    def _solve_lens_rke_rcip(
        self, sc: Sequence[np.ndarray], all_t: np.ndarray, ctx: dict[str, Any]
    ) -> UnifiedBBQResult:
        """Execute nested RKE-shell RCIP on SphericalLens3D."""
        assert self._lens_backend is not None
        be = self._lens_backend
        un, its, solve_s, eval_s = be.solve_and_evaluate(
            sc, all_t, rtol=self.config.gmres_tol
        )
        comp = float(be.n_fine) / float(be.n_coarse)
        fsc = 8.0 if self.spec.family == "helmholtz" else 2.0
        nm = be.n_phi // 2 + 1
        st_fl = float(nm * max(be.n_sub - 1, 1) * fsc * (14.0 * (2 * be.n_sh) ** 3))
        so_fl = float(nm * float(np.mean(its)) * fsc * (be.n_c_mode**2))
        fn_fl = float(fsc * (be.n_fine**2))
        return self._assemble_result(
            n_coarse=be.n_coarse, n_fine=be.n_fine, iters_list=its,
            setup_s=self.setup_time_s, solve_s=solve_s, eval_s=eval_s,
            potentials=un[:, ctx["offset_rand"] :],
            rel_all=self._scalar_rel_errors(un, sc, all_t),
            cost_summary={
                "mode": "axisymmetric_nested_rke_rcip", "n_phi": be.n_phi,
                "p_u": be.p_u, "n_sub": be.n_sub, "compression_ratio": comp,
                "flops_reduction": comp * comp,
                "setup_equiv_fine_matvecs": st_fl / fn_fl,
                "solve_equiv_fine_matvecs": so_fl / fn_fl,
                "total_cost_in_equiv_fine_matvecs": (st_fl + so_fl) / fn_fl,
            },
            **ctx,
        )

    def _solve_ridge_cheb_rke_rcip(
        self, sc: Sequence[np.ndarray], all_t: np.ndarray, ctx: dict[str, Any]
    ) -> UnifiedBBQResult:
        """Execute hybrid top-L_top + Chebyshev-in-(theta, log gamma) RKE-RCIP."""
        assert self._ridge_op is not None
        op, t0 = self._ridge_op, time.perf_counter()
        results = op.solve_for_sources(
            sc, near_edge_distance=1e-5, rtol=self.config.gmres_tol,
            extra_targets=all_t,
        )
        tot_se = time.perf_counter() - t0
        solve_s = float(sum(r.solve_time_s for r in results))
        its = [int(r.gmres_iters) for r in results]
        rel = np.vstack([np.asarray(r.extra_target_errors, float) for r in results])
        tr = all_t[ctx["offset_rand"] :]
        pots = np.vstack([
            free_space_green_3d(tr, xs, pde=self.spec.family, param=self.spec.param)
            for xs in sc
        ])
        c = compute_ridge_equivalent_fine_matvecs(
            mode="chebyshev_hybrid", n_phi=op.n_phi, p_u=op.p_u, n_sub=op.n_sub,
            gmres_iters=round(float(np.mean(its))), pde=self.spec.family,
            n_cap=len(op.caps_u), l_top=op.l_top, m_theta=op.m_theta,
            m_gamma=op.m_gamma, use_doubling=True, include_unwind_setup=False,
        )
        return self._assemble_result(
            n_coarse=int(c["n_coarse"]), n_fine=int(c["n_fine"]), iters_list=its,
            setup_s=self.setup_time_s, solve_s=solve_s,
            eval_s=max(tot_se - solve_s, 0.0), potentials=pots, rel_all=rel,
            cost_summary={
                "mode": "chebyshev_hybrid_rke_rcip", "n_phi": op.n_phi,
                "p_u": op.p_u, "n_sub": op.n_sub, "l_top": op.l_top,
                "chebyshev_nodes": [op.m_theta, op.m_gamma],
                "compression_ratio": float(c["compression_ratio"]),
                "setup_equiv_fine_matvecs": float(c["setup_equiv_fine_matvecs"]),
                "solve_equiv_fine_matvecs": float(c["solve_equiv_fine_matvecs"]),
                "total_cost_in_equiv_fine_matvecs": float(
                    c["total_cost_in_equiv_fine_matvecs"]
                ),
                "canonical_ridge_interior_mean": float(
                    np.mean([r.err_interior for r in results])
                ),
                "canonical_ridge_near_edge_max": float(
                    np.max([r.err_near_edge for r in results])
                ),
            },
            **ctx,
        )

    def _solve_vertex_rke_rcip(
        self, sd: list[dict[str, Any]], n_targets_per_band: int
    ) -> UnifiedBBQResult:
        """Execute two-stage edge-first + nested RKE vertex-shell RCIP."""
        assert self._vertex_hdom is not None
        res = solve_hardened_3d_vertex_rcip(
            self._vertex_hdom, pde=self.spec.family, param=self.spec.param,
            p_shell=self.config.p_shell, p_core=self.config.p_core,
            n_sub=self.config.n_sub, use_doubling=self.config.use_doubling,
            reuse_congruent_clusters=self.config.reuse_congruent_clusters,
            sources=sd, n_targets_per_band=n_targets_per_band,
            rtol=self.config.gmres_tol,
        )
        its, c = [int(s["gmres_iters"]) for s in res.per_source_summary], res.cost
        return self._assemble_result(
            n_coarse=c.n_outer_shell, n_fine=c.n_fine, iters_list=its,
            setup_s=res.total_setup_time_s, solve_s=res.total_solve_time_s,
            eval_s=res.eval_time_s, potentials=np.empty((res.n_sources, 0)),
            rel_all=None,
            precomputed_errs=(
                res.err_interior_mean, res.err_near_vertex_max,
                res.overall_median_err, res.overall_p95_err, res.overall_max_err,
                res.near_0_5h_source_median_err, res.near_0_5h_source_max_err,
                res.distance_band_summary,
            ),
            cost_summary={
                "mode": "two_stage_vertex_rke_rcip", "p_shell": res.p_shell,
                "p_core": res.p_core, "n_sub": res.n_sub,
                "n_doubled_levels": res.n_doubled_levels,
                "n_outer_shell": c.n_outer_shell, "n_fine": c.n_fine,
                "compression_ratio": float(c.n_fine) / max(c.n_outer_shell, 1),
                "equiv_fine_matvecs_setup": float(c.equiv_fine_matvecs_setup_only),
                "equiv_fine_matvecs_solve_per_rhs": float(
                    c.equiv_fine_matvecs_solve_per_rhs
                ),
                "equiv_fine_matvecs_single_rhs": float(
                    c.equiv_fine_matvecs_single_rhs
                ),
                "equiv_fine_matvecs_amortized_per_rhs": float(
                    c.equiv_fine_matvecs_amortized_per_rhs
                ),
                "n_sources": res.n_sources, "n_random_targets": res.n_random_targets,
                "total_evaluations": res.n_sources * res.n_random_targets,
            },
        )


@dataclass(frozen=True)
class LensComparisonResult:
    """Side-by-side unrefined BBQ vs. Unified RKE-RCIP BBQ on the 60-deg lens."""

    pde: str
    param: float
    classification: BBQFeatureClassification
    unrefined_n_dofs: int
    unified_n_coarse_dofs: int
    unified_n_fine_equivalent_dofs: int
    unrefined_gmres_iters: int
    unified_gmres_iters: int
    unrefined_err_interior: float
    unrefined_err_near_edge: float
    unrefined_median_err: float
    unrefined_max_err: float
    unified_err_interior: float
    unified_err_near_edge: float
    unified_median_err: float
    unified_max_err: float
    interior_improvement_factor: float
    near_edge_improvement_factor: float
    unrefined_result: UnifiedBBQResult
    unified_result: UnifiedBBQResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize the head-to-head 60-degree lens ablation to a dict."""
        skip = {"classification", "unrefined_result", "unified_result"}
        d: dict[str, Any] = {
            f.name: getattr(self, f.name) for f in fields(self) if f.name not in skip
        }
        d["classification"] = self.classification.to_dict()
        return d


def compare_lens_unrefined_vs_unified_bbq(
    *, pde: Literal["laplace", "yukawa", "helmholtz"] = "laplace",
    param: float = 0.0, subdivisions: int = 2, quad_order: int = 8,
    n_phi: int = 32, p_u: int = 10, n_sub: int = 22,
    sources: Sequence[dict[str, Any] | np.ndarray] | None = None,
    n_targets_per_band: int = 30, seed: int = 20261226, tol: float = 1e-10,
) -> LensComparisonResult:
    """Compare unrefined BBQ vs. Unified RKE-RCIP BBQ on the 60-degree lens."""
    lens = SphericalLens3D(radius=0.5, half_angle_deg=30.0)
    lsurf = make_lens_patch_surface(
        lens, subdivisions=subdivisions, quad_order=quad_order
    )
    spec = BBQKernelSpec(family=pde, layer_kind="double", param=param)
    srcs = (
        make_five_exterior_sources_for_geometry(lens)
        if sources is None else list(sources)
    )
    tgts, _, blab, ci, cn = sample_stratified_targets_for_geometry(
        lens, n_per_band=n_targets_per_band, seed=seed
    )
    kw: dict[str, Any] = {
        "canonical_interior": ci, "canonical_near_feature": cn, "band_labels": blab
    }
    ru = UnifiedBBQSurfaceSolver(
        lsurf, UnifiedBBQConfig(
            kernel=spec, tol=min(tol, 1e-8), use_preconditioner=True,
            q_coarse=min(4, max(2, quad_order // 2)), gmres_tol=1e-10,
            allow_unrefined_bbq=True,
        ),
    ).solve_dirichlet_for_sources(srcs, tgts, **kw)
    s_uni = UnifiedBBQSurfaceSolver(
        lsurf, UnifiedBBQConfig(
            kernel=spec, tol=tol, n_phi=n_phi, p_u=p_u, n_sub=n_sub,
            gmres_tol=1e-13, allow_unrefined_bbq=False,
        ),
    )
    rr = s_uni.solve_dirichlet_for_sources(srcs, tgts, **kw)
    ui, un = float(ru.err_interior or 0.0), float(ru.err_near_feature or 0.0)
    ri, rn = float(rr.err_interior or 0.0), float(rr.err_near_feature or 0.0)
    return LensComparisonResult(
        pde, float(param), s_uni.classification, ru.n_coarse_dofs,
        rr.n_coarse_dofs, rr.n_fine_equivalent_dofs, ru.gmres_iters,
        rr.gmres_iters, ui, un, float(ru.overall_median_err or 0.0),
        float(ru.overall_max_err or 0.0), ri, rn,
        float(rr.overall_median_err or 0.0), float(rr.overall_max_err or 0.0),
        ui / max(ri, 1e-16), un / max(rn, 1e-16), ru, rr,
    )
