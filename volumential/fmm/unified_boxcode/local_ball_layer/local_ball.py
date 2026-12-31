# SPDX-License-Identifier: MIT
"""Intrinsic 2D/3D local-ball correction plans and Loopty-C evaluators."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import special
from scipy.spatial import KDTree as cKDTree

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode._local_ball_kernels import (
    compile_local_ball_apply_2d_c,
    compile_local_ball_apply_2d_mrhs_c,
    compile_local_ball_apply_2d_stokeslet_c,
    compile_local_ball_apply_2d_stokeslet_mrhs_c,
    compile_local_ball_apply_3d_scalar_c,
    compile_local_ball_apply_3d_scalar_mrhs_c,
    compile_local_ball_apply_3d_stokeslet_c,
    compile_local_ball_apply_3d_stokeslet_mrhs_c,
    compile_local_ball_build_3d_scalar_c,
    compile_local_ball_build_3d_stokeslet_c,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    CurvePanelMesh2D,
    LayerKernelKind,
    PotentialKind,
    SurfacePanelMesh3D,
)
from volumential.fmm.unified_boxcode.local_ball_layer.quadrature import (
    _build_3d_quadrant_topology,
    _build_3d_ref_duffy_tables,
    _graded_rule_1d,
    _lagrange_matrix_1d,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


def _eval_dl_kernel_2d(
    dx: np.ndarray,
    dy: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
) -> np.ndarray:
    """Evaluate 2D double-layer kernel :math:`\\partial_{n_y} G(x - y)`."""
    r2 = dx * dx + dy * dy
    ndot = dx * nx + dy * ny
    nz = r2 > 1e-28
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.sqrt(safe_r2)
    if kernel_type == "laplace":
        return np.where(nz, ndot / (2.0 * math.pi * safe_r2), 0.0)
    if kernel_type == "yukawa":
        return np.where(
            nz,
            (param * special.k1(param * r) / (2.0 * math.pi * r)) * ndot,
            0.0,
        )
    return np.where(
        nz,
        (0.25j * param * special.hankel1(1, param * r) / r) * ndot,
        0.0,
    )


def _eval_dl_kernel_3d(
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    nz_n: np.ndarray,
    *,
    kernel_type: KernelKind,
    param: float,
) -> np.ndarray:
    """Evaluate 3D double-layer kernel :math:`\\partial_{n_y} G(x - y)`."""
    r2 = dx * dx + dy * dy + dz * dz
    ndot = dx * nx + dy * ny + dz * nz_n
    mask = r2 > 1e-28
    safe_r2 = np.where(mask, r2, 1.0)
    r = np.sqrt(safe_r2)
    base = np.where(mask, ndot / (4.0 * math.pi * r * safe_r2), 0.0)
    if kernel_type == "laplace":
        return base
    if kernel_type == "yukawa":
        pr = param * r
        return base * (1.0 + pr) * np.exp(-pr)
    pr = param * r
    return base * (1.0 - 1j * pr) * np.exp(1j * pr)


@dataclass(frozen=True)
class LocalBallPlan2D:
    """Precomputed 2D panel-local singular correction plan.

    Parameters
    ----------
    c_re:
        Real correction tensor of shape ``(n_panels, q_ord, 3, q_ord)`` for
        scalar potentials or ``(n_panels, 3, q_ord, 3, q_ord)`` for the 3
        symmetric 2D Stokeslet components ``(xx, xy, yy)``.
    c_im:
        Optional imaginary correction tensor for complex Helmholtz.
    pan_nbrs:
        Panel neighbor index table ``(n_panels, 3)`` storing ``(p-1, p, p+1)``
        modulo ``n_panels``.
    mask_r:
        Effective Euclidean mask radius :math:`r_{\\mathrm{mask}}` excluded from
        off-ball List-1 (``0.0`` when List-1 evaluates the punctured sum).
    setup_ms:
        Local-ball plan construction time in milliseconds.
    is_stokeslet:
        Whether *c_re* stores the 3 symmetric 2D Stokeslet components.
    """

    c_re: np.ndarray
    c_im: np.ndarray | None
    pan_nbrs: np.ndarray
    mask_r: float
    setup_ms: float
    is_stokeslet: bool = False


@dataclass(frozen=True)
class LocalBallPlan3D:
    """Precomputed 3D quadrant Duffy / sinh-Duffy local-ball correction plan.

    Parameters
    ----------
    c_re:
        Real correction blocks of shape ``(n_quads, 4, n_t, n_b)`` for scalar
        potentials or ``(n_quads, 4, 6, n_t, n_b)`` for 3D Stokeslet.
    c_im:
        Optional imaginary correction blocks for 3D Helmholtz.
    topo:
        Quadrant topology dictionary from ``_build_3d_quadrant_topology``.
    is_stokeslet:
        Whether *c_re* stores the 6 symmetric 3D Stokeslet components.
    mask_r:
        Effective Euclidean mask radius excluded from off-ball List-1.
    setup_ms:
        Local-ball plan construction time in milliseconds.
    """

    c_re: np.ndarray
    c_im: np.ndarray | None
    topo: dict[str, np.ndarray]
    is_stokeslet: bool
    mask_r: float
    setup_ms: float


def _safe_local_mask_radius_2d(
    mesh: CurvePanelMesh2D, requested_r: float
) -> float:
    """Clamp *requested_r* so no non-neighbor panel node lies inside ``mask_r``."""
    if requested_r <= 0.0:
        return 0.0
    r_cand = min(float(requested_r), 0.92 * mesh.min_panel_h)
    pts = mesh.nodes
    q = mesh.quad_order
    n_p = mesh.n_panels
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=r_cand, output_type="ndarray")
    if len(pairs) == 0:
        return r_cand
    p_i = pairs[:, 0] // q
    p_j = pairs[:, 1] // q
    dpan = np.minimum((p_i - p_j) % n_p, (p_j - p_i) % n_p)
    non_local = dpan > 1
    if not np.any(non_local):
        return r_cand
    bad = pairs[non_local]
    min_bad = float(np.min(np.linalg.norm(pts[bad[:, 0]] - pts[bad[:, 1]], axis=1)))
    return max(0.0, 0.9 * min_bad)


def _safe_local_mask_radius_3d(
    mesh: SurfacePanelMesh3D,
    topo: dict[str, np.ndarray],
    requested_r: float,
) -> float:
    """Clamp *requested_r* so no non-local panel node lies inside ``mask_r``."""
    if requested_r <= 0.0:
        return 0.0
    r_cand = min(float(requested_r), 0.48 * mesh.min_panel_h)
    pts = mesh.nodes
    n_b = mesh.quad_order * mesh.quad_order
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=r_cand, output_type="ndarray")
    if len(pairs) == 0:
        return r_cand
    # Build allowed local panel sets per quadrant
    flat_to_q = topo["flat_to_quad"] // (n_b // 4)
    q_s_pans = topo["quad_s_pans"]
    q_masks = topo["quad_masks"]
    q_i = flat_to_q[pairs[:, 0]]
    p_j = pairs[:, 1] // n_b
    q_j = flat_to_q[pairs[:, 1]]
    p_i = pairs[:, 0] // n_b

    in_i = np.any((q_s_pans[q_i] == p_j[:, None]) & (q_masks[q_i] > 0.5), axis=1)
    in_j = np.any((q_s_pans[q_j] == p_i[:, None]) & (q_masks[q_j] > 0.5), axis=1)
    non_local = ~(in_i & in_j)
    if not np.any(non_local):
        return r_cand
    bad = pairs[non_local]
    min_bad = float(np.min(np.linalg.norm(pts[bad[:, 0]] - pts[bad[:, 1]], axis=1)))
    return max(0.0, 0.9 * min_bad)


def build_local_ball_plan_2d(
    mesh: CurvePanelMesh2D,
    *,
    kernel_type: LayerKernelKind,
    param: float = 0.0,
    potential_kind: PotentialKind = "single",
    tol: float = 1e-6,
    mask_r: float = 0.0,
) -> LocalBallPlan2D:
    """Build exact 2D graded Gauss--Legendre local-ball correction matrices."""
    t0 = time.perf_counter()
    n_p = mesh.n_panels
    q = mesh.quad_order
    gl_x, _ = leggauss(q)
    is_stokes = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    is_cplx = (not is_stokes) and (kernel_type == "helmholtz")
    eff_mask_r = _safe_local_mask_radius_2d(mesh, mask_r)
    sub_r2_min = max(1e-28, eff_mask_r * eff_mask_r)

    if potential_kind == "double" and not is_stokes:
        # 2D double-layer kernel is smooth (C^inf for Laplace, r^2 log r for
        # Yukawa/Helmholtz). Moderate grading avoids float64 cancellation in
        # ((x - y) . n_y) / |x - y|^2 at sub-1e-9 distances.
        n_grade_self = 3 if tol < 1e-7 else 2
        q_sub_self = 14 if tol < 1e-7 else 12
        n_grade_nbr = 3 if tol < 1e-7 else 2
        q_sub_nbr = 14 if tol < 1e-7 else 12
    else:
        n_grade_self = 12 if tol < 1e-7 else 9
        q_sub_self = 8 if tol < 1e-7 else 6
        n_grade_nbr = 6 if tol < 1e-7 else 5
        q_sub_nbr = 12 if tol < 1e-7 else 10

    # Reference fine nodes + Lagrange interpolation for self panel (per target a)
    self_xi_list: list[np.ndarray] = []
    self_w_list: list[np.ndarray] = []
    self_l_list: list[np.ndarray] = []
    for a in range(q):
        xa = float(gl_x[a])
        xl, wl = _graded_rule_1d(
            -1.0, xa, sing_at_left=False, n_grade=n_grade_self, q_sub=q_sub_self
        )
        xr, wr = _graded_rule_1d(
            xa, 1.0, sing_at_left=True, n_grade=n_grade_self, q_sub=q_sub_self
        )
        xi_f = np.concatenate([xl, xr])
        w_f = np.concatenate([wl, wr])
        self_xi_list.append(xi_f)
        self_w_list.append(w_f)
        self_l_list.append(_lagrange_matrix_1d(gl_x, xi_f))
    self_xi = np.stack(self_xi_list, axis=0)  # (q, m_self)
    self_w = np.stack(self_w_list, axis=0)  # (q, m_self)
    self_l = np.stack(self_l_list, axis=0)  # (q, m_self, q)

    # Reference fine nodes for left (sing at +1) and right (sing at -1) neighbors
    xi_left, w_left = _graded_rule_1d(
        -1.0, 1.0, sing_at_left=False, n_grade=n_grade_nbr, q_sub=q_sub_nbr
    )
    l_left = _lagrange_matrix_1d(gl_x, xi_left)  # (m_nbr, q)
    xi_right, w_right = _graded_rule_1d(
        -1.0, 1.0, sing_at_left=True, n_grade=n_grade_nbr, q_sub=q_sub_nbr
    )
    l_right = _lagrange_matrix_1d(gl_x, xi_right)  # (m_nbr, q)

    th_mid = 0.5 * (mesh.theta_edges[:-1] + mesh.theta_edges[1:])
    th_half = 0.5 * (mesh.theta_edges[1:] - mesh.theta_edges[:-1])

    pan_nbrs = np.empty((n_p, 3), dtype=np.int32)
    pan_nbrs[:, 0] = (np.arange(n_p) - 1) % n_p
    pan_nbrs[:, 1] = np.arange(n_p)
    pan_nbrs[:, 2] = (np.arange(n_p) + 1) % n_p

    nodes_pan = mesh.nodes.reshape(n_p, q, 2)
    norms_pan = mesh.normals.reshape(n_p, q, 2)
    w_pan = mesh.quad_weights.reshape(n_p, q)

    if is_stokes:
        inv_4pi = 1.0 / (4.0 * math.pi)
        c_sym = np.zeros((n_p, 3, q, 3, q), dtype=np.float64)

        def _eval_stokes2d(
            dx: np.ndarray, dy: np.ndarray, r2_min: float
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            r2 = dx * dx + dy * dy
            nz = r2 > r2_min
            safe_r2 = np.where(nz, r2, 1.0)
            log_t = np.where(nz, -0.5 * inv_4pi * np.log(safe_r2), 0.0)
            ir2 = np.where(nz, inv_4pi / safe_r2, 0.0)
            return log_t + dx * dx * ir2, dx * dy * ir2, log_t + dy * dy * ir2

        batch_sz = 256
        for p0 in range(0, n_p, batch_sz):
            p1 = min(n_p, p0 + batch_sz)
            pids = np.arange(p0, p1)
            tx = nodes_pan[pids, :, 0]
            ty = nodes_pan[pids, :, 1]

            # 1. Self panel (slot 1)
            th_s = (
                th_mid[pids, None, None]
                + th_half[pids, None, None] * self_xi[None]
            )
            yc, _, ys = mesh.eval_param(th_s)
            wf = ys * th_half[pids, None, None] * self_w[None]
            g_self = _eval_stokes2d(
                tx[:, :, None] - yc[:, :, :, 0],
                ty[:, :, None] - yc[:, :, :, 1],
                1e-28,
            )
            g_sm_self = _eval_stokes2d(
                tx[:, :, None] - nodes_pan[pids, None, :, 0],
                ty[:, :, None] - nodes_pan[pids, None, :, 1],
                sub_r2_min,
            )
            for comp in range(3):
                w_sing = np.einsum("pqm,qmb->pqb", g_self[comp] * wf, self_l)
                w_sm = g_sm_self[comp] * w_pan[pids, None, :]
                c_sym[p0:p1, comp, :, 1, :] = w_sing - w_sm

            # 2. Left (slot 0) and Right (slot 2) neighbors
            for slot, xi_n, w_n, l_n in (
                (0, xi_left, w_left, l_left),
                (2, xi_right, w_right, l_right),
            ):
                nids = pan_nbrs[pids, slot]
                th_n = th_mid[nids, None] + th_half[nids, None] * xi_n[None, :]
                yc_n, _, ys_n = mesh.eval_param(th_n)
                wf_n = ys_n * th_half[nids, None] * w_n[None, :]
                g_n = _eval_stokes2d(
                    tx[:, :, None] - yc_n[:, None, :, 0],
                    ty[:, :, None] - yc_n[:, None, :, 1],
                    1e-28,
                )
                g_sm_n = _eval_stokes2d(
                    tx[:, :, None] - nodes_pan[nids, None, :, 0],
                    ty[:, :, None] - nodes_pan[nids, None, :, 1],
                    sub_r2_min,
                )
                for comp in range(3):
                    w_sing_n = (g_n[comp] * wf_n[:, None, :]) @ l_n
                    w_sm_n = g_sm_n[comp] * w_pan[nids, None, :]
                    c_sym[p0:p1, comp, :, slot, :] = w_sing_n - w_sm_n

        setup_ms = (time.perf_counter() - t0) * 1e3
        return LocalBallPlan2D(
            c_re=np.ascontiguousarray(c_sym, dtype=np.float64),
            c_im=None,
            pan_nbrs=np.ascontiguousarray(pan_nbrs, dtype=np.int32),
            mask_r=eff_mask_r,
            setup_ms=setup_ms,
            is_stokeslet=True,
        )

    scalar_k: KernelKind = (
        "laplace"
        if kernel_type == "laplace"
        else ("yukawa" if kernel_type == "yukawa" else "helmholtz")
    )
    dtype_c = np.complex128 if is_cplx else np.float64
    c_all = np.zeros((n_p, q, 3, q), dtype=dtype_c)

    def _eval_k2d(
        dx: np.ndarray,
        dy: np.ndarray,
        nx: np.ndarray,
        ny: np.ndarray,
    ) -> np.ndarray:
        if potential_kind == "double":
            return _eval_dl_kernel_2d(
                dx, dy, nx, ny, kernel_type=scalar_k, param=param
            )
        r = np.hypot(dx, dy)
        nz = r > 1e-14
        safe = np.where(nz, r, 1.0)
        return np.where(
            nz,
            eval_free_space_kernel(
                safe, dim=2, kernel_type=scalar_k, param=param
            ),
            0.0,
        )

    # Batch over panels in chunks of 256 to keep peak memory small & vectorized
    batch_sz = 256
    for p0 in range(0, n_p, batch_sz):
        p1 = min(n_p, p0 + batch_sz)
        pids = np.arange(p0, p1)
        tx = nodes_pan[pids, :, 0]  # (nb, q)
        ty = nodes_pan[pids, :, 1]  # (nb, q)

        # 1. Self panel (slot 1)
        th_s = th_mid[pids, None, None] + th_half[pids, None, None] * self_xi[None]
        yc, yn, ys = mesh.eval_param(th_s)  # (nb, q, m_self, 2)
        wf = ys * th_half[pids, None, None] * self_w[None]
        dx = tx[:, :, None] - yc[:, :, :, 0]
        dy = ty[:, :, None] - yc[:, :, :, 1]
        kf = _eval_k2d(dx, dy, yn[:, :, :, 0], yn[:, :, :, 1]) * wf
        # Contract (nb, q, m_self) with self_l (q, m_self, q) -> (nb, q, q)
        w_sing_self = np.einsum("pqm,qmb->pqb", kf, self_l)

        # Smooth self subtraction
        dx_s = tx[:, :, None] - nodes_pan[pids, None, :, 0]
        dy_s = ty[:, :, None] - nodes_pan[pids, None, :, 1]
        r2_s = dx_s * dx_s + dy_s * dy_s
        k_sm_self = _eval_k2d(
            dx_s, dy_s, norms_pan[pids, None, :, 0], norms_pan[pids, None, :, 1]
        )
        w_sm_self = np.where(
            r2_s > sub_r2_min, k_sm_self * w_pan[pids, None, :], 0.0
        )
        c_all[p0:p1, :, 1, :] = w_sing_self - w_sm_self

        # 2. Left (slot 0) and Right (slot 2) neighbors
        for slot, xi_n, w_n, l_n in (
            (0, xi_left, w_left, l_left),
            (2, xi_right, w_right, l_right),
        ):
            nids = pan_nbrs[pids, slot]
            th_n = th_mid[nids, None] + th_half[nids, None] * xi_n[None, :]
            yc_n, yn_n, ys_n = mesh.eval_param(th_n)  # (nb, m_nbr, 2)
            wf_n = ys_n * th_half[nids, None] * w_n[None, :]
            dx_n = tx[:, :, None] - yc_n[:, None, :, 0]
            dy_n = ty[:, :, None] - yc_n[:, None, :, 1]
            kf_n = (
                _eval_k2d(dx_n, dy_n, yn_n[:, None, :, 0], yn_n[:, None, :, 1])
                * wf_n[:, None, :]
            )
            w_sing_n = kf_n @ l_n  # (nb, q, q)

            dx_sn = tx[:, :, None] - nodes_pan[nids, None, :, 0]
            dy_sn = ty[:, :, None] - nodes_pan[nids, None, :, 1]
            r2_sn = dx_sn * dx_sn + dy_sn * dy_sn
            k_sm_n = _eval_k2d(
                dx_sn,
                dy_sn,
                norms_pan[nids, None, :, 0],
                norms_pan[nids, None, :, 1],
            )
            w_sm_n = np.where(
                r2_sn > sub_r2_min, k_sm_n * w_pan[nids, None, :], 0.0
            )
            c_all[p0:p1, :, slot, :] = w_sing_n - w_sm_n

    c_re = np.ascontiguousarray(np.real(c_all), dtype=np.float64)
    c_im = (
        np.ascontiguousarray(np.imag(c_all), dtype=np.float64) if is_cplx else None
    )
    setup_ms = (time.perf_counter() - t0) * 1e3
    return LocalBallPlan2D(
        c_re=c_re,
        c_im=c_im,
        pan_nbrs=np.ascontiguousarray(pan_nbrs, dtype=np.int32),
        mask_r=eff_mask_r,
        setup_ms=setup_ms,
    )


def apply_local_ball_2d(
    plan: LocalBallPlan2D,
    sigma: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply 2D local-ball correction plan to scalar or Stokeslet density."""
    t0 = time.perf_counter()
    use_c = native_c_available()

    if plan.is_stokeslet:
        n_p, q = plan.c_re.shape[0], plan.c_re.shape[2]
        is_mrhs = sigma.ndim == 3
        if is_mrhs:
            n_rhs = int(sigma.shape[2])
            f_p = np.ascontiguousarray(
                sigma.reshape(n_p, q, 2, n_rhs), dtype=np.float64
            )
            fx = np.ascontiguousarray(f_p[:, :, 0, :])
            fy = np.ascontiguousarray(f_p[:, :, 1, :])
            if use_c:
                ux = np.empty((n_p, q, n_rhs), dtype=np.float64)
                uy = np.empty((n_p, q, n_rhs), dtype=np.float64)
                compile_local_ball_apply_2d_stokeslet_mrhs_c("float64")(
                    plan.c_re,
                    plan.pan_nbrs,
                    fx,
                    fy,
                    np.float64(0.0),
                    ux,
                    uy,
                )
            else:
                fx_g = fx[plan.pan_nbrs]
                fy_g = fy[plan.pan_nbrs]
                ux = np.einsum("pasb,psbr->par", plan.c_re[:, 0], fx_g) + np.einsum(
                    "pasb,psbr->par", plan.c_re[:, 1], fy_g
                )
                uy = np.einsum("pasb,psbr->par", plan.c_re[:, 1], fx_g) + np.einsum(
                    "pasb,psbr->par", plan.c_re[:, 2], fy_g
                )
            out = np.empty((n_p * q, 2, n_rhs), dtype=np.float64)
            out[:, 0, :] = ux.reshape(n_p * q, n_rhs)
            out[:, 1, :] = uy.reshape(n_p * q, n_rhs)
            return out, (time.perf_counter() - t0) * 1e3

        f_p = np.ascontiguousarray(sigma.reshape(n_p, q, 2), dtype=np.float64)
        fx = np.ascontiguousarray(f_p[:, :, 0])
        fy = np.ascontiguousarray(f_p[:, :, 1])
        if use_c:
            ux = np.empty((n_p, q), dtype=np.float64)
            uy = np.empty((n_p, q), dtype=np.float64)
            compile_local_ball_apply_2d_stokeslet_c("float64")(
                plan.c_re, plan.pan_nbrs, fx, fy, np.float64(0.0), ux, uy
            )
        else:
            fx_g = fx[plan.pan_nbrs]
            fy_g = fy[plan.pan_nbrs]
            ux = np.einsum("pasb,psb->pa", plan.c_re[:, 0], fx_g) + np.einsum(
                "pasb,psb->pa", plan.c_re[:, 1], fy_g
            )
            uy = np.einsum("pasb,psb->pa", plan.c_re[:, 1], fx_g) + np.einsum(
                "pasb,psb->pa", plan.c_re[:, 2], fy_g
            )
        out = np.empty((n_p * q, 2), dtype=np.float64)
        out[:, 0] = ux.reshape(n_p * q)
        out[:, 1] = uy.reshape(n_p * q)
        return out, (time.perf_counter() - t0) * 1e3

    n_p, q = plan.c_re.shape[0], plan.c_re.shape[1]
    is_mrhs = sigma.ndim == 2
    n_rhs = int(sigma.shape[1]) if is_mrhs else 1
    is_cplx_s = bool(np.iscomplexobj(sigma))
    is_cplx_k = plan.c_im is not None

    def _apply_real_block(c_blk: np.ndarray, s_real: np.ndarray) -> np.ndarray:
        if is_mrhs:
            s_p = np.ascontiguousarray(
                s_real.reshape(n_p, q, n_rhs), dtype=np.float64
            )
            if use_c:
                out = np.empty((n_p, q, n_rhs), dtype=np.float64)
                compile_local_ball_apply_2d_mrhs_c("float64")(
                    c_blk, plan.pan_nbrs, s_p, np.float64(0.0), out
                )
                return out.reshape(n_p * q, n_rhs)
            s_gather = s_p[plan.pan_nbrs]  # (n_p, 3, q, n_rhs)
            return np.einsum("pasb,psbr->par", c_blk, s_gather).reshape(
                n_p * q, n_rhs
            )
        s_p = np.ascontiguousarray(s_real.reshape(n_p, q), dtype=np.float64)
        if use_c:
            out = np.empty((n_p, q), dtype=np.float64)
            compile_local_ball_apply_2d_c("float64")(
                c_blk, plan.pan_nbrs, s_p, np.float64(0.0), out
            )
            return out.reshape(n_p * q)
        s_gather = s_p[plan.pan_nbrs]
        return np.einsum("pasb,psb->pa", c_blk, s_gather).reshape(n_p * q)

    s_re = np.ascontiguousarray(np.real(sigma), dtype=np.float64)
    out_re = _apply_real_block(plan.c_re, s_re)
    out_im: np.ndarray | None = None
    if is_cplx_k:
        assert plan.c_im is not None
        out_im = _apply_real_block(plan.c_im, s_re)
    if is_cplx_s:
        s_im = np.ascontiguousarray(np.imag(sigma), dtype=np.float64)
        add_im = _apply_real_block(plan.c_re, s_im)
        out_im = add_im if out_im is None else (out_im + add_im)
        if is_cplx_k:
            assert plan.c_im is not None
            out_re = out_re - _apply_real_block(plan.c_im, s_im)

    pot = (out_re + 1j * out_im) if out_im is not None else out_re
    return pot, (time.perf_counter() - t0) * 1e3


def build_local_ball_plan_3d(
    mesh: SurfacePanelMesh3D,
    *,
    kernel_type: LayerKernelKind,
    param: float = 0.0,
    potential_kind: PotentialKind = "single",
    tol: float = 1e-6,
    mask_r: float = 0.0,
) -> LocalBallPlan3D:
    """Build 3D quadrant Duffy + sinh-Duffy local-ball correction plan."""
    t0 = time.perf_counter()
    topo = _build_3d_quadrant_topology(mesh)
    eff_mask_r = _safe_local_mask_radius_3d(mesh, topo, mask_r)
    sub_r2_min = max(1e-28, eff_mask_r * eff_mask_r)

    ref_tabs = _build_3d_ref_duffy_tables(mesh.quad_order, tol)
    n_quads = len(topo["quad_t_pan"])
    half_q = mesh.quad_order // 2
    n_t = half_q * half_q
    n_b = mesh.quad_order * mesh.quad_order

    pan_x = np.ascontiguousarray(mesh.panel_nodes[:, :, 0], dtype=np.float64)
    pan_y = np.ascontiguousarray(mesh.panel_nodes[:, :, 1], dtype=np.float64)
    pan_z = np.ascontiguousarray(mesh.panel_nodes[:, :, 2], dtype=np.float64)
    pan_nx = np.ascontiguousarray(mesh.panel_normals[:, :, 0], dtype=np.float64)
    pan_ny = np.ascontiguousarray(mesh.panel_normals[:, :, 1], dtype=np.float64)
    pan_nz = np.ascontiguousarray(mesh.panel_normals[:, :, 2], dtype=np.float64)
    pan_jac = np.ascontiguousarray(mesh.panel_jacobians, dtype=np.float64)
    pan_w = np.ascontiguousarray(mesh.panel_weights, dtype=np.float64)

    is_stokes = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    slot_names = ("self", "edge1", "edge2", "corner")

    if not native_c_available():
        raise RuntimeError(
            "3D local-ball Duffy builder requires the Native-C Loopty backend"
        )

    if is_stokes:
        fn_st = compile_local_ball_build_3d_stokeslet_c("float64")
        c_sym = np.empty((n_quads, 4, 6, n_t, n_b), dtype=np.float64)
        for s_idx, s_name in enumerate(slot_names):
            l_ref, w_ref = ref_tabs[s_name]
            c_slot = np.empty((n_quads, 6, n_t, n_b), dtype=np.float64)
            fn_st(
                pan_x,
                pan_y,
                pan_z,
                pan_jac,
                pan_w,
                topo["quad_t_pan"],
                topo["quad_t_nodes"],
                np.ascontiguousarray(topo["quad_s_pans"][:, s_idx]),
                np.ascontiguousarray(topo["quad_s_perms"][:, s_idx]),
                np.ascontiguousarray(topo["quad_masks"][:, s_idx]),
                topo["d4_perms"],
                l_ref,
                w_ref,
                np.float64(1.0 / (8.0 * math.pi)),
                np.float64(sub_r2_min),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                c_slot,
            )
            c_sym[:, s_idx] = c_slot
        setup_ms = (time.perf_counter() - t0) * 1e3
        return LocalBallPlan3D(
            c_re=np.ascontiguousarray(c_sym, dtype=np.float64),
            c_im=None,
            topo=topo,
            is_stokeslet=True,
            mask_r=eff_mask_r,
            setup_ms=setup_ms,
        )

    kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]
    is_dbl = 1 if potential_kind == "double" else 0
    fn_sc = compile_local_ball_build_3d_scalar_c(kid, is_dbl, "float64")

    c_re = np.empty((n_quads, 4, n_t, n_b), dtype=np.float64)
    c_im = (
        np.empty((n_quads, 4, n_t, n_b), dtype=np.float64) if kid == 2 else None
    )
    for s_idx, s_name in enumerate(slot_names):
        l_ref, w_ref = ref_tabs[s_name]
        cr_slot = np.empty((n_quads, n_t, n_b), dtype=np.float64)
        ci_slot = np.empty((n_quads, n_t, n_b), dtype=np.float64)
        if is_dbl == 1:
            fn_sc(
                pan_x,
                pan_y,
                pan_z,
                pan_nx,
                pan_ny,
                pan_nz,
                pan_jac,
                pan_w,
                topo["quad_t_pan"],
                topo["quad_t_nodes"],
                np.ascontiguousarray(topo["quad_s_pans"][:, s_idx]),
                np.ascontiguousarray(topo["quad_s_perms"][:, s_idx]),
                np.ascontiguousarray(topo["quad_masks"][:, s_idx]),
                topo["d4_perms"],
                l_ref,
                w_ref,
                np.float64(param),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(sub_r2_min),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                cr_slot,
                ci_slot,
            )
        else:
            fn_sc(
                pan_x,
                pan_y,
                pan_z,
                pan_jac,
                pan_w,
                topo["quad_t_pan"],
                topo["quad_t_nodes"],
                np.ascontiguousarray(topo["quad_s_pans"][:, s_idx]),
                np.ascontiguousarray(topo["quad_s_perms"][:, s_idx]),
                np.ascontiguousarray(topo["quad_masks"][:, s_idx]),
                topo["d4_perms"],
                l_ref,
                w_ref,
                np.float64(param),
                np.float64(1.0 / (4.0 * math.pi)),
                np.float64(sub_r2_min),
                np.float64(1e-28),
                np.float64(1.0),
                np.float64(0.0),
                cr_slot,
                ci_slot,
            )
        c_re[:, s_idx] = cr_slot
        if c_im is not None:
            c_im[:, s_idx] = ci_slot

    setup_ms = (time.perf_counter() - t0) * 1e3
    return LocalBallPlan3D(
        c_re=np.ascontiguousarray(c_re, dtype=np.float64),
        c_im=(
            np.ascontiguousarray(c_im, dtype=np.float64)
            if c_im is not None
            else None
        ),
        topo=topo,
        is_stokeslet=False,
        mask_r=eff_mask_r,
        setup_ms=setup_ms,
    )


def apply_local_ball_3d(
    plan: LocalBallPlan3D,
    density: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Apply 3D quadrant local-ball correction blocks to scalar or Stokes density."""
    t0 = time.perf_counter()
    topo = plan.topo
    n_quads = len(topo["quad_t_pan"])
    n_panels = n_quads // 4
    n_t = topo["quad_t_nodes"].shape[1]
    n_b = n_t * 4
    flat_to_quad = topo["flat_to_quad"]

    if plan.is_stokeslet:
        # density shape: (N, 3) or (N, 3, K)
        is_mrhs = density.ndim == 3
        if is_mrhs:
            n_rhs = int(density.shape[2])
            f_p = np.ascontiguousarray(
                density.reshape(n_panels, n_b, 3, n_rhs), dtype=np.float64
            )
            fx = np.ascontiguousarray(f_p[:, :, 0, :])
            fy = np.ascontiguousarray(f_p[:, :, 1, :])
            fz = np.ascontiguousarray(f_p[:, :, 2, :])
            ux = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            uy = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            uz = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            compile_local_ball_apply_3d_stokeslet_mrhs_c("float64")(
                plan.c_re,
                topo["quad_s_pans"],
                topo["quad_s_perms"],
                topo["d4_perms"],
                fx,
                fy,
                fz,
                np.float64(0.0),
                ux,
                uy,
                uz,
            )
            out = np.empty((n_panels * n_b, 3, n_rhs), dtype=np.float64)
            out[:, 0, :] = ux.reshape(-1, n_rhs)[flat_to_quad]
            out[:, 1, :] = uy.reshape(-1, n_rhs)[flat_to_quad]
            out[:, 2, :] = uz.reshape(-1, n_rhs)[flat_to_quad]
            return out, (time.perf_counter() - t0) * 1e3

        f_p = np.ascontiguousarray(
            density.reshape(n_panels, n_b, 3), dtype=np.float64
        )
        fx = np.ascontiguousarray(f_p[:, :, 0])
        fy = np.ascontiguousarray(f_p[:, :, 1])
        fz = np.ascontiguousarray(f_p[:, :, 2])
        ux = np.empty((n_quads, n_t), dtype=np.float64)
        uy = np.empty((n_quads, n_t), dtype=np.float64)
        uz = np.empty((n_quads, n_t), dtype=np.float64)
        compile_local_ball_apply_3d_stokeslet_c("float64")(
            plan.c_re,
            topo["quad_s_pans"],
            topo["quad_s_perms"],
            topo["d4_perms"],
            fx,
            fy,
            fz,
            np.float64(0.0),
            ux,
            uy,
            uz,
        )
        out = np.empty((n_panels * n_b, 3), dtype=np.float64)
        out[:, 0] = ux.ravel()[flat_to_quad]
        out[:, 1] = uy.ravel()[flat_to_quad]
        out[:, 2] = uz.ravel()[flat_to_quad]
        return out, (time.perf_counter() - t0) * 1e3

    # Scalar 3D local-ball apply
    is_mrhs = density.ndim == 2
    n_rhs = int(density.shape[1]) if is_mrhs else 1
    is_cplx_s = bool(np.iscomplexobj(density))
    is_cplx_k = plan.c_im is not None

    def _apply_real(c_blk: np.ndarray, s_real: np.ndarray) -> np.ndarray:
        if is_mrhs:
            s_p = np.ascontiguousarray(
                s_real.reshape(n_panels, n_b, n_rhs), dtype=np.float64
            )
            q_out = np.empty((n_quads, n_t, n_rhs), dtype=np.float64)
            compile_local_ball_apply_3d_scalar_mrhs_c("float64")(
                c_blk,
                topo["quad_s_pans"],
                topo["quad_s_perms"],
                topo["d4_perms"],
                s_p,
                np.float64(0.0),
                q_out,
            )
            return np.ascontiguousarray(q_out.reshape(-1, n_rhs)[flat_to_quad])
        s_p = np.ascontiguousarray(s_real.reshape(n_panels, n_b), dtype=np.float64)
        q_out = np.empty((n_quads, n_t), dtype=np.float64)
        compile_local_ball_apply_3d_scalar_c("float64")(
            c_blk,
            topo["quad_s_pans"],
            topo["quad_s_perms"],
            topo["d4_perms"],
            s_p,
            np.float64(0.0),
            q_out,
        )
        return np.ascontiguousarray(q_out.ravel()[flat_to_quad])

    s_re = np.ascontiguousarray(np.real(density), dtype=np.float64)
    out_re = _apply_real(plan.c_re, s_re)
    out_im: np.ndarray | None = None
    if is_cplx_k:
        assert plan.c_im is not None
        out_im = _apply_real(plan.c_im, s_re)
    if is_cplx_s:
        s_im = np.ascontiguousarray(np.imag(density), dtype=np.float64)
        add_im = _apply_real(plan.c_re, s_im)
        out_im = add_im if out_im is None else (out_im + add_im)
        if is_cplx_k:
            assert plan.c_im is not None
            out_re = out_re - _apply_real(plan.c_im, s_im)

    pot = (out_re + 1j * out_im) if out_im is not None else out_re
    return pot, (time.perf_counter() - t0) * 1e3

