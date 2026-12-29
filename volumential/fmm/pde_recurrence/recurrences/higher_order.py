# SPDX-License-Identifier: MIT
"""Anisotropic elliptic, polyharmonic, and multi-Helmholtz recurrence bases."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.pde_recurrence.recurrences.bessel import (
    _quantize_param,
    _radial_l2_norms_bessel,
    eval_helmholtz_2d,
    eval_helmholtz_3d,
    eval_yukawa_2d,
    eval_yukawa_3d,
    reduced_cylindrical_bessel_i,
    reduced_cylindrical_bessel_j,
    reduced_spherical_bessel_i,
    reduced_spherical_bessel_j,
)
from volumential.fmm.pde_recurrence.recurrences.laplace import (
    _as_points,
    _column_equilibrate,
    _default_radius,
    eval_laplace_2d,
    eval_laplace_3d,
)
from volumential.fmm.pde_recurrence.symmetry import PDESymmetryResult


# ---------------------------------------------------------------------------
# 6. Anisotropic 2nd-Order Elliptic & Convection-Diffusion Evaluator
# ---------------------------------------------------------------------------


def eval_anisotropic_elliptic(
    pts: np.ndarray,
    order: int,
    sym: PDESymmetryResult,
    *,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate recurrence basis for an anisotropic / convection--diffusion PDE.

    Applies :math:`\\tilde{\\mathbf{x}} = L^{-1}\\mathbf{x}` and exponential
    gauge :math:`u(\\mathbf{x}) = e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}
    v(\\tilde{\\mathbf{x}})` with exact chain- and product-rule gradients.
    """
    if sym.family not in ("laplace", "helmholtz", "yukawa"):
        raise ValueError(
            f"eval_anisotropic_elliptic expects 2nd-order scalar family, "
            f"got {sym.family!r}"
        )
    dim = sym.dim
    x_arr = _as_points(pts, dim)
    r_sc = _default_radius(dim, radius)

    if sym.affine_matrix is None:
        l_inv = np.eye(dim, dtype=np.float64)
        x_tilde = x_arr
        r_tilde = r_sc
    else:
        l_inv = np.linalg.inv(sym.affine_matrix)
        x_tilde = x_arr @ l_inv.T
        # Bound ||L^{-1} x|| <= ||L^{-1}||_2 * R so x_tilde stays in B_{r_tilde}^d
        op_norm = float(np.linalg.norm(l_inv, ord=2))
        r_tilde = r_sc * op_norm

    if sym.family == "laplace":
        iso_res = (
            eval_laplace_2d(x_tilde, order, radius=r_tilde, return_grad=return_grad)
            if dim == 2
            else eval_laplace_3d(
                x_tilde, order, radius=r_tilde, return_grad=return_grad
            )
        )
    elif sym.family == "helmholtz":
        k_val = sym.k or 0.0
        iso_res = (
            eval_helmholtz_2d(
                x_tilde, order, k_val, radius=r_tilde, return_grad=return_grad
            )
            if dim == 2
            else eval_helmholtz_3d(
                x_tilde, order, k_val, radius=r_tilde, return_grad=return_grad
            )
        )
    else:
        kap_val = sym.kappa or 0.0
        iso_res = (
            eval_yukawa_2d(
                x_tilde, order, kap_val, radius=r_tilde, return_grad=return_grad
            )
            if dim == 2
            else eval_yukawa_3d(
                x_tilde, order, kap_val, radius=r_tilde, return_grad=return_grad
            )
        )

    if return_grad:
        assert isinstance(iso_res, tuple)
        v_vals, v_grad = iso_res
    else:
        assert isinstance(iso_res, np.ndarray)
        v_vals = iso_res
        v_grad = None

    if sym.drift_vector is not None:
        b_tilde = np.asarray(sym.drift_vector, dtype=np.float64)
        gauge = np.exp(-(x_tilde @ b_tilde))
        vals = v_vals * gauge[:, None]
        if v_grad is not None:
            # grad_xtilde(e^{-b.xt} v) = e^{-b.xt} (grad_xt v - v * b)
            g_tilde = (v_grad - v_vals[:, :, None] * b_tilde[None, None, :]) * gauge[
                :, None, None
            ]
            # grad_x = L^{-T} grad_xtilde -> right multiply by L^{-1}
            grad = np.einsum("nmk,kj->nmj", g_tilde, l_inv)
        else:
            grad = None
    else:
        vals = v_vals
        grad = None if v_grad is None else np.einsum("nmk,kj->nmj", v_grad, l_inv)

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    assert grad is not None
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


# ---------------------------------------------------------------------------
# 7. Polyharmonic (Almansi-Jacobi) & Screened Biharmonic / Multi-Helmholtz
# ---------------------------------------------------------------------------


def _jacobi_p0_beta(
    j_max: int, beta: float, t: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Jacobi polynomials :math:`P_j^{(0, \\beta)}(t)` and their
    derivatives :math:`\\frac{d}{dt} P_j^{(0, \\beta)}(t)` for ``j = 0..j_max``.
    """
    n_pts = t.shape[0]
    p_vals = np.empty((n_pts, j_max + 1), dtype=np.float64)
    dp_vals = np.zeros((n_pts, j_max + 1), dtype=np.float64)
    p_vals[:, 0] = 1.0
    if j_max >= 1:
        p_vals[:, 1] = 0.5 * ((beta + 2.0) * t - beta)
        dp_vals[:, 1] = 0.5 * (beta + 2.0)
    for j in range(1, j_max):
        # Standard 3-term Jacobi recurrence for alpha = 0, beta = beta:
        # 2(j+1)(j+b+1)(2j+b) P_{j+1} =
        #   (2j+b+1)[(2j+b+2)(2j+b) t - b^2] P_j - 2 j (j+b)(2j+b+2) P_{j-1}
        a1 = 2.0 * (j + 1.0) * (j + beta + 1.0) * (2.0 * j + beta)
        a2 = (2.0 * j + beta + 1.0) * (2.0 * j + beta + 2.0) * (2.0 * j + beta)
        a3 = -(2.0 * j + beta + 1.0) * (beta * beta)
        a4 = 2.0 * j * (j + beta) * (2.0 * j + beta + 2.0)
        p_vals[:, j + 1] = (
            (a2 * t + a3) * p_vals[:, j] - a4 * p_vals[:, j - 1]
        ) / a1
        dp_vals[:, j + 1] = (
            a2 * p_vals[:, j]
            + (a2 * t + a3) * dp_vals[:, j]
            - a4 * dp_vals[:, j - 1]
        ) / a1
    return p_vals, dp_vals


def eval_polyharmonic(
    pts: np.ndarray,
    order: int,
    *,
    dim: int = 3,
    polyharmonic_order: int = 2,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`L^2(\\hat{B}^d)`-orthonormal Almansi--Jacobi polyharmonic
    basis for :math:`\\Delta^m u = 0` of total polynomial degree ``<= order``.

    Each mode has the form
    :math:`\\sqrt{\\frac{4j + 2n + d}{2n + d}}\\,
    P_j^{(0, n + d/2 - 1)}(2\\hat{r}^2 - 1)\\,
    \\Phi_{n,\\ell}^{\\text{lap}}(\\hat{\\mathbf{x}})` for ``j = 0..m-1`` and
    ``n = 0..order - 2*j``.
    """
    p = int(order)
    m_ord = int(polyharmonic_order)
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    if m_ord < 1:
        raise ValueError(f"polyharmonic_order must be >= 1, got {m_ord!r}")
    x_arr = _as_points(pts, dim)
    r_sc = _default_radius(dim, radius)
    inv_r = 1.0 / r_sc
    inv_r2 = inv_r * inv_r
    r2_hat = np.sum((x_arr * inv_r) ** 2, axis=1)
    t_var = 2.0 * r2_hat - 1.0

    lap_res = (
        eval_laplace_2d(x_arr, p, radius=r_sc, return_grad=return_grad)
        if dim == 2
        else eval_laplace_3d(x_arr, p, radius=r_sc, return_grad=return_grad)
    )
    if return_grad:
        assert isinstance(lap_res, tuple)
        h_vals, h_grad = lap_res
    else:
        assert isinstance(lap_res, np.ndarray)
        h_vals = lap_res
        h_grad = None

    val_blocks: list[np.ndarray] = []
    grad_blocks: list[np.ndarray] = []

    for j in range(m_ord):
        n_max = p - 2 * j
        if n_max < 0:
            break
        for n in range(n_max + 1):
            if dim == 2:
                sl = slice(0, 1) if n == 0 else slice(2 * n - 1, 2 * n + 1)
            else:
                sl = slice(n * n, (n + 1) * (n + 1))

            beta = float(n) + 0.5 * float(dim) - 1.0
            pj_all, dpj_all = _jacobi_p0_beta(j, beta, t_var)
            norm_fac = math.sqrt(float(4 * j + 2 * n + dim) / float(2 * n + dim))
            qj = norm_fac * pj_all[:, j]
            hn = h_vals[:, sl]
            val_blocks.append(hn * qj[:, None])

            if h_grad is not None:
                # d(qj(2*r_hat^2 - 1))/dx = 4 * inv_r^2 * norm_fac * dpj * x
                dq_rad = (4.0 * inv_r2 * norm_fac) * dpj_all[:, j]
                g_block = (
                    h_grad[:, sl, :] * qj[:, None, None]
                    + (hn * dq_rad[:, None])[:, :, None] * x_arr[:, None, :]
                )
                grad_blocks.append(g_block)

    vals = np.concatenate(val_blocks, axis=1)
    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    grad = np.concatenate(grad_blocks, axis=1)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


@lru_cache(maxsize=128)
def _screened_biharmonic_radial_gram(
    dim: int, order: int, alpha_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2x2 radial Gram--Schmidt projection coefficients per degree ``n``
    so the Laplace + Yukawa pair is strictly :math:`L^2(\\hat{B}^d)`-orthonormal
    and smoothly converges to Almansi--Jacobi as :math:`\\kappa R \\to 0`.
    """
    p = int(order)
    alpha = float(alpha_key)
    q = max(2 * p + 24, math.ceil(2.5 * alpha) + 24)
    t_gl, w_gl = leggauss(q)
    r_hat = 0.5 * (t_gl + 1.0)
    w_r = 0.5 * w_gl
    z_q = alpha * r_hat

    if dim == 2:
        fn = reduced_cylindrical_bessel_i(p, z_q, exp_shift=alpha)
    else:
        fn = reduced_spherical_bessel_i(p, z_q, exp_shift=alpha)

    rad_norms = _radial_l2_norms_bessel(dim, p, "yukawa", alpha_key)
    # Normalized Laplace radial function: u_0(r) = sqrt(2n+d) * r^n
    # Normalized Yukawa radial function: u_1(r) = (f_n(alpha*r) / rad_norms[n]) * r^n
    # Orthogonalize u_1 against u_0: v_1 = (u_1 - c_proj * u_0) / norm_perp
    c_proj = np.empty(p + 1, dtype=np.float64)
    inv_perp = np.empty(p + 1, dtype=np.float64)
    for n in range(p + 1):
        w_rad = w_r * (r_hat ** (2 * n + dim - 1))
        u0 = math.sqrt(float(2 * n + dim))
        u1 = fn[:, n] / rad_norms[n]
        proj = float(np.sum(w_rad * u0 * u1))
        diff = u1 - proj * u0
        norm_sq = float(np.sum(w_rad * diff * diff))
        c_proj[n] = proj
        inv_perp[n] = 1.0 / math.sqrt(max(norm_sq, 1e-300))

    c_proj.setflags(write=False)
    inv_perp.setflags(write=False)
    return c_proj, inv_perp


def eval_screened_biharmonic(
    pts: np.ndarray,
    order: int,
    kappa: float,
    *,
    dim: int = 3,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate :math:`L^2(\\hat{B}^d)`-orthonormal basis for screened biharmonic
    :math:`(\\Delta^2 - \\kappa^2 \\Delta) u = 0` via exact per-degree
    Laplace + Yukawa radial Gram--Schmidt.
    """
    p = int(order)
    kap = abs(float(kappa))
    r_sc = _default_radius(dim, radius)
    if kap * r_sc < 1e-5:
        return eval_polyharmonic(
            pts,
            p,
            dim=dim,
            polyharmonic_order=2,
            radius=r_sc,
            return_grad=return_grad,
            equilibrate=equilibrate,
        )

    lap_res = (
        eval_laplace_2d(pts, p, radius=r_sc, return_grad=return_grad)
        if dim == 2
        else eval_laplace_3d(pts, p, radius=r_sc, return_grad=return_grad)
    )
    yuk_order = max(p - 2, 0)
    yuk_res = (
        eval_yukawa_2d(pts, yuk_order, kap, radius=r_sc, return_grad=return_grad)
        if dim == 2
        else eval_yukawa_3d(
            pts, yuk_order, kap, radius=r_sc, return_grad=return_grad
        )
    )

    if return_grad:
        assert isinstance(lap_res, tuple) and isinstance(yuk_res, tuple)
        u0, g0 = lap_res
        u1, g1 = yuk_res
    else:
        assert isinstance(lap_res, np.ndarray) and isinstance(yuk_res, np.ndarray)
        u0, g0 = lap_res, None
        u1, g1 = yuk_res, None

    c_proj, inv_perp = _screened_biharmonic_radial_gram(
        dim, yuk_order, _quantize_param(kap * r_sc)
    )
    n_yuk = u1.shape[1]
    deg_map = np.empty(n_yuk, dtype=np.int32)
    if dim == 2:
        deg_map[0] = 0
        for n in range(1, yuk_order + 1):
            deg_map[2 * n - 1] = n
            deg_map[2 * n] = n
    else:
        for n in range(yuk_order + 1):
            deg_map[n * n : (n + 1) * (n + 1)] = n

    cp = c_proj[deg_map]
    ip = inv_perp[deg_map]
    u1_orth = (u1 - u0[:, :n_yuk] * cp[None, :]) * ip[None, :]
    vals = np.concatenate([u0, u1_orth], axis=1)

    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    assert g0 is not None and g1 is not None
    g1_orth = (g1 - g0[:, :n_yuk, :] * cp[None, :, None]) * ip[None, :, None]
    grad = np.concatenate([g0, g1_orth], axis=1)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


def eval_multi_helmholtz(
    pts: np.ndarray,
    order: int,
    roots: tuple[tuple[complex, int], ...],
    *,
    dim: int = 3,
    radius: float | None = None,
    return_grad: bool = False,
    equilibrate: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate recurrence basis for factored isotropic operator
    :math:`\\prod_j (\\Delta - r_j)^{m_j} u = 0` with real roots ``r_j``.
    """
    # Fast exact path for screened biharmonic Delta(Delta - kappa^2)
    if (
        len(roots) == 2
        and roots[0][1] == 1
        and roots[1][1] == 1
        and abs(roots[0][0]) <= 1e-10
        and abs(roots[1][0].imag) <= 1e-10
        and roots[1][0].real > 0.0
    ):
        return eval_screened_biharmonic(
            pts,
            order,
            math.sqrt(roots[1][0].real),
            dim=dim,
            radius=radius,
            return_grad=return_grad,
            equilibrate=equilibrate,
        )

    r_sc = _default_radius(dim, radius)
    p = int(order)

    # Validate roots and build per-branch descriptors + raw evaluated blocks.
    # Each branch entry stores (kind, param, deg_max, layer_j, block_slices_by_n)
    branch_specs: list[tuple[str, float, int, int]] = []
    branch_vals: list[np.ndarray] = []
    branch_grads: list[np.ndarray | None] = []
    # For each branch, map degree n -> column slice within that branch's array
    branch_deg_slices: list[dict[int, slice]] = []

    def _harmonic_slice(n: int) -> slice:
        if dim == 2:
            return slice(0, 1) if n == 0 else slice(2 * n - 1, 2 * n + 1)
        return slice(n * n, (n + 1) * (n + 1))

    for idx_r, (root, mult) in enumerate(roots):
        if abs(root.imag) > 1e-8:
            raise ValueError(
                f"Complex roots ({root!r}) are not supported by real recurrence."
            )
        r_real = float(root.real)
        deg_i = max(p - 2 * idx_r, 0)
        if abs(r_real) <= 1e-10:
            res = eval_polyharmonic(
                pts,
                deg_i,
                dim=dim,
                polyharmonic_order=mult,
                radius=r_sc,
                return_grad=return_grad,
            )
            if return_grad:
                assert isinstance(res, tuple)
                v_blk, g_blk = res[0], res[1]
            else:
                assert isinstance(res, np.ndarray)
                v_blk, g_blk = res, None
            # Split Almansi-Jacobi layers j = 0 .. mult-1 into individual radial
            # branches so each degree n can be QR-orthogonalized across all roots.
            col_off = 0
            for j in range(mult):
                n_max_j = deg_i - 2 * j
                if n_max_j < 0:
                    break
                sl_map: dict[int, slice] = {}
                start_j = col_off
                for n in range(n_max_j + 1):
                    w_n = (
                        1
                        if (dim == 2 and n == 0)
                        else (2 if dim == 2 else 2 * n + 1)
                    )
                    sl_map[n] = slice(col_off - start_j, col_off - start_j + w_n)
                    col_off += w_n
                branch_specs.append(("poly", 0.0, n_max_j, j))
                branch_vals.append(v_blk[:, start_j:col_off])
                branch_grads.append(
                    None if g_blk is None else g_blk[:, start_j:col_off, :]
                )
                branch_deg_slices.append(sl_map)
        elif r_real < 0.0:
            if mult != 1:
                raise ValueError(
                    "Repeated nonzero Helmholtz roots are not yet supported."
                )
            k_val = math.sqrt(-r_real)
            res = (
                eval_helmholtz_2d(
                    pts, deg_i, k_val, radius=r_sc, return_grad=return_grad
                )
                if dim == 2
                else eval_helmholtz_3d(
                    pts, deg_i, k_val, radius=r_sc, return_grad=return_grad
                )
            )
            if return_grad:
                assert isinstance(res, tuple)
                v_blk, g_blk = res[0], res[1]
            else:
                assert isinstance(res, np.ndarray)
                v_blk, g_blk = res, None
            branch_specs.append(("helmholtz", k_val * r_sc, deg_i, 0))
            branch_vals.append(v_blk)
            branch_grads.append(g_blk)
            branch_deg_slices.append(
                {n: _harmonic_slice(n) for n in range(deg_i + 1)}
            )
        else:
            if mult != 1:
                raise ValueError(
                    "Repeated nonzero Yukawa roots are not yet supported."
                )
            kap_val = math.sqrt(r_real)
            res = (
                eval_yukawa_2d(
                    pts, deg_i, kap_val, radius=r_sc, return_grad=return_grad
                )
                if dim == 2
                else eval_yukawa_3d(
                    pts, deg_i, kap_val, radius=r_sc, return_grad=return_grad
                )
            )
            if return_grad:
                assert isinstance(res, tuple)
                v_blk, g_blk = res[0], res[1]
            else:
                assert isinstance(res, np.ndarray)
                v_blk, g_blk = res, None
            branch_specs.append(("yukawa", kap_val * r_sc, deg_i, 0))
            branch_vals.append(v_blk)
            branch_grads.append(g_blk)
            branch_deg_slices.append(
                {n: _harmonic_slice(n) for n in range(deg_i + 1)}
            )

    # Exact per-degree L2(B^d) radial QR orthogonalization across all branches
    max_alpha = max((spec[1] for spec in branch_specs), default=0.0)
    q_rad = max(2 * p + 24, math.ceil(2.5 * max_alpha) + 24)
    t_gl, w_gl = leggauss(q_rad)
    r_hat = 0.5 * (t_gl + 1.0)
    w_r = 0.5 * w_gl
    t_var_q = 2.0 * (r_hat * r_hat) - 1.0

    # Precompute normalized radial factors f_{b, n}(r_hat) (excluding r_hat^n)
    rad_profiles: list[np.ndarray] = []
    for kind, alpha, deg_max, layer_j in branch_specs:
        prof = np.empty((q_rad, deg_max + 1), dtype=np.float64)
        if kind == "poly":
            for n in range(deg_max + 1):
                beta = float(n) + 0.5 * float(dim) - 1.0
                pj_all, _ = _jacobi_p0_beta(layer_j, beta, t_var_q)
                fac = math.sqrt(float(4 * layer_j + 2 * n + dim))
                prof[:, n] = fac * pj_all[:, layer_j]
        else:
            z_q = alpha * r_hat
            if kind == "helmholtz":
                fn_q = (
                    reduced_cylindrical_bessel_j(deg_max, z_q)
                    if dim == 2
                    else reduced_spherical_bessel_j(deg_max, z_q)
                )
            else:
                fn_q = (
                    reduced_cylindrical_bessel_i(deg_max, z_q, exp_shift=alpha)
                    if dim == 2
                    else reduced_spherical_bessel_i(
                        deg_max, z_q, exp_shift=alpha
                    )
                )
            r_norms = _radial_l2_norms_bessel(
                dim, deg_max, kind, _quantize_param(alpha)
            )
            prof[:, :] = fn_q / r_norms[None, :]
        rad_profiles.append(prof)

    # Copy branch outputs so we can orthogonalize in place per degree n
    orth_vals = [blk.copy() for blk in branch_vals]
    orth_grads = [
        None if g_blk is None else g_blk.copy() for g_blk in branch_grads
    ]
    n_pts_eval = orth_vals[0].shape[0]
    for n in range(p + 1):
        active = [
            bi for bi, sl_map in enumerate(branch_deg_slices) if n in sl_map
        ]
        if len(active) <= 1:
            continue
        sqw = np.sqrt(w_r * (r_hat ** (2 * n + dim - 1)))
        u_rad = np.column_stack(
            [rad_profiles[bi][:, n] * sqw for bi in active]
        )
        _, r_mat = np.linalg.qr(u_rad, mode="reduced")
        # Keep positive diagonal sign convention for deterministic orientation
        diag_sgn = np.where(np.diag(r_mat) < 0.0, -1.0, 1.0)
        r_mat = diag_sgn[:, None] * r_mat
        t_mat = np.linalg.pinv(r_mat, rcond=1e-14)

        w_n = 1 if (dim == 2 and n == 0) else (2 if dim == 2 else 2 * n + 1)
        v_stack = np.empty((n_pts_eval, w_n, len(active)), dtype=np.float64)
        for k_i, bi in enumerate(active):
            v_stack[:, :, k_i] = branch_vals[bi][:, branch_deg_slices[bi][n]]
        v_orth = np.einsum("nwk,kj->nwj", v_stack, t_mat)
        for k_i, bi in enumerate(active):
            orth_vals[bi][:, branch_deg_slices[bi][n]] = v_orth[:, :, k_i]

        if return_grad:
            g_stack = np.empty(
                (n_pts_eval, w_n, dim, len(active)), dtype=np.float64
            )
            for k_i, bi in enumerate(active):
                g_bi = branch_grads[bi]
                assert g_bi is not None
                g_stack[:, :, :, k_i] = g_bi[:, branch_deg_slices[bi][n], :]
            g_orth = np.einsum("nwdk,kj->nwdj", g_stack, t_mat)
            for k_i, bi in enumerate(active):
                g_out = orth_grads[bi]
                assert g_out is not None
                g_out[:, branch_deg_slices[bi][n], :] = g_orth[:, :, :, k_i]

    vals = np.concatenate(orth_vals, axis=1)
    if not return_grad:
        if equilibrate:
            vals, _, _ = _column_equilibrate(vals)
        return vals
    grad_list = [g for g in orth_grads if g is not None]
    grad = np.concatenate(grad_list, axis=1)
    if equilibrate:
        vals, grad_eq, _ = _column_equilibrate(vals, grad)
        assert grad_eq is not None
        return vals, grad_eq
    return vals, grad


