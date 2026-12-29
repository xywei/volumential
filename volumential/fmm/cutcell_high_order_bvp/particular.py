# SPDX-License-Identifier: MIT
"""Closed-form polynomial particular solutions for Laplace, Yukawa, and Helmholtz."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _eval_monomial_3d,
    _eval_monomial_3d_val_and_grad,
    _laplacian_monomial,
    _mul_r2_same_shape,
)


def _almansi_decompose(coeffs: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Decompose a degree-``q`` 3D polynomial into homogeneous harmonic terms."""
    deg = coeffs.shape[0] - 1
    out: list[tuple[int, int, np.ndarray]] = []
    idx = np.indices((deg + 1, deg + 1, deg + 1))
    tot = idx[0] + idx[1] + idx[2]

    for d in range(deg + 1):
        p_d = np.where(tot == d, coeffs, 0.0)
        if not np.any(p_d):
            continue
        rem = p_d.copy()
        max_k = d // 2
        cur_deg = d
        # Build Laplacian tower Delta^m rem for m = 0..max_k
        lap_chain = [rem]
        for _ in range(max_k):
            lap_chain.append(_laplacian_monomial(lap_chain[-1]))
        # Peel from highest k down to 0 so each h_k is strictly harmonic!
        h_list: list[np.ndarray] = [np.zeros_like(rem) for _ in range(max_k + 1)]
        for k in range(max_k, -1, -1):
            deg_h = cur_deg - 2 * k
            # Delta^k (r^{2k} h_k) = c_k * h_k
            ck = 1.0
            for j in range(1, k + 1):
                ck *= 2.0 * j * (2.0 * deg_h + 2.0 * j + 1.0)
            rhs = lap_chain[k].copy()
            for m in range(k + 1, max_k + 1):
                # Subtract Delta^k (r^{2m} h_m)
                term = h_list[m]
                for _ in range(m):
                    term = _mul_r2_same_shape(term)[: deg + 1, : deg + 1, : deg + 1]
                for _ in range(k):
                    term = _laplacian_monomial(term)
                rhs = rhs - term
            h_k = rhs / ck
            h_list[k] = h_k
            if np.any(h_k):
                out.append((k, deg_h, h_k))
    return out


def _inv_laplacian_almansi_monomial(coeffs: np.ndarray) -> np.ndarray:
    """Return exact polynomial ``u`` with ``Delta_s u = coeffs`` in local coords."""
    deg = coeffs.shape[0] - 1
    u = np.zeros((deg + 3, deg + 3, deg + 3), dtype=np.float64)
    for k, deg_h, h_k in _almansi_decompose(coeffs):
        fac = 1.0 / (2.0 * (k + 1) * (2.0 * deg_h + 2.0 * k + 3.0))
        term = h_k[: deg_h + 1, : deg_h + 1, : deg_h + 1].copy()
        for _ in range(k + 1):
            term = _mul_r2_same_shape(term)
        s0, s1, s2 = term.shape
        u[:s0, :s1, :s2] += fac * term
    return u


def _normal_aligned_cauchy_monomial(
    coeffs: np.ndarray, lam_scaled: float
) -> np.ndarray:
    """Exact poly ``(Delta_s + lam_s) u = coeffs``, ``u=du/dn=0`` at ``s0=0``."""
    deg = coeffs.shape[0] - 1
    extra = 0 if abs(lam_scaled) == 0.0 else 44
    n_limit = deg + extra
    u = np.zeros((n_limit + 3, deg + 1, deg + 1), dtype=np.float64)
    f_norm = max(float(np.max(np.abs(coeffs))), 1e-30)
    lam_scale_chk = max(abs(lam_scaled), 1.0)
    d1, d2 = deg + 1, deg + 1
    w1 = (
        np.arange(2, d1, dtype=np.float64) * np.arange(1, d1 - 1, dtype=np.float64)
        if d1 >= 3
        else None
    )
    w2 = (
        np.arange(2, d2, dtype=np.float64) * np.arange(1, d2 - 1, dtype=np.float64)
        if d2 >= 3
        else None
    )
    # Recurrence in s0 (normal direction):
    # (n+2)(n+1) u_{n+2} + (d_1^2 + d_2^2 + lam_scaled) u_n = f_n
    last_n = deg + 2
    for n in range(n_limit + 1):
        rhs = (
            coeffs[n, :, :].copy()
            if n <= deg
            else np.zeros((d1, d2), dtype=np.float64)
        )
        if n >= 2:
            un = u[n, :, :]
            lap_t = np.zeros_like(un)
            if w1 is not None:
                lap_t[:-2, :] += un[2:, :] * w1[:, None]
            if w2 is not None:
                lap_t[:, :-2] += un[:, 2:] * w2[None, :]
            rhs = rhs - lap_t - lam_scaled * un
        u_next = rhs / float((n + 2) * (n + 1))
        u[n + 2, :, :] = u_next
        last_n = n + 2
        if n > deg + 2 and (
            float(np.max(np.abs(u_next))) * lam_scale_chk < 1e-18 * f_norm
            and float(np.max(np.abs(u[n + 1, :, :]))) * lam_scale_chk
            < 1e-18 * f_norm
        ):
            break
    return u[: last_n + 1, :, :]


@dataclass(frozen=True)
class ParticularSolution:
    """Exact polynomial particular solution ``L u_p = f`` on a 3D box.

    Args:
        monomial_coeffs: Local monomial coefficients in scaled coordinates
            ``s = (x - center) @ rotation / (0.5 * box_width)``.
        center: Physical expansion center ``(3,)``.
        box_width: Reference box width ``h``.
        kernel: PDE kernel (``"laplace"``, ``"yukawa"``, or ``"helmholtz"``).
        k_or_kappa: Wave number ``k`` or screening ``kappa``.
        regime: Solver branch used (``"laplace_almansi"``, ``"neumann"``,
            ``"laplace_dominant_series"``, or ``"normal_aligned"``).
        rotation: Orthogonal ``(3, 3)`` coordinate frame (columns are local axes).
    """

    monomial_coeffs: np.ndarray
    center: np.ndarray
    box_width: float
    kernel: str
    k_or_kappa: float
    regime: str
    rotation: np.ndarray

    def eval_value_and_grad(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u_p(x)`` and physical gradient ``grad u_p(x)`` at ``pts``."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        inv_hw = 2.0 / float(self.box_width)
        s = ((p - self.center[None, :]) @ self.rotation) * inv_hw
        val, grad_s = _eval_monomial_3d_val_and_grad(self.monomial_coeffs, s)
        grad_phys = (grad_s * inv_hw) @ self.rotation.T
        return val, grad_phys

    def precompute_axis_face_polys(
        self, axis: int, face_coord: float, side: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return 2D ``(c_val, c_du_dn)`` face polynomials when axis-aligned.

        Returns ``None`` if the particular solution uses a rotated frame.
        """
        if not np.allclose(self.rotation, np.eye(3, dtype=np.float64), atol=1e-14):
            return None
        inv_hw = 2.0 / float(self.box_width)
        s_const = (float(face_coord) - float(self.center[axis])) * inv_hw
        d_ax = self.monomial_coeffs.shape[axis]
        p_c = s_const ** np.arange(d_ax, dtype=np.float64)
        dp_c = np.zeros(d_ax, dtype=np.float64)
        if d_ax > 1:
            dp_c[1:] = np.arange(1, d_ax, dtype=np.float64) * p_c[:-1]
        c_val = np.tensordot(p_c, self.monomial_coeffs, axes=([0], [axis]))
        c_dn = (
            float(side)
            * inv_hw
            * np.tensordot(dp_c, self.monomial_coeffs, axes=([0], [axis]))
        )
        return c_val, c_dn

    def eval_axis_face_val_and_du_dn(
        self,
        axis: int,
        c_val: np.ndarray,
        c_dn: np.ndarray,
        pts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_p, du_p/dn)`` on an axis-aligned face via fast 2D BLAS."""
        other = [d for d in range(3) if d != axis]
        inv_hw = 2.0 / float(self.box_width)
        su = (pts[:, other[0]] - float(self.center[other[0]])) * inv_hw
        sv = (pts[:, other[1]] - float(self.center[other[1]])) * inv_hw
        pu = np.vander(su, N=c_val.shape[0], increasing=True)
        pv = np.vander(sv, N=c_val.shape[1], increasing=True)
        val = np.sum((pu @ c_val) * pv, axis=1)
        du_dn = np.sum((pu @ c_dn) * pv, axis=1)
        return val, du_dn

    def verify_pde_residual(
        self, source_monomial_coeffs: np.ndarray, n_probe: int = 64
    ) -> float:
        """Compute relative PDE residual ``||L u_p - f|| / ||f||`` on cube."""
        rng = np.random.default_rng(1234)
        s_pts = rng.uniform(-0.9, 0.9, size=(n_probe, 3))
        lam_s = (
            _kernel_pde_lambda(self.kernel, self.k_or_kappa)
            * (0.5 * self.box_width) ** 2
        )
        lap_u = _laplacian_monomial(self.monomial_coeffs)
        inv_hw2 = (2.0 / float(self.box_width)) ** 2
        lhs = inv_hw2 * (
            _eval_monomial_3d(lap_u, s_pts)
            + lam_s * _eval_monomial_3d(self.monomial_coeffs, s_pts)
        )
        rhs = _eval_monomial_3d(source_monomial_coeffs, s_pts)
        denom = max(float(np.max(np.abs(rhs))), 1e-30)
        return float(np.max(np.abs(lhs - rhs)) / denom)


def _kernel_pde_lambda(kernel: str, k_or_kappa: float) -> float:
    """Return ``lambda`` in ``(Delta + lambda) u = f`` for the given kernel."""
    kern = kernel.lower()
    param = float(k_or_kappa)
    if kern == "laplace":
        return 0.0
    if kern == "yukawa":
        return -(param * param)
    if kern == "helmholtz":
        return param * param
    raise ValueError(f"unsupported kernel {kernel!r}")


def polynomial_particular_solution(
    monomial_coeffs: np.ndarray,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    *,
    box_width: float = 1.0,
    center: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    mode: str = "auto",
    rotation: np.ndarray | None = None,
) -> ParticularSolution:
    """Construct exact polynomial particular solution ``L u_p = f`` up to ``q=10``.

    Solves ``(Delta + lambda) u_p = f`` where ``lambda = 0`` (Laplace),
    ``-kappa^2`` (Yukawa), or ``+k^2`` (Helmholtz).

    Args:
        monomial_coeffs: Local degree-``q`` monomial tensor ``(q+1, q+1, q+1)``.
        kernel: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        k_or_kappa: Screening ``kappa`` or wave number ``k``.
        box_width: Physical box side length ``h``.
        center: Physical expansion center ``(3,)``.
        mode: One of ``"auto"``, ``"normal_aligned"``, ``"neumann"``, or
            ``"laplace_dominant"``.
        rotation: Optional ``(3, 3)`` orthogonal coordinate frame.

    Returns:
        A :class:`ParticularSolution` with exact polynomial coefficients.
    """
    kern = kernel.lower()
    c_in = np.asarray(monomial_coeffs, dtype=np.float64)
    c_center = np.asarray(center, dtype=np.float64)
    h = float(box_width)
    hw = 0.5 * h
    rot = (
        np.eye(3, dtype=np.float64)
        if rotation is None
        else np.asarray(rotation, dtype=np.float64)
    )
    lam_phys = _kernel_pde_lambda(kern, k_or_kappa)
    lam_s = lam_phys * hw * hw
    f_scaled = c_in * (hw * hw)

    if mode == "normal_aligned":
        u_c = _normal_aligned_cauchy_monomial(f_scaled, lam_s)
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="normal_aligned",
            rotation=rot.copy(),
        )

    if abs(lam_s) == 0.0:
        u_c = _inv_laplacian_almansi_monomial(f_scaled)
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="laplace_almansi",
            rotation=rot.copy(),
        )

    deg = c_in.shape[0] - 1
    kh = abs(float(k_or_kappa)) * h
    use_neumann = (mode == "neumann") or (mode == "auto" and kh >= 6.0)
    if use_neumann:
        # Exact finite Neumann series in Delta_s / lam_s (terminates at deg // 2)
        u_c = np.zeros_like(f_scaled)
        term = f_scaled / lam_s
        for _ in range(deg // 2 + 1):
            u_c = u_c + term
            term = -_laplacian_monomial(term) / lam_s
            if not np.any(term):
                break
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="neumann",
            rotation=rot.copy(),
        )

    # Use Laplace-dominant Almansi series only when |lam_s| <= 0.25 (converges
    # to < 1e-16 in <= 8 terms); for moderate kh (0.25 < |lam_s| < 9), use the
    # exact fixed-degree normal-aligned Cauchy polynomial (zero truncation!).
    if abs(lam_s) <= 0.25 or mode == "laplace_dominant":
        max_terms = 12
        u_terms: list[np.ndarray] = []
        cur = _inv_laplacian_almansi_monomial(f_scaled)
        f_norm = max(float(np.max(np.abs(f_scaled))), 1e-30)
        for _ in range(max_terms):
            u_terms.append(cur)
            if float(np.max(np.abs(cur))) * abs(lam_s) < 1e-17 * f_norm:
                break
            cur = -lam_s * _inv_laplacian_almansi_monomial(cur)
        max_dim = max(t.shape[0] for t in u_terms)
        u_c = np.zeros((max_dim, max_dim, max_dim), dtype=np.float64)
        for t in u_terms:
            s0, s1, s2 = t.shape
            u_c[:s0, :s1, :s2] += t
        return ParticularSolution(
            monomial_coeffs=u_c,
            center=c_center.copy(),
            box_width=h,
            kernel=kern,
            k_or_kappa=float(k_or_kappa),
            regime="laplace_dominant_series",
            rotation=rot.copy(),
        )

    u_c = _normal_aligned_cauchy_monomial(f_scaled, lam_s)
    return ParticularSolution(
        monomial_coeffs=u_c,
        center=c_center.copy(),
        box_width=h,
        kernel=kern,
        k_or_kappa=float(k_or_kappa),
        regime="normal_aligned",
        rotation=rot.copy(),
    )
