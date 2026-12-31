# SPDX-License-Identifier: MIT
"""Closed-form polynomial particular solutions for Laplace, Yukawa, and Helmholtz."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volumential.fmm._cutcell_core.basis import (
    _eval_monomial_3d,
    _eval_monomial_3d_val_and_grad,
    _laplacian_monomial,
    _mul_r2_same_shape,
)


def _almansi_decompose(coeffs: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    """Decompose a degree-``q`` 3D polynomial into homogeneous harmonic terms."""
    deg = coeffs.shape[0] - 1
    out: list[tuple[int, int, np.ndarray]] = []
    tot = np.indices((deg + 1, deg + 1, deg + 1)).sum(axis=0)
    for d in range(deg + 1):
        p_d = np.where(tot == d, coeffs, 0.0)
        if not np.any(p_d):
            continue
        max_k = d // 2
        lap_chain = [p_d]
        for _ in range(max_k):
            lap_chain.append(_laplacian_monomial(lap_chain[-1]))
        h_list = [np.zeros_like(p_d) for _ in range(max_k + 1)]
        for k in range(max_k, -1, -1):
            deg_h = d - 2 * k
            ck = 1.0
            for j in range(1, k + 1):
                ck *= 2.0 * j * (2.0 * deg_h + 2.0 * j + 1.0)
            rhs = lap_chain[k].copy()
            for m in range(k + 1, max_k + 1):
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
    n_limit = deg + (0 if abs(lam_scaled) == 0.0 else 44)
    d1 = deg + 1
    u = np.zeros((n_limit + 3, d1, d1), dtype=np.float64)
    f_norm = max(float(np.max(np.abs(coeffs))), 1e-30)
    lam_chk = max(abs(lam_scaled), 1.0)
    w = np.arange(2, d1, dtype=np.float64) * np.arange(
        1, d1 - 1, dtype=np.float64
    ) if d1 >= 3 else None
    last_n = deg + 2
    for n in range(n_limit + 1):
        rhs = coeffs[n, :, :].copy() if n <= deg else np.zeros(
            (d1, d1), dtype=np.float64
        )
        if n >= 2:
            un = u[n, :, :]
            lap_t = np.zeros_like(un)
            if w is not None:
                lap_t[:-2, :] += un[2:, :] * w[:, None]
                lap_t[:, :-2] += un[:, 2:] * w[None, :]
            rhs = rhs - lap_t - lam_scaled * un
        u_next = rhs / float((n + 2) * (n + 1))
        u[n + 2, :, :] = u_next
        last_n = n + 2
        if n > deg + 2 and (
            float(np.max(np.abs(u_next))) * lam_chk < 1e-18 * f_norm
            and float(np.max(np.abs(u[n + 1, :, :]))) * lam_chk < 1e-18 * f_norm
        ):
            break
    return u[: last_n + 1, :, :]


@dataclass(frozen=True)
class ParticularSolution:
    """Exact polynomial particular solution ``L u_p = f`` on a 3D box."""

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
        val, grad_s = _eval_monomial_3d_val_and_grad(
            self.monomial_coeffs, (
                (p - self.center[None, :]) @ self.rotation
            ) * inv_hw
        )
        return val, (grad_s * inv_hw) @ self.rotation.T

    def precompute_axis_face_polys(
        self, axis: int, face_coord: float, side: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return 2D ``(c_val, c_du_dn)`` face polynomials when axis-aligned."""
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
        c_dn = float(side) * inv_hw * np.tensordot(
            dp_c, self.monomial_coeffs, axes=([0], [axis])
        )
        return c_val, c_dn

    def eval_axis_face_val_and_du_dn(
        self, axis: int, c_val: np.ndarray, c_dn: np.ndarray, pts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_p, du_p/dn)`` on an axis-aligned face via fast 2D BLAS."""
        other = [d for d in range(3) if d != axis]
        inv_hw = 2.0 / float(self.box_width)
        pu = np.vander(
            (pts[:, other[0]] - float(self.center[other[0]])) * inv_hw,
            N=c_val.shape[0], increasing=True
        )
        pv = np.vander(
            (pts[:, other[1]] - float(self.center[other[1]])) * inv_hw,
            N=c_val.shape[1], increasing=True
        )
        return np.sum((pu @ c_val) * pv, axis=1), np.sum((pu @ c_dn) * pv, axis=1)

    def verify_pde_residual(
        self, source_monomial_coeffs: np.ndarray, n_probe: int = 64
    ) -> float:
        """Compute relative PDE residual ``||L u_p - f|| / ||f||`` on cube."""
        s_pts = np.random.default_rng(1234).uniform(-0.9, 0.9, size=(n_probe, 3))
        lam_s = _kernel_pde_lambda(
            self.kernel, self.k_or_kappa
        ) * (0.5 * self.box_width) ** 2
        inv_hw2 = (2.0 / float(self.box_width)) ** 2
        lhs = inv_hw2 * (
            _eval_monomial_3d(_laplacian_monomial(self.monomial_coeffs), s_pts)
            + lam_s * _eval_monomial_3d(self.monomial_coeffs, s_pts)
        )
        rhs = _eval_monomial_3d(source_monomial_coeffs, s_pts)
        return float(np.max(np.abs(lhs - rhs)) / max(
            float(np.max(np.abs(rhs))), 1e-30
        ))


def _kernel_pde_lambda(kernel: str, k_or_kappa: float) -> float:
    """Return ``lambda`` in ``(Delta + lambda) u = f`` for the given kernel."""
    kern, param = kernel.lower(), float(k_or_kappa)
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
    """
    kern = kernel.lower()
    c_in = np.asarray(monomial_coeffs, dtype=np.float64)
    c_center = np.asarray(center, dtype=np.float64)
    h, hw = float(box_width), 0.5 * float(box_width)
    rot = np.eye(3, dtype=np.float64) if rotation is None else np.asarray(
        rotation, dtype=np.float64
    )
    lam_s = _kernel_pde_lambda(kern, k_or_kappa) * hw * hw
    f_scaled = c_in * (hw * hw)

    def _make(u_c: np.ndarray, regime: str) -> ParticularSolution:
        return ParticularSolution(
            monomial_coeffs=u_c, center=c_center.copy(), box_width=h,
            kernel=kern, k_or_kappa=float(k_or_kappa), regime=regime,
            rotation=rot.copy(),
        )

    if mode == "normal_aligned":
        return _make(
            _normal_aligned_cauchy_monomial(f_scaled, lam_s), "normal_aligned"
        )
    if abs(lam_s) == 0.0:
        return _make(_inv_laplacian_almansi_monomial(f_scaled), "laplace_almansi")

    deg = c_in.shape[0] - 1
    if mode == "neumann" or (mode == "auto" and abs(float(k_or_kappa)) * h >= 6.0):
        u_c, term = np.zeros_like(f_scaled), f_scaled / lam_s
        for _ in range(deg // 2 + 1):
            u_c = u_c + term
            term = -_laplacian_monomial(term) / lam_s
            if not np.any(term):
                break
        return _make(u_c, "neumann")

    if abs(lam_s) <= 0.25 or mode == "laplace_dominant":
        u_terms, cur = [], _inv_laplacian_almansi_monomial(f_scaled)
        f_norm = max(float(np.max(np.abs(f_scaled))), 1e-30)
        for _ in range(12):
            u_terms.append(cur)
            if float(np.max(np.abs(cur))) * abs(lam_s) < 1e-17 * f_norm:
                break
            cur = -lam_s * _inv_laplacian_almansi_monomial(cur)
        md = max(t.shape[0] for t in u_terms)
        u_c = np.zeros((md, md, md), dtype=np.float64)
        for t in u_terms:
            u_c[: t.shape[0], : t.shape[1], : t.shape[2]] += t
        return _make(u_c, "laplace_dominant_series")

    return _make(_normal_aligned_cauchy_monomial(f_scaled, lam_s), "normal_aligned")
