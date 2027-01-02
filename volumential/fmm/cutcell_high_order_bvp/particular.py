# SPDX-License-Identifier: MIT
"""Closed-form polynomial particular solutions for Laplace, Yukawa, and Helmholtz."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb


def _almansi_decompose(coeffs: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
    deg, out = coeffs.shape[0] - 1, []
    tot = np.indices((deg + 1,) * 3).sum(axis=0)
    for d in range(deg + 1):
        p_d = np.where(tot == d, coeffs, 0.0)
        if not np.any(p_d):
            continue
        mk, laps = d // 2, [p_d]
        for _ in range(mk):
            laps.append(_cb._laplacian_monomial(laps[-1]))
        hs = [np.zeros_like(p_d) for _ in range(mk + 1)]
        for k in range(mk, -1, -1):
            dh, ck, rhs = d - 2 * k, 1.0, laps[k].copy()
            for j in range(1, k + 1):
                ck *= 2.0 * j * (2.0 * dh + 2.0 * j + 1.0)
            for m in range(k + 1, mk + 1):
                term = hs[m]
                for _ in range(m):
                    term = _cb._mul_r2_same_shape(term)[
                        : deg + 1, : deg + 1, : deg + 1
                    ]
                for _ in range(k):
                    term = _cb._laplacian_monomial(term)
                rhs = rhs - term
            hs[k] = hk = rhs / ck
            if np.any(hk):
                out.append((k, dh, hk))
    return out

def _inv_laplacian_almansi_monomial(coeffs: np.ndarray) -> np.ndarray:
    deg = coeffs.shape[0] - 1
    u = np.zeros((deg + 3,) * 3, float)
    for k, dh, hk in _almansi_decompose(coeffs):
        fac = 1.0 / (2.0 * (k + 1) * (2.0 * dh + 2.0 * k + 3.0))
        term = hk[: dh + 1, : dh + 1, : dh + 1].copy()
        for _ in range(k + 1):
            term = _cb._mul_r2_same_shape(term)
        s0, s1, s2 = term.shape
        u[:s0, :s1, :s2] += fac * term
    return u

def _normal_aligned_cauchy_monomial(
    coeffs: np.ndarray, lam_scaled: float
) -> np.ndarray:
    deg = coeffs.shape[0] - 1
    n_lim, d1 = deg + (0 if abs(lam_scaled) == 0.0 else 44), deg + 1
    u = np.zeros((n_lim + 3, d1, d1), float)
    fn, lc = max(float(np.max(np.abs(coeffs))), 1e-30), max(abs(lam_scaled), 1.0)
    w = (
        np.arange(2, d1, dtype=float) * np.arange(1, d1 - 1, dtype=float)
        if d1 >= 3 else None
    )
    last_n = deg + 2
    for n in range(n_lim + 1):
        rhs = coeffs[n].copy() if n <= deg else np.zeros((d1, d1), float)
        if n >= 2:
            un, lap_t = u[n], np.zeros_like(u[n])
            if w is not None:
                lap_t[:-2, :] += un[2:, :] * w[:, None]
                lap_t[:, :-2] += un[:, 2:] * w[None, :]
            rhs = rhs - lap_t - lam_scaled * un
        u[n + 2] = u_nx = rhs / float((n + 2) * (n + 1))
        last_n = n + 2
        if n > deg + 2 and (
            float(np.max(np.abs(u_nx))) * lc < 1e-18 * fn
            and float(np.max(np.abs(u[n + 1]))) * lc < 1e-18 * fn
        ):
            break
    return u[: last_n + 1]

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
        p, ih = np.atleast_2d(np.asarray(pts, float)), 2.0 / float(self.box_width)
        val, gs = _cb._eval_monomial_3d_val_and_grad(
            self.monomial_coeffs, ((p - self.center[None, :]) @ self.rotation) * ih
        )
        return val, (gs * ih) @ self.rotation.T

    def precompute_axis_face_polys(
        self, axis: int, face_coord: float, side: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Return 2D ``(c_val, c_du_dn)`` face polynomials when axis-aligned."""
        if not np.allclose(self.rotation, np.eye(3), atol=1e-14):
            return None
        ih = 2.0 / float(self.box_width)
        sc = (float(face_coord) - float(self.center[axis])) * ih
        d_ax = self.monomial_coeffs.shape[axis]
        pc, dpc = sc ** np.arange(d_ax, dtype=float), np.zeros(d_ax, float)
        if d_ax > 1:
            dpc[1:] = np.arange(1, d_ax, dtype=float) * pc[:-1]
        c_v = np.tensordot(pc, self.monomial_coeffs, ([0], [axis]))
        c_dn = float(side) * ih * np.tensordot(
            dpc, self.monomial_coeffs, ([0], [axis])
        )
        return c_v, c_dn

    def eval_axis_face_val_and_du_dn(
        self, axis: int, c_val: np.ndarray, c_dn: np.ndarray, pts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(u_p, du_p/dn)`` on an axis-aligned face via fast 2D BLAS."""
        oth, ih = [d for d in range(3) if d != axis], 2.0 / float(self.box_width)
        pu = np.vander(
            (pts[:, oth[0]] - float(self.center[oth[0]])) * ih,
            N=c_val.shape[0], increasing=True,
        )
        pv = np.vander(
            (pts[:, oth[1]] - float(self.center[oth[1]])) * ih,
            N=c_val.shape[1], increasing=True,
        )
        return np.sum((pu @ c_val) * pv, axis=1), np.sum((pu @ c_dn) * pv, axis=1)

    def verify_pde_residual(
        self, source_monomial_coeffs: np.ndarray, n_probe: int = 64
    ) -> float:
        """Compute relative PDE residual ``||L u_p - f|| / ||f||`` on cube."""
        s = np.random.default_rng(1234).uniform(-0.9, 0.9, size=(n_probe, 3))
        hw = 0.5 * float(self.box_width)
        lam_s = _kernel_pde_lambda(self.kernel, self.k_or_kappa) * hw * hw
        lhs = (1.0 / (hw * hw)) * (
            _cb._eval_monomial_3d(_cb._laplacian_monomial(self.monomial_coeffs), s)
            + lam_s * _cb._eval_monomial_3d(self.monomial_coeffs, s)
        )
        rhs = _cb._eval_monomial_3d(source_monomial_coeffs, s)
        return float(
            np.max(np.abs(lhs - rhs)) / max(float(np.max(np.abs(rhs))), 1e-30)
        )

def _kernel_pde_lambda(kernel: str, k_or_kappa: float) -> float:
    k, p = kernel.lower(), float(k_or_kappa)
    if k == "laplace":
        return 0.0
    if k in ("yukawa", "helmholtz"):
        return -(p * p) if k == "yukawa" else p * p
    raise ValueError(f"unsupported kernel {kernel!r}")

def polynomial_particular_solution(
    monomial_coeffs: np.ndarray, kernel: str = "laplace", k_or_kappa: float = 0.0,
    *, box_width: float = 1.0,
    center: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
    mode: str = "auto", rotation: np.ndarray | None = None,
) -> ParticularSolution:
    """Construct exact polynomial particular solution ``L u_p = f``."""
    kern, c_in = kernel.lower(), np.asarray(monomial_coeffs, float)
    c_ctr, h = np.asarray(center, float), float(box_width)
    hw = 0.5 * h
    rot = np.eye(3) if rotation is None else np.asarray(rotation, float)
    lam_s, f_s = _kernel_pde_lambda(kern, k_or_kappa) * hw * hw, c_in * (hw * hw)
    def _mk(uc: np.ndarray, reg: str) -> ParticularSolution:
        return ParticularSolution(
            uc, c_ctr.copy(), h, kern, float(k_or_kappa), reg, rot.copy()
        )
    if mode == "normal_aligned":
        return _mk(_normal_aligned_cauchy_monomial(f_s, lam_s), "normal_aligned")
    if abs(lam_s) == 0.0:
        return _mk(_inv_laplacian_almansi_monomial(f_s), "laplace_almansi")
    if mode == "neumann" or (mode == "auto" and abs(float(k_or_kappa)) * h >= 6.0):
        uc, term = np.zeros_like(f_s), f_s / lam_s
        for _ in range((c_in.shape[0] - 1) // 2 + 1):
            uc, term = uc + term, -_cb._laplacian_monomial(term) / lam_s
            if not np.any(term):
                break
        return _mk(uc, "neumann")
    if abs(lam_s) <= 0.25 or mode == "laplace_dominant":
        terms, cur, fn = [], _inv_laplacian_almansi_monomial(f_s), max(
            float(np.max(np.abs(f_s))), 1e-30
        )
        for _ in range(12):
            terms.append(cur)
            if float(np.max(np.abs(cur))) * abs(lam_s) < 1e-17 * fn:
                break
            cur = -lam_s * _inv_laplacian_almansi_monomial(cur)
        md = max(t.shape[0] for t in terms)
        uc = np.zeros((md, md, md), float)
        for t in terms:
            uc[: t.shape[0], : t.shape[1], : t.shape[2]] += t
        return _mk(uc, "laplace_dominant_series")
    return _mk(_normal_aligned_cauchy_monomial(f_s, lam_s), "normal_aligned")
