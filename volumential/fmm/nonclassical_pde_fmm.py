# SPDX-License-Identifier: MIT
"""Unified PDE-conforming orthonormal-basis FMM for non-classical 3D PDEs.

Demonstrates one unified, spherical-harmonic-free 3D FMM built on the
orthonormal Legendre PDE-nullspace framework of
:mod:`volumential.fmm.taylor_m2l.legendre_basis`, operating across four
constant-coefficient 3D PDE families that have no classical isotropic
spherical-harmonic expansion in unstretched Cartesian boxes:

1. **3D Anisotropic Diffusion**:
   :math:`-\\nabla \\cdot (A \\nabla u) = f` with a genuinely rotated,
   non-axis-aligned symmetric positive-definite tensor :math:`A = Q
   \\operatorname{diag}(\\lambda_1, \\lambda_2, \\lambda_3) Q^T` and exact
   Green's function
   :math:`G_A(\\mathbf{r}) = (4\\pi \\sqrt{\\det A}\\,
   \\sqrt{\\mathbf{r}^T A^{-1} \\mathbf{r}})^{-1}`.
2. **3D Advection--Diffusion**:
   :math:`-\\Delta u + 2\\mathbf{b} \\cdot \\nabla u = f` with non-symmetric
   Green's function
   :math:`G(\\mathbf{r}) = \\exp(\\mathbf{b}\\cdot\\mathbf{r} -
   \\|\\mathbf{b}\\| r) / (4\\pi r)`, requiring distinct target
   (:math:`\\ker \\mathcal{L}`) and formal-adjoint source
   (:math:`\\ker \\mathcal{L}^*`) bases.
3. **3D Biharmonic and Modified Biharmonic (Brinkman-like)**:
   fourth-order scalar PDEs :math:`\\Delta^2 u = f` with
   :math:`G(r) = -r / (8\\pi)` and
   :math:`\\Delta(\\Delta - \\kappa^2) u = f` with
   :math:`G(r) = (1 - e^{-\\kappa r}) / (4\\pi \\kappa^2 r)`.
4. **3D Navier Linear Elasticity (Kelvinlet)**:
   coupled :math:`3 \\times 3` vector PDE
   :math:`-\\mu \\Delta \\mathbf{u} - (\\lambda + \\mu) \\nabla(\\nabla \\cdot
   \\mathbf{u}) = \\mathbf{f}` with Poisson ratio :math:`\\nu`, compressed
   directly via the parity-blocked vector polynomial nullspace of dimension
   :math:`3(p + 1)^2` (half the component-wise biharmonic dimension).

Also provides two apples-to-apples baselines operating on the exact same 3D
octree and exact same near-field List-1 evaluator:

- **Direct Summation** (:func:`direct_evaluate_3d`): exact :math:`O(N^2)`
  reference evaluator.
- **Proxy-Surface Kernel-Independent FMM** (:class:`ProxySurfaceKIFMM3D`):
  Ying--Biros--Zorin cube equivalent/check-surface KIFMM with factored-SVD
  Tikhonov regularization (single-shell for 2nd-order PDEs, two-shell for
  4th-order PDEs) and offset-batched BLAS GEMM M2L translations.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import solve_triangular
from scipy.optimize import minimize


if TYPE_CHECKING:
    from volumential.fmm.taylor_m2l.legendre_basis import LegendreBasisSpec


# ---------------------------------------------------------------------------
# 1. Non-Classical 3D PDE Specifications
# ---------------------------------------------------------------------------

#: Canonical default eigenvalues for the rotated 3D anisotropic diffusion tensor.
DEFAULT_ANISOTROPIC_EIGENVALUES: tuple[float, float, float] = (1.0, 4.0, 9.0)

#: Default drift vector for 3D advection--diffusion.
DEFAULT_ADVECTION_DRIFT: tuple[float, float, float] = (1.2, -0.8, 1.5)

#: Default screening parameter for 3D modified biharmonic (Brinkman-like).
DEFAULT_MODIFIED_BIHARMONIC_KAPPA: float = 2.0

#: Default shear modulus and Poisson ratio for 3D Navier elasticity (Kelvinlet).
DEFAULT_NAVIER_MU: float = 1.0
DEFAULT_NAVIER_NU: float = 0.3

#: Isotropic 3D cube circumradius-to-separation ratio :math:`4 / \\sqrt{3}`
#: matching standard 1-box separation (:math:`\\|\\mathbf{d}\\|_\\infty \\ge 2`).
_ISOTROPIC_MAC_RATIO: float = 4.0 / math.sqrt(3.0)


def _default_rotation_3d() -> np.ndarray:
    """Return a deterministic non-axis-aligned proper rotation matrix in SO(3)."""
    a, b, c = 0.7, 0.6, 0.5
    ca, sa = math.cos(a), math.sin(a)
    cb, sb = math.cos(b), math.sin(b)
    cc, sc = math.cos(c), math.sin(c)
    rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cc, -sc], [0.0, sc, cc]], dtype=np.float64)
    return np.ascontiguousarray(rz @ ry @ rx, dtype=np.float64)


@dataclass(frozen=True)
class NonClassicalPDESpec:
    """Descriptor for a constant-coefficient 3D non-classical PDE and its kernel.

    Encapsulates the differential operator terms (scalar or coupled vector),
    exact free-space Green's function evaluator, homogeneity scaling power,
    self-adjointness flag, and optional anisotropic admissibility metric
    :math:`A^{-1}` so that all three solvers (direct, KIFMM, and orthonormal
    PDE-conforming FMM) operate on the exact same mathematical problem and
    exact same octree near/far partition.
    """

    name: str
    pde_order: int
    n_components: int
    is_homogeneous: bool
    homogeneity_power: int
    is_self_adjoint: bool
    kernel_eval: Callable[[np.ndarray], np.ndarray]
    pde_terms_phys: dict[tuple[int, int, int], float] | None = None
    metric_inv: np.ndarray | None = None
    mac_ratio: float = _ISOTROPIC_MAC_RATIO
    mu: float = DEFAULT_NAVIER_MU
    nu: float = DEFAULT_NAVIER_NU
    is_isotropic: bool = False
    metadata: dict[str, Any] | None = None

    def is_inversion_symmetric(self) -> bool:
        """Return whether the PDE and kernel are inversion-symmetric."""
        if self.is_isotropic and self.is_self_adjoint:
            return True
        if not self.is_self_adjoint:
            return False
        if self.pde_terms_phys is None:
            return False
        return all((sum(beta) & 1) == 0 for beta in self.pde_terms_phys)

    def tightest_admissible_offset(self) -> np.ndarray:
        """Return the closest admissible integer List-2 offset in the PDE metric."""
        if self.metric_inv is None:
            return np.array([2.0, 0.0, 0.0], dtype=np.float64)
        r_a = self.box_circumradius_metric()
        eig_min_inv = float(np.min(np.linalg.eigvalsh(self.metric_inv)))
        max_k = max(3, math.ceil(self.mac_ratio * r_a / math.sqrt(eig_min_inv)) + 2)
        best_da = float("inf")
        best_off = np.array([2.0, 0.0, 0.0], dtype=np.float64)
        for dx in range(-max_k, max_k + 1):
            for dy in range(-max_k, max_k + 1):
                for dz in range(-max_k, max_k + 1):
                    cand = np.array([dx, dy, dz], dtype=np.float64)
                    if self.is_well_separated(cand):
                        da = math.sqrt(float(cand @ self.metric_inv @ cand))
                        if da < best_da:
                            best_da = da
                            best_off = cand
        return best_off

    def analytic_singularity_distance(
        self, offset: Sequence[float] | np.ndarray
    ) -> tuple[float, float]:
        """Return ``(d_sing_exact, d_sing_metric_lower)`` for displacement *offset*.

        For target box centered at ``offset`` and source box ``[-1/2, 1/2]^3``:

        - ``d_sing_metric_lower`` is the triangle-inequality lower bound
          :math:`\\|\\mathbf{d}\\|_{A^{-1}} - R_A > 0`.
        - ``d_sing_exact`` is the exact minimum metric distance
          :math:`\\min_{\\mathbf{u} \\in [-1/2, 1/2]^3}
          \\|\\mathbf{d} - \\mathbf{u}\\|_{A^{-1}}` from the target box center
          to the source box.
        """
        off = np.asarray(offset, dtype=np.float64)
        r_a = self.box_circumradius_metric()
        if self.metric_inv is None:
            d_norm = float(np.linalg.norm(off))
            d_lower = max(d_norm - r_a, 1e-12)
            clamped = np.clip(off, -0.5, 0.5)
            d_exact = float(np.linalg.norm(off - clamped))
            return max(d_exact, d_lower), d_lower

        m_inv = self.metric_inv
        d_norm = math.sqrt(float(off @ m_inv @ off))
        d_lower = max(d_norm - r_a, 1e-12)

        def _obj(u: np.ndarray) -> tuple[float, np.ndarray]:
            diff = off - u
            mv = m_inv @ diff
            return float(diff @ mv), -2.0 * mv

        res = minimize(
            _obj,
            np.clip(off, -0.5, 0.5),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)],
            options={"ftol": 1e-15, "gtol": 1e-14},
        )
        d_exact = math.sqrt(max(float(res.fun), 0.0))
        return max(d_exact, d_lower), d_lower

    def box_circumradius_metric(self) -> float:
        """Return the unit-box circumradius :math:`R_A` in the PDE metric."""
        corners = np.array(
            [
                (sx, sy, sz)
                for sx in (-0.5, 0.5)
                for sy in (-0.5, 0.5)
                for sz in (-0.5, 0.5)
            ],
            dtype=np.float64,
        )
        if self.metric_inv is None:
            return 0.5 * math.sqrt(3.0)
        quad = np.einsum("ni,ij,nj->n", corners, self.metric_inv, corners)
        return float(np.sqrt(np.max(quad)))

    def is_well_separated(self, offset: np.ndarray) -> bool:
        """Return whether integer displacement *offset* is far-field admissible."""
        off = np.asarray(offset, dtype=np.float64)
        if float(np.max(np.abs(off))) < 2.0:
            return False
        if self.metric_inv is None:
            return True
        dist_a = math.sqrt(float(off @ self.metric_inv @ off))
        return dist_a >= self.mac_ratio * self.box_circumradius_metric() - 1e-12

    def admissibility_ratio_rho(self) -> float:
        """Return the worst-case geometric admissibility ratio :math:`\\rho`.

        For isotropic 3D boxes under 1-box separation
        (:math:`\\|\\mathbf{d}\\|_\\infty \\ge 2`), returns the effective cube
        multipole convergence factor :math:`\\sqrt{3}/3 \\approx 0.5774`.
        For anisotropic diffusion under the metric MAC
        :math:`\\|\\mathbf{d}\\|_{A^{-1}} \\ge \\theta_A R_A`, returns the
        corresponding metric ratio :math:`R_A / (D_{A,\\min} - R_A)` scaled to
        the same effective basis factor.
        """
        if self.metric_inv is None:
            return math.sqrt(3.0) / 3.0
        # Evaluate the minimum metric separation among admissible List-2 offsets
        r_a = self.box_circumradius_metric()
        max_k = max(3, math.ceil(self.mac_ratio * r_a * 3.0) + 2)
        d_min = float("inf")
        for dx in range(-max_k, max_k + 1):
            for dy in range(-max_k, max_k + 1):
                for dz in range(-max_k, max_k + 1):
                    off = np.array([dx, dy, dz], dtype=np.float64)
                    if self.is_well_separated(off):
                        da = math.sqrt(float(off @ self.metric_inv @ off))
                        d_min = min(d_min, da)
        # Effective cube ratio matching isotropic R / (D - R) -> sqrt(3)/3
        iso_ratio = (0.5 * math.sqrt(3.0)) / (2.0 - 0.5 * math.sqrt(3.0))
        aniso_ratio = r_a / max(d_min - r_a, 1e-12)
        return float(min(0.95, (math.sqrt(3.0) / 3.0) * (aniso_ratio / iso_ratio)))


def make_anisotropic_diffusion_pde(
    eigenvalues: Sequence[float] = DEFAULT_ANISOTROPIC_EIGENVALUES,
    rotation: np.ndarray | None = None,
    *,
    mac_ratio: float = _ISOTROPIC_MAC_RATIO,
) -> NonClassicalPDESpec:
    """Create the 3D rotated anisotropic diffusion PDE specification.

    Solves :math:`-\\nabla \\cdot (A \\nabla u) = f` where
    :math:`A = Q \\operatorname{diag}(\\lambda_1, \\lambda_2, \\lambda_3) Q^T`
    is symmetric positive-definite and rotated by an orthogonal matrix
    :math:`Q \\in SO(3)`.
    """
    eigs = np.asarray(eigenvalues, dtype=np.float64)
    if eigs.shape != (3,) or np.any(eigs <= 0.0):
        raise ValueError(
            f"eigenvalues must be 3 positive numbers, got {eigenvalues!r}"
        )
    q_rot = (
        _default_rotation_3d()
        if rotation is None
        else np.ascontiguousarray(rotation, dtype=np.float64)
    )
    if q_rot.shape != (3, 3):
        raise ValueError(f"rotation must have shape (3, 3), got {q_rot.shape}")
    if float(np.linalg.norm(q_rot.T @ q_rot - np.eye(3))) > 1e-10:
        raise ValueError("rotation must be an orthogonal 3x3 matrix")

    a_mat = np.ascontiguousarray(q_rot @ np.diag(eigs) @ q_rot.T, dtype=np.float64)
    a_inv = np.ascontiguousarray(
        q_rot @ np.diag(1.0 / eigs) @ q_rot.T, dtype=np.float64
    )
    inv_pref = 1.0 / (4.0 * math.pi * math.sqrt(float(np.prod(eigs))))

    a00 = float(a_inv[0, 0])
    a11 = float(a_inv[1, 1])
    a22 = float(a_inv[2, 2])
    a01_2 = float(2.0 * a_inv[0, 1])
    a02_2 = float(2.0 * a_inv[0, 2])
    a12_2 = float(2.0 * a_inv[1, 2])

    def _eval_aniso(disp: np.ndarray) -> np.ndarray:
        dx = disp[..., 0]
        dy = disp[..., 1]
        dz = disp[..., 2]
        quad = (
            a00 * (dx * dx)
            + a11 * (dy * dy)
            + a22 * (dz * dz)
            + a01_2 * (dx * dy)
            + a02_2 * (dx * dz)
            + a12_2 * (dy * dz)
        )
        return inv_pref / np.sqrt(quad)

    pde_terms = {
        (2, 0, 0): float(a_mat[0, 0]),
        (0, 2, 0): float(a_mat[1, 1]),
        (0, 0, 2): float(a_mat[2, 2]),
        (1, 1, 0): float(2.0 * a_mat[0, 1]),
        (1, 0, 1): float(2.0 * a_mat[0, 2]),
        (0, 1, 1): float(2.0 * a_mat[1, 2]),
    }
    return NonClassicalPDESpec(
        name="anisotropic_diffusion_3d",
        pde_order=2,
        n_components=1,
        is_homogeneous=True,
        homogeneity_power=-1,
        is_self_adjoint=True,
        kernel_eval=_eval_aniso,
        pde_terms_phys=pde_terms,
        metric_inv=a_inv,
        mac_ratio=float(mac_ratio),
        metadata={
            "eigenvalues": [float(v) for v in eigs],
            "tensor_A": a_mat.tolist(),
            "condition_number_A": float(np.max(eigs) / np.min(eigs)),
        },
    )


def make_advection_diffusion_pde(
    drift: Sequence[float] = DEFAULT_ADVECTION_DRIFT,
) -> NonClassicalPDESpec:
    """Create the 3D advection--diffusion PDE specification.

    Solves :math:`-\\Delta u + 2\\mathbf{b} \\cdot \\nabla u = f` with
    non-symmetric Green's function
    :math:`G(\\mathbf{r}) = \\exp(\\mathbf{b}\\cdot\\mathbf{r} -
    \\|\\mathbf{b}\\| r) / (4\\pi r)`.
    """
    b_vec = np.asarray(drift, dtype=np.float64)
    if b_vec.shape != (3,):
        raise ValueError(f"drift must have length 3, got {drift!r}")
    b_norm = float(np.linalg.norm(b_vec))
    inv_4pi = 1.0 / (4.0 * math.pi)

    b0 = float(b_vec[0])
    b1 = float(b_vec[1])
    b2 = float(b_vec[2])

    def _eval_advdiff(disp: np.ndarray) -> np.ndarray:
        dx = disp[..., 0]
        dy = disp[..., 1]
        dz = disp[..., 2]
        r = np.sqrt(dx * dx + dy * dy + dz * dz)
        br = b0 * dx + b1 * dy + b2 * dz
        return inv_4pi * np.exp(br - b_norm * r) / r

    # Target satisfies (-Delta + 2 b . grad) u = 0 <=> (Delta - 2 b . grad) u = 0
    pde_terms = {
        (2, 0, 0): 1.0,
        (0, 2, 0): 1.0,
        (0, 0, 2): 1.0,
        (1, 0, 0): float(-2.0 * b_vec[0]),
        (0, 1, 0): float(-2.0 * b_vec[1]),
        (0, 0, 1): float(-2.0 * b_vec[2]),
    }
    return NonClassicalPDESpec(
        name="advection_diffusion_3d",
        pde_order=2,
        n_components=1,
        is_homogeneous=False,
        homogeneity_power=0,
        is_self_adjoint=(b_norm == 0.0),
        kernel_eval=_eval_advdiff,
        pde_terms_phys=pde_terms,
        is_isotropic=(b_norm == 0.0),
        metadata={"drift": [float(v) for v in b_vec], "drift_norm": b_norm},
    )


def make_biharmonic_pde() -> NonClassicalPDESpec:
    """Create the 3D biharmonic PDE specification (:math:`\\Delta^2 u = f`)."""
    c_bih = -1.0 / (8.0 * math.pi)

    def _eval_bih(disp: np.ndarray) -> np.ndarray:
        return c_bih * np.linalg.norm(disp, axis=-1)

    pde_terms = {
        (4, 0, 0): 1.0,
        (0, 4, 0): 1.0,
        (0, 0, 4): 1.0,
        (2, 2, 0): 2.0,
        (2, 0, 2): 2.0,
        (0, 2, 2): 2.0,
    }
    return NonClassicalPDESpec(
        name="biharmonic_3d",
        pde_order=4,
        n_components=1,
        is_homogeneous=True,
        homogeneity_power=1,
        is_self_adjoint=True,
        kernel_eval=_eval_bih,
        pde_terms_phys=pde_terms,
        is_isotropic=True,
        metadata={"order": 4},
    )


def make_modified_biharmonic_pde(
    kappa: float = DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
) -> NonClassicalPDESpec:
    """Create the 3D modified biharmonic (Brinkman-like) PDE specification.

    Solves :math:`\\Delta(\\Delta - \\kappa^2) u = f` with Green's function
    :math:`G(r) = (1 - e^{-\\kappa r}) / (4\\pi \\kappa^2 r)`.
    """
    kap = float(kappa)
    if not math.isfinite(kap) or kap <= 0.0:
        raise ValueError(f"kappa must be finite and > 0, got {kappa!r}")
    inv_pref = 1.0 / (4.0 * math.pi * kap * kap)

    def _eval_modbih(disp: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(disp, axis=-1)
        return (-inv_pref) * np.expm1(-kap * r) / r

    k2 = kap * kap
    pde_terms = {
        (4, 0, 0): 1.0,
        (0, 4, 0): 1.0,
        (0, 0, 4): 1.0,
        (2, 2, 0): 2.0,
        (2, 0, 2): 2.0,
        (0, 2, 2): 2.0,
        (2, 0, 0): -k2,
        (0, 2, 0): -k2,
        (0, 0, 2): -k2,
    }
    return NonClassicalPDESpec(
        name="modified_biharmonic_3d",
        pde_order=4,
        n_components=1,
        is_homogeneous=False,
        homogeneity_power=0,
        is_self_adjoint=True,
        kernel_eval=_eval_modbih,
        pde_terms_phys=pde_terms,
        is_isotropic=True,
        metadata={"kappa": kap},
    )


def make_navier_elasticity_pde(
    mu: float = DEFAULT_NAVIER_MU,
    nu: float = DEFAULT_NAVIER_NU,
) -> NonClassicalPDESpec:
    """Create the 3D Navier linear elasticity (Kelvinlet) PDE specification.

    Solves :math:`-\\mu \\Delta \\mathbf{u} - (\\lambda + \\mu)
    \\nabla(\\nabla \\cdot \\mathbf{u}) = \\mathbf{f}` with Lamé parameter
    :math:`\\lambda = 2\\mu\\nu / (1 - 2\\nu)` and :math:`3 \\times 3`
    Kelvinlet fundamental solution.
    """
    mu_f = float(mu)
    nu_f = float(nu)
    if not math.isfinite(mu_f) or mu_f <= 0.0:
        raise ValueError(f"mu must be finite and > 0, got {mu!r}")
    if not (-1.0 < nu_f < 0.5):
        raise ValueError(f"Poisson ratio nu must lie in (-1, 0.5), got {nu!r}")
    c_kelv = 1.0 / (16.0 * math.pi * mu_f * (1.0 - nu_f))
    c_iso = 3.0 - 4.0 * nu_f
    eye3 = np.eye(3, dtype=np.float64)

    def _eval_kelvin(disp: np.ndarray) -> np.ndarray:
        r2 = np.sum(disp * disp, axis=-1)
        r = np.sqrt(r2)
        inv_r = 1.0 / r
        inv_r3 = inv_r / r2
        outer = disp[..., :, None] * disp[..., None, :]
        eye_b = eye3[(None,) * (disp.ndim - 1) + (slice(None), slice(None))]
        return c_kelv * (
            c_iso * eye_b * inv_r[..., None, None]
            + outer * inv_r3[..., None, None]
        )

    return NonClassicalPDESpec(
        name="navier_elasticity_3d",
        pde_order=2,
        n_components=3,
        is_homogeneous=True,
        homogeneity_power=-1,
        is_self_adjoint=True,
        kernel_eval=_eval_kelvin,
        pde_terms_phys=None,
        mu=mu_f,
        nu=nu_f,
        is_isotropic=True,
        metadata={
            "mu": mu_f,
            "nu": nu_f,
            "lambda": float(2.0 * mu_f * nu_f / (1.0 - 2.0 * nu_f)),
        },
    )


# ---------------------------------------------------------------------------
# 2. A Priori Error Bounds & Basis Dimension Comparisons
# ---------------------------------------------------------------------------


def basis_dimension_comparison(
    pde: NonClassicalPDESpec,
    order: int,
    p_ki: int,
) -> dict[str, int | float]:
    """Compare basis dimensions across full polynomials, PDE-conforming, and KIFMM.

    Returns a dictionary containing:

    - ``n_full_poly``: :math:`d_{\\text{comp}} \\binom{p + 3}{3}`,
    - ``n_pde_basis``: :math:`d_{\\text{comp}} [\\binom{p + 3}{3} -
      \\binom{p - m + 3}{3}]`,
    - ``n_kifmm``: proxy-surface KIFMM DOF count
      (:math:`d_{\\text{comp}}(6(p_{\\text{ki}}-1)^2 + 2)` for 2nd-order PDEs,
      two-shell count for 4th-order PDEs),
    - ``poly_to_pde_ratio`` and ``kifmm_to_pde_ratio``.
    """
    p = int(order)
    m = int(pde.pde_order)
    dc = int(pde.n_components)
    n_full = dc * math.comb(p + 3, 3)
    n_removed = dc * (math.comb(p - m + 3, 3) if p >= m else 0)
    n_pde = n_full - n_removed
    pk = int(p_ki)
    n_ki_single = 6 * (pk - 1) ** 2 + 2
    if m == 4:
        pk2 = max(3, pk - 2)
        n_ki = dc * (n_ki_single + 6 * (pk2 - 1) ** 2 + 2)
    else:
        n_ki = dc * n_ki_single
    return {
        "order": p,
        "p_ki": pk,
        "pde_order": m,
        "n_components": dc,
        "n_full_poly": n_full,
        "n_pde_basis": n_pde,
        "n_kifmm": n_ki,
        "poly_to_pde_ratio": float(n_full) / max(float(n_pde), 1.0),
        "kifmm_to_pde_ratio": float(n_ki) / max(float(n_pde), 1.0),
    }


def _analytic_contour_modulus_bound(
    pde: NonClassicalPDESpec,
    r_min: float,
    r_max: float,
) -> float:
    """Return a closed-form analytic upper bound on ``|G(z)|`` on the Cauchy disk.

    Given positive lower and upper metric-norm envelopes ``r_min <= |z|_M <= r_max``
    along the complex continuation :math:`\\mathbf{z}(\\zeta) = h(\\mathbf{d} -
    \\mathbf{u} + \\zeta \\mathbf{v})` with
    :math:`|\\zeta| = r < \\rho_{\\text{analytic}}`,
    evaluates an analytical upper bound on :math:`\\|G(\\mathbf{z}(\\zeta))\\|`
    that depends only on the closed-form Green's function (never on any empirical
    error measurement).
    """
    r_lo = max(float(r_min), 1e-300)
    r_hi = max(float(r_max), r_lo)
    meta = pde.metadata or {}
    if pde.name == "anisotropic_diffusion_3d":
        eigs = np.asarray(
            meta.get("eigenvalues", DEFAULT_ANISOTROPIC_EIGENVALUES),
            dtype=np.float64,
        )
        inv_pref = 1.0 / (4.0 * math.pi * math.sqrt(float(np.prod(eigs))))
        return float(inv_pref / r_lo)
    if pde.name == "advection_diffusion_3d":
        b_norm = float(meta.get("drift_norm", 0.0))
        return float(math.exp(2.0 * b_norm * r_hi) / (4.0 * math.pi * r_lo))
    if pde.name == "biharmonic_3d":
        return float(r_hi / (8.0 * math.pi))
    if pde.name == "modified_biharmonic_3d":
        kap = float(meta.get("kappa", DEFAULT_MODIFIED_BIHARMONIC_KAPPA))
        return float(
            (1.0 + math.exp(kap * r_hi)) / (4.0 * math.pi * kap * kap * r_lo)
        )
    if pde.name == "navier_elasticity_3d":
        c_kelv = 1.0 / (16.0 * math.pi * pde.mu * (1.0 - pde.nu))
        c_iso = abs(3.0 - 4.0 * pde.nu)
        return float(
            c_kelv * (math.sqrt(3.0) * c_iso / r_lo + (r_hi * r_hi) / (r_lo**3))
        )
    # Generic fallback for custom kernels: evaluate on real sphere at r_lo
    sample_r = np.array([[r_lo, 0.0, 0.0]], dtype=np.float64)
    val = float(np.linalg.norm(pde.kernel_eval(sample_r)))
    return max(val, 1e-300)


def _real_kernel_min_modulus(
    pde: NonClassicalPDESpec,
    offset: np.ndarray,
    box_extent: float,
) -> float:
    """Return a rigorous lower bound on ``||G(h(offset + v - u))||``."""
    b_ext = float(box_extent)
    r_a = pde.box_circumradius_metric()
    if pde.metric_inv is None:
        d_norm = float(np.linalg.norm(offset))
    else:
        d_norm = math.sqrt(float(offset @ pde.metric_inv @ offset))
    r_real_min = b_ext * max(d_norm - 2.0 * r_a, 1e-12)
    r_real_max = b_ext * (d_norm + 2.0 * r_a)
    meta = pde.metadata or {}

    if pde.name == "anisotropic_diffusion_3d":
        eigs = np.asarray(
            meta.get("eigenvalues", DEFAULT_ANISOTROPIC_EIGENVALUES),
            dtype=np.float64,
        )
        inv_pref = 1.0 / (4.0 * math.pi * math.sqrt(float(np.prod(eigs))))
        return float(inv_pref / r_real_max)
    if pde.name == "advection_diffusion_3d":
        b_norm = float(meta.get("drift_norm", 0.0))
        return float(
            math.exp(-2.0 * b_norm * r_real_max) / (4.0 * math.pi * r_real_max)
        )
    if pde.name == "biharmonic_3d":
        return float(r_real_min / (8.0 * math.pi))
    if pde.name == "modified_biharmonic_3d":
        kap = float(meta.get("kappa", DEFAULT_MODIFIED_BIHARMONIC_KAPPA))
        return float(
            (-math.expm1(-kap * r_real_min))
            / (4.0 * math.pi * kap * kap * r_real_max)
        )
    if pde.name == "navier_elasticity_3d":
        # Kelvinlet eigenvalues at displacement r are c_kelv*(3-4*nu)/r (twice)
        # and c_kelv*(4-4*nu)/r (once); Frobenius norm is strictly monotone in 1/r.
        c_kelv = 1.0 / (16.0 * math.pi * pde.mu * (1.0 - pde.nu))
        frob_unit = math.sqrt(
            2.0 * (3.0 - 4.0 * pde.nu) ** 2 + (4.0 - 4.0 * pde.nu) ** 2
        )
        return float(c_kelv * frob_unit / r_real_max)
    # Generic fallback: evaluate on box corners
    corners = np.array(
        [
            (sx, sy, sz)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ],
        dtype=np.float64,
    )
    vals = pde.kernel_eval(b_ext * (offset[None, :] + corners))
    if pde.n_components == 1:
        return max(float(np.min(np.abs(vals))), 1e-300)
    norms = np.linalg.norm(vals.reshape(vals.shape[0], -1), axis=1)
    return max(float(np.min(norms)), 1e-300)


def a_priori_error_bound(
    pde: NonClassicalPDESpec,
    order: int,
    *,
    offset: Sequence[float] | np.ndarray | None = None,
    box_extent: float = 0.25,
    constant: float | None = None,
) -> dict[str, Any]:
    """Return a non-tautological Cauchy-remainder analytic error upper bound.

    For a well-separated pair of 3D boxes separated by integer displacement
    :math:`\\mathbf{d}` (defaulting to the tightest admissible List-2 offset
    for *pde*), computes the exact singularity distance
    :math:`d_{\\text{sing}} = \\min_{\\mathbf{u} \\in [-1/2, 1/2]^3}
    \\|\\mathbf{d} - \\mathbf{u}\\|_{M}` (bounded below by
    :math:`\\|\\mathbf{d}\\|_{M} - R_M > 0`), the complex-analyticity radius
    :math:`\\rho_{\\text{analytic}} = d_{\\text{sing}} / R_M > 1` (so
    :math:`\\rho_{\\text{analytic}}^{-1} = \\sqrt{3}/3` for isotropic 3D cubes
    at :math:`\\mathbf{d} = (2, 0, 0)`), and minimizes the closed-form Cauchy
    Taylor remainder bound over contour radii
    :math:`r \\in (1, \\rho_{\\text{analytic}})`:

    .. math::

        \\text{analytic\\_bound}(p) = \\inf_{1 < r < \\rho_{\\text{analytic}}}
        \\frac{2\\, M_G(r)}{G_{\\min}\\, r^p (r - 1)}.

    The bound depends strictly on the closed-form PDE Green's function and box
    geometry—with zero empirical fitting and zero circular self-comparison.
    """
    p = int(order)
    b_ext = float(box_extent)
    off_arr = (
        pde.tightest_admissible_offset()
        if offset is None
        else np.asarray(offset, dtype=np.float64)
    )
    r_a = pde.box_circumradius_metric()
    d_sing, d_sing_lower = pde.analytic_singularity_distance(off_arr)
    rho_analytic = d_sing / max(r_a, 1e-300)
    if rho_analytic <= 1.0:
        raise ValueError(
            f"Offset {off_arr.tolist()} is not well-separated "
            f"(rho_analytic={rho_analytic:.4f} <= 1)"
        )
    if pde.metric_inv is None:
        d_norm = float(np.linalg.norm(off_arr))
    else:
        d_norm = math.sqrt(float(off_arr @ pde.metric_inv @ off_arr))
    d_max = d_norm + r_a
    g_min = _real_kernel_min_modulus(pde, off_arr, b_ext)

    # Optimize contour radius r in (1, rho_analytic) on a fine deterministic grid
    # concentrated near the theoretical saddle point r* ~ rho_analytic * p/(p+2).
    eps_margin = 1e-4 * (rho_analytic - 1.0)
    r_lo_grid = 1.0 + eps_margin
    r_hi_grid = rho_analytic - eps_margin
    r_grid = np.linspace(r_lo_grid, r_hi_grid, 128)
    best_bound = float("inf")
    best_r = float(r_grid[0])
    best_mg = float("inf")
    for r_cand in r_grid:
        rf = float(r_cand)
        r_min_phys = b_ext * (d_sing - rf * r_a)
        r_max_phys = b_ext * (d_max + rf * r_a)
        mg = _analytic_contour_modulus_bound(pde, r_min_phys, r_max_phys)
        cand_bound = (2.0 * mg) / (g_min * (rf**p) * (rf - 1.0))
        if cand_bound < best_bound:
            best_bound = cand_bound
            best_r = rf
            best_mg = mg

    if constant is not None:
        best_bound *= float(constant)

    dc = int(pde.n_components)
    m = int(pde.pde_order)
    n_pde = dc * (math.comb(p + 3, 3) - (math.comb(p - m + 3, 3) if p >= m else 0))
    return {
        "order": p,
        "n_pde_basis": n_pde,
        "offset": [float(v) for v in off_arr],
        "box_extent": b_ext,
        "box_circumradius_metric": r_a,
        "d_sing": d_sing,
        "d_sing_metric_lower": d_sing_lower,
        "rho_analytic": rho_analytic,
        "analytic_decay_factor": 1.0 / rho_analytic,
        "rho": 1.0 / rho_analytic,
        "optimal_contour_radius": best_r,
        "max_contour_modulus": best_mg,
        "min_real_modulus": g_min,
        "analytic_bound": float(best_bound),
        "error_bound": float(best_bound),
    }


# ---------------------------------------------------------------------------
# 3. Unified Orthonormal PDE-Conforming Basis (Scalar + Coupled Vector)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _mono_to_leg_1d(order: int) -> np.ndarray:
    """Return exact 1D monomial-to-orthonormal-Legendre transform on [-1/2, 1/2]."""
    p = int(order)
    t_gl, w_gl = leggauss(p + 2)
    u = 0.5 * t_gl
    wu = 0.5 * w_gl
    s = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v_leg = legvander(t_gl, p) * s[None, :]
    v_mon = u[:, None] ** np.arange(p + 1, dtype=np.float64)[None, :]
    c_mat = np.ascontiguousarray((v_leg.T * wu[None, :]) @ v_mon, dtype=np.float64)
    c_mat[np.abs(c_mat) < 1e-15] = 0.0
    c_mat.setflags(write=False)
    return c_mat


@dataclass(frozen=True)
class VectorLegendrePDEBasis:
    """Orthonormal 3D vector PDE-conforming Legendre basis on :math:`[-1/2, 1/2]^3`.

    Stores a strictly orthonormal matrix :math:`Q` of shape
    ``(3 * n_full, n_modes)`` satisfying :math:`Q^T Q = I`
    (:math:`\\kappa_2(Q) = 1.000`) whose columns span the degree-:math:`p`
    vector polynomial nullspace of the coupled 3D Navier elasticity operator
    with exact dimension :math:`3 (p + 1)^2`.
    """

    order: int
    n_components: int
    full_ids: tuple[tuple[int, int, int], ...]
    q_mat: np.ndarray
    mu: float
    nu: float

    @property
    def n_full_scalar(self) -> int:
        """Number of scalar degree-:math:`p` tensor Legendre modes."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of orthonormal vector PDE-conforming basis modes."""
        return int(self.q_mat.shape[1])


@lru_cache(maxsize=32)
def build_navier_orthonormal_basis(
    order: int,
    *,
    mu: float = DEFAULT_NAVIER_MU,
    nu: float = DEFAULT_NAVIER_NU,
) -> VectorLegendrePDEBasis:
    """Build and cache the strictly orthonormal 3D Navier Legendre basis.

    Uses homogeneous degree-by-degree nullspace extraction with 8-sector
    shifted-parity blocking followed by exact Legendre-metric Householder QR,
    achieving :math:`\\|Q^T Q - I\\|_2 < 10^{-13}` and exact dimension
    :math:`3(p + 1)^2`.
    """
    p = int(order)
    if p < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    mu_f = float(mu)
    nu_f = float(nu)
    lam_f = 2.0 * mu_f * nu_f / (1.0 - 2.0 * nu_f)
    c1 = _mono_to_leg_1d(p)

    from volumential.fmm.taylor_m2l.basis import _canonical_full_multi_indices
    from volumential.fmm.taylor_m2l.legendre_basis import _qr_nullspace_trailing

    full_ids_raw = _canonical_full_multi_indices(p, dim=3)
    full_ids = tuple((int(a), int(b), int(g)) for a, b, g in full_ids_raw)
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    n_full = len(full_ids)
    pars_scalar = (
        (ids_arr[:, 0] & 1) | ((ids_arr[:, 1] & 1) << 1) | ((ids_arr[:, 2] & 1) << 2)
    )

    sec_rows: list[list[tuple[int, np.ndarray]]] = []
    for code in range(8):
        r_list: list[tuple[int, np.ndarray]] = []
        for comp in range(3):
            tpar = code ^ (1 << comp)
            r_list.append((comp, np.flatnonzero(pars_scalar == tpar)))
        sec_rows.append(r_list)

    sec_cols: list[list[np.ndarray]] = [[] for _ in range(8)]
    for n in range(p + 1):
        m_ids = [
            (a, b, n - a - b) for a in range(n + 1) for b in range(n - a + 1)
        ]
        m_arr = np.asarray(m_ids, dtype=np.int32)
        m_par = (
            (m_arr[:, 0] & 1) | ((m_arr[:, 1] & 1) << 1) | ((m_arr[:, 2] & 1) << 2)
        )
        r_ids_all: list[tuple[int, int, int]] = []
        r_par_all = np.empty(0, dtype=np.int32)
        if n >= 2:
            r_ids_all = [
                (a, b, n - 2 - a - b)
                for a in range(n - 1)
                for b in range(n - 1 - a)
            ]
            r_arr_all = np.asarray(r_ids_all, dtype=np.int32)
            r_par_all = (
                (r_arr_all[:, 0] & 1)
                | ((r_arr_all[:, 1] & 1) << 1)
                | ((r_arr_all[:, 2] & 1) << 2)
            )

        for code in range(8):
            c_sub = [
                (comp, np.flatnonzero(m_par == (code ^ (1 << comp))))
                for comp in range(3)
            ]
            nb = sum(int(idx.size) for _, idx in c_sub)
            if nb == 0:
                continue
            if n < 2:
                null_m = np.eye(nb, dtype=np.float64)
            else:
                r_sub = [
                    (comp, np.flatnonzero(r_par_all == (code ^ (1 << comp))))
                    for comp in range(3)
                ]
                mr = sum(int(idx.size) for _, idx in r_sub)
                nf = nb - mr
                if nf <= 0:
                    continue
                if mr == 0:
                    null_m = np.eye(nb, dtype=np.float64)
                else:
                    l_mat = np.zeros((mr, nb), dtype=np.float64)
                    r_loc: dict[tuple[int, tuple[int, int, int]], int] = {}
                    ro = 0
                    for comp, ridx in r_sub:
                        for loc_i, glob_i in enumerate(ridx):
                            r_loc[(comp, r_ids_all[int(glob_i)])] = ro + loc_i
                        ro += int(ridx.size)
                    co = 0
                    for cj, cidx in c_sub:
                        for loc_j, glob_j in enumerate(cidx):
                            tup = m_ids[int(glob_j)]
                            col = co + loc_j
                            for ax in range(3):
                                deg_ax = tup[ax]
                                if deg_ax >= 2:
                                    nt = list(tup)
                                    nt[ax] -= 2
                                    coeff = (
                                        (mu_f + (lam_f + mu_f))
                                        if ax == cj
                                        else mu_f
                                    )
                                    l_mat[
                                        r_loc[(cj, (nt[0], nt[1], nt[2]))], col
                                    ] += coeff * float(deg_ax * (deg_ax - 1))
                            if tup[cj] >= 1:
                                for ci in range(3):
                                    if ci == cj or tup[ci] < 1:
                                        continue
                                    nt = list(tup)
                                    nt[ci] -= 1
                                    nt[cj] -= 1
                                    l_mat[
                                        r_loc[(ci, (nt[0], nt[1], nt[2]))], col
                                    ] += (lam_f + mu_f) * float(tup[ci] * tup[cj])
                        co += int(cidx.size)
                    null_m = _qr_nullspace_trailing(l_mat, nf)

            nb_sec = sum(int(idx.size) for _, idx in sec_rows[code])
            leg_blk = np.zeros((nb_sec, null_m.shape[1]), dtype=np.float64)
            co = 0
            lo = 0
            for comp, cidx in c_sub:
                _, leg_idx = sec_rows[code][comp]
                n_leg_c = int(leg_idx.size)
                if cidx.size > 0 and n_leg_c > 0:
                    li = ids_arr[leg_idx]
                    mi = m_arr[cidx]
                    t_m2l = (
                        c1[np.ix_(li[:, 0], mi[:, 0])]
                        * c1[np.ix_(li[:, 1], mi[:, 1])]
                        * c1[np.ix_(li[:, 2], mi[:, 2])]
                    )
                    leg_blk[lo : lo + n_leg_c, :] = (
                        t_m2l @ null_m[co : co + cidx.size, :]
                    )
                co += int(cidx.size)
                lo += n_leg_c
            sec_cols[code].append(leg_blk)

    n_modes_total = 3 * (p + 1) ** 2
    q_mat = np.zeros((3 * n_full, n_modes_total), dtype=np.float64)
    col_off = 0
    for code in range(8):
        if not sec_cols[code]:
            continue
        m_sec = np.hstack(sec_cols[code])
        q_sec, _ = np.linalg.qr(m_sec, mode="reduced")
        nf_sec = int(q_sec.shape[1])
        row_indices = np.concatenate(
            [comp * n_full + leg_idx for comp, leg_idx in sec_rows[code]]
        )
        q_mat[row_indices, col_off : col_off + nf_sec] = q_sec
        col_off += nf_sec

    q_mat = np.ascontiguousarray(q_mat[:, :col_off], dtype=np.float64)
    q_mat.setflags(write=False)
    return VectorLegendrePDEBasis(
        order=p,
        n_components=3,
        full_ids=full_ids,
        q_mat=q_mat,
        mu=mu_f,
        nu=nu_f,
    )


def eval_navier_orthonormal_basis(
    basis: VectorLegendrePDEBasis,
    pts: np.ndarray,
) -> np.ndarray:
    """Evaluate the orthonormal 3D Navier basis at dimensionless points ``(N, 3)``.

    Returns an array of shape ``(N, 3, n_modes)`` where entry ``[i, c, m]`` is
    the :math:`c`-th displacement component of mode :math:`m` at point
    :math:`\\mathbf{u}_i \\in [-\\tfrac{1}{2}, \\tfrac{1}{2}]^3`.
    """
    u = np.asarray(pts, dtype=np.float64)
    if u.ndim != 2 or u.shape[1] != 3:
        raise ValueError(f"pts must have shape (N, 3), got {u.shape}")
    p = basis.order
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v0 = legvander(2.0 * u[:, 0], p) * s2[None, :]
    v1 = legvander(2.0 * u[:, 1], p) * s2[None, :]
    v2 = legvander(2.0 * u[:, 2], p) * s2[None, :]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    phi = v0[:, fi[:, 0]] * v1[:, fi[:, 1]] * v2[:, fi[:, 2]]  # (N, n_full)
    nf = basis.n_full_scalar
    out = np.empty((u.shape[0], 3, basis.n_modes), dtype=np.float64)
    for comp in range(3):
        out[:, comp, :] = phi @ basis.q_mat[comp * nf : (comp + 1) * nf, :]
    return np.ascontiguousarray(out, dtype=np.float64)


def build_navier_all_orthant_m2m(
    basis: VectorLegendrePDEBasis,
) -> np.ndarray:
    """Return exact 8-orthant M2M matrices ``(8, n_modes, n_modes)`` for Navier.

    Follows the standard octant-bit convention where bit ``ax`` of ``oct_id``
    is ``0`` for the ``+1/4`` half and ``1`` for the ``-1/4`` half along axis
    ``ax``. Computes octant ``0`` once and derives the remaining 7 octants in
    microseconds via exact parity reflection symmetry
    :math:`T_{\\text{m2m}}[\\text{oct}] = D_{\\text{oct}} T_{\\text{m2m}}[0]
    D_{\\text{oct}}`. The transpose ``T_m2m[oct_id].T`` is the exact L2L matrix.
    """
    p = basis.order
    nf = basis.n_full_scalar
    nm = basis.n_modes
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    from volumential.fmm.taylor_m2l.legendre_basis import legendre_shift_matrix_1d

    s_pos = legendre_shift_matrix_1d(p, p, half_sign=1.0)

    # Compute only octant 0 (+1/4, +1/4, +1/4) once
    t_oct0 = np.zeros((nm, nm), dtype=np.float64)
    for comp in range(3):
        qc = basis.q_mat[comp * nf : (comp + 1) * nf, :]
        tc = np.zeros((p + 1, p + 1, p + 1, nm), dtype=np.float64)
        tc[fi[:, 0], fi[:, 1], fi[:, 2], :] = qc
        t1 = np.einsum("ai,abgm->ibgm", s_pos, tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s_pos, t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s_pos, t2, optimize=True)
        sq = t3[fi[:, 0], fi[:, 1], fi[:, 2], :]
        t_oct0 += qc.T @ sq

    parities = _extract_mode_parities(basis)
    assert parities is not None
    out = np.empty((8, nm, nm), dtype=np.float64)
    out[0] = t_oct0
    for oct_id in range(1, 8):
        d = np.ones(nm, dtype=np.float64)
        if oct_id & 1:
            d[(parities & 1) != 0] *= -1.0
        if (oct_id >> 1) & 1:
            d[(parities & 2) != 0] *= -1.0
        if (oct_id >> 2) & 1:
            d[(parities & 4) != 0] *= -1.0
        out[oct_id] = (t_oct0 * d[:, None]) * d[None, :]
    return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class OrthonormalPDEBasis:
    """Unified wrapper over scalar and vector orthonormal PDE-conforming bases."""

    pde: NonClassicalPDESpec
    order: int
    box_extent: float
    target_basis: LegendreBasisSpec | VectorLegendrePDEBasis
    source_basis: LegendreBasisSpec | VectorLegendrePDEBasis

    @property
    def n_modes(self) -> int:
        """Number of target-side orthonormal PDE modes per box."""
        return int(self.target_basis.n_modes)

    @property
    def n_source_modes(self) -> int:
        """Number of source-side orthonormal PDE modes per box."""
        return int(self.source_basis.n_modes)

    @property
    def q_mat_target(self) -> np.ndarray:
        """Return orthonormal coefficient matrix ``Q`` of the target basis."""
        return self.target_basis.q_mat

    @property
    def q_mat_source(self) -> np.ndarray:
        """Return orthonormal coefficient matrix ``Q`` of the source basis."""
        return self.source_basis.q_mat

    def eval_target(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate target basis at dimensionless coordinates ``pts (N, 3)``."""
        if isinstance(self.target_basis, VectorLegendrePDEBasis):
            return eval_navier_orthonormal_basis(self.target_basis, pts)
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(self.target_basis, pts)

    def eval_source(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate source basis at dimensionless coordinates ``pts (N, 3)``."""
        if isinstance(self.source_basis, VectorLegendrePDEBasis):
            return eval_navier_orthonormal_basis(self.source_basis, pts)
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(self.source_basis, pts)


def build_orthonormal_pde_basis(
    pde: NonClassicalPDESpec,
    order: int,
    *,
    box_extent: float = 1.0,
) -> OrthonormalPDEBasis:
    """Build the unified orthonormal PDE-conforming basis for any supported PDE.

    For scalar PDEs, delegates directly to
    :func:`~volumential.fmm.taylor_m2l.legendre_basis.build_legendre_pde_basis`
    (automatically building the formal-adjoint source basis
    :math:`\\ker \\mathcal{L}^*` when the PDE is non-self-adjoint). For coupled
    3D Navier elasticity, builds the parity-blocked :math:`3(p + 1)^2` vector
    Legendre nullspace via :func:`build_navier_orthonormal_basis`.
    """
    p = int(order)
    b_ext = float(box_extent)
    if pde.n_components == 3:
        vec_bas = build_navier_orthonormal_basis(p, mu=pde.mu, nu=pde.nu)
        return OrthonormalPDEBasis(
            pde=pde,
            order=p,
            box_extent=b_ext,
            target_basis=vec_bas,
            source_basis=vec_bas,
        )
    assert pde.pde_terms_phys is not None
    from volumential.fmm.taylor_m2l.legendre_basis import (
        adjoint_pde_terms,
        build_legendre_pde_basis,
    )

    eff_ext = 1.0 if pde.is_homogeneous else b_ext
    tgt_bas = build_legendre_pde_basis(
        p, pde_terms=pde.pde_terms_phys, box_extent=eff_ext, dim=3
    )
    if pde.is_self_adjoint:
        src_bas = tgt_bas
    else:
        src_bas = build_legendre_pde_basis(
            p,
            pde_terms=adjoint_pde_terms(pde.pde_terms_phys),
            box_extent=eff_ext,
            dim=3,
        )
    return OrthonormalPDEBasis(
        pde=pde,
        order=p,
        box_extent=b_ext,
        target_basis=tgt_bas,
        source_basis=src_bas,
    )


def _gl_two_shell_nodes_3d(m_out: int, m_in: int) -> np.ndarray:
    """Return symmetric 2-shell Gauss--Legendre cube-face nodes in [-1/2, 1/2]^3."""
    pts_list: list[np.ndarray] = []
    for m_s, rad in ((int(m_out), 0.5), (int(m_in), 0.31)):
        if m_s <= 0:
            continue
        t_gl, _ = leggauss(m_s)
        u_s = rad * t_gl
        g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
        g1_f, g2_f = g1.ravel(), g2.ravel()
        for ax in range(3):
            for sgn in (-rad, rad):
                arr = np.empty((g1_f.size, 3), dtype=np.float64)
                if ax == 0:
                    arr[:, 0], arr[:, 1], arr[:, 2] = sgn, g1_f, g2_f
                elif ax == 1:
                    arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, sgn, g2_f
                else:
                    arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, sgn
                pts_list.append(arr)
    return np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)


def _gl_two_shell_pos_octant_nodes_3d(m_out: int, m_in: int) -> np.ndarray:
    """Return strictly positive-octant Gauss--Legendre face nodes for even orders."""
    pts_list: list[np.ndarray] = []
    for m_s, rad in ((int(m_out), 0.5), (int(m_in), 0.31)):
        if m_s <= 0:
            continue
        t_gl, _ = leggauss(m_s)
        u_pos = rad * t_gl[m_s // 2 :]
        g1, g2 = np.meshgrid(u_pos, u_pos, indexing="ij")
        g1_f, g2_f = g1.ravel(), g2.ravel()
        for ax in range(3):
            arr = np.empty((g1_f.size, 3), dtype=np.float64)
            if ax == 0:
                arr[:, 0], arr[:, 1], arr[:, 2] = rad, g1_f, g2_f
            elif ax == 1:
                arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, rad, g2_f
            else:
                arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, rad
            pts_list.append(arr)
    return np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)


def _octant_sign_table() -> np.ndarray:
    """Return ``(8, 3)`` sign table for octants ``oct = b0 | (b1<<1) | (b2<<2)``."""
    return np.array(
        [
            (
                -1.0 if (oct_id & 1) else 1.0,
                -1.0 if ((oct_id >> 1) & 1) else 1.0,
                -1.0 if ((oct_id >> 2) & 1) else 1.0,
            )
            for oct_id in range(8)
        ],
        dtype=np.float64,
    )


def _walsh_hadamard_8() -> np.ndarray:
    """Return orthonormal ``(8, 8)`` Walsh--Hadamard matrix ``H[oct, code]``."""
    h8 = np.empty((8, 8), dtype=np.float64)
    inv_sqrt8 = 1.0 / math.sqrt(8.0)
    for oct_id in range(8):
        for code in range(8):
            pop = bin(oct_id & code).count("1")
            h8[oct_id, code] = (-inv_sqrt8) if (pop & 1) else inv_sqrt8
    return h8


def _extract_mode_parities(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis,
) -> np.ndarray | None:
    """Return ``(n_modes,)`` 3-bit parity codes if *basis_obj* is full-parity."""
    if not isinstance(basis_obj, VectorLegendrePDEBasis):
        if not basis_obj.has_full_orthant_parity:
            return None
        return np.asarray(basis_obj.parities, dtype=np.int32)
    # VectorLegendrePDEBasis: each column belongs to a unique shifted-parity sector
    ids_arr = np.asarray(basis_obj.full_ids, dtype=np.int32)
    pars_scalar = (
        (ids_arr[:, 0] & 1) | ((ids_arr[:, 1] & 1) << 1) | ((ids_arr[:, 2] & 1) << 2)
    )
    nf = basis_obj.n_full_scalar
    q = basis_obj.q_mat
    best_rows = np.argmax(np.abs(q), axis=0)
    comps = best_rows // nf
    alpha_idx = best_rows % nf
    codes = pars_scalar[alpha_idx] ^ (1 << comps)
    return np.asarray(codes, dtype=np.int32)


def _build_pde_collocation(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis,
    pde_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return minimal-point well-conditioned face collocation ``(pts, V_pinv)``.

    Uses 8-octant Walsh--Hadamard block-diagonal SVD (~64x faster) whenever the
    basis has full 3-axis reflection parity (biharmonic, modified biharmonic,
    Navier elasticity), and thin QR + triangular solve for non-parity bases
    (rotated anisotropic diffusion, advection--diffusion), ensuring
    :math:`\\kappa_2(V) \\le 10^3`.
    """
    p = int(basis_obj.order)
    is_vec = isinstance(basis_obj, VectorLegendrePDEBasis)
    dc = 3 if is_vec else 1
    n_modes = basis_obj.n_modes
    n_scalar_2 = (p + 1) * (p + 1)
    m_out_base = max(math.ceil(math.sqrt(n_scalar_2 / 6.0)) + 1, 4)

    mode_parities = _extract_mode_parities(basis_obj)

    if mode_parities is not None:
        # Fast 8-octant Walsh-Hadamard block-diagonal collocation (even m_out/m_in)
        m_out_e = m_out_base + (m_out_base & 1)
        candidates_even: list[tuple[int, int]] = []
        if pde_order == 2:
            for bump in (0, 2, 4, 6):
                candidates_even.append((m_out_e + bump, 0))
            m_in_fb = max(m_out_e - 2, 4)
            m_in_fb += m_in_fb & 1
            candidates_even.append((m_out_e + 2, m_in_fb))
        else:
            n_scalar_in = max((p - 1) * (p - 1), 1)
            m_in_base = max(math.ceil(math.sqrt(n_scalar_in / 6.0)) + 1, 4)
            m_in_e = m_in_base + (m_in_base & 1)
            for bump in (0, 2, 4, 6):
                candidates_even.append((m_out_e + bump, m_in_e + bump))

        h8 = _walsh_hadamard_8()
        oct_signs = _octant_sign_table()
        sqrt8 = math.sqrt(8.0)
        sec_cols = [np.flatnonzero(mode_parities == c) for c in range(8)]

        for m_out, m_in in candidates_even:
            pts_pos = _gl_two_shell_pos_octant_nodes_3d(m_out, m_in)
            n_oct = pts_pos.shape[0]
            if n_oct * dc < max(int(c.size) for c in sec_cols):
                continue
            if is_vec:
                assert isinstance(basis_obj, VectorLegendrePDEBasis)
                b_pos = eval_navier_orthonormal_basis(basis_obj, pts_pos).reshape(
                    n_oct * 3, n_modes
                )
            else:
                from volumential.fmm.taylor_m2l.legendre_basis import (
                    LegendreBasisSpec,
                    eval_legendre_basis,
                )

                assert isinstance(basis_obj, LegendreBasisSpec)
                b_pos = eval_legendre_basis(basis_obj, pts_pos)

            ok = True
            s_max_global = 0.0
            s_min_global = float("inf")
            blk_pinvs: list[np.ndarray] = []
            for code in range(8):
                cols = sec_cols[code]
                if cols.size == 0:
                    blk_pinvs.append(np.zeros((0, n_oct * dc), dtype=np.float64))
                    continue
                v_blk = sqrt8 * b_pos[:, cols]
                u_b, s_b, vh_b = np.linalg.svd(v_blk, full_matrices=False)
                if s_b.size < cols.size or float(s_b[-1]) <= 0.0:
                    ok = False
                    break
                s_max_global = max(s_max_global, float(s_b[0]))
                s_min_global = min(s_min_global, float(s_b[-1]))
                blk_pinvs.append(
                    np.ascontiguousarray(
                        (vh_b.T / s_b[None, :]) @ u_b.T, dtype=np.float64
                    )
                )
            if ok and s_min_global >= 1e-3 * max(s_max_global, 1e-300):
                pts_all = np.ascontiguousarray(
                    (oct_signs[:, None, :] * pts_pos[None, :, :]).reshape(
                        8 * n_oct, 3
                    ),
                    dtype=np.float64,
                )
                v_pinv = np.zeros((n_modes, 8 * n_oct * dc), dtype=np.float64)
                if dc == 1:
                    for code in range(8):
                        cols = sec_cols[code]
                        if cols.size == 0:
                            continue
                        bp = blk_pinvs[code]  # (n_sec, n_oct)
                        v_pinv[cols, :] = (
                            h8[:, code][None, :, None] * bp[:, None, :]
                        ).reshape(cols.size, 8 * n_oct)
                else:
                    for code in range(8):
                        cols = sec_cols[code]
                        if cols.size == 0:
                            continue
                        bp = blk_pinvs[code].reshape(cols.size, n_oct, 3)
                        # Weight by H[oct, code] * oct_signs[oct, comp]
                        w_oc = h8[:, code][:, None] * oct_signs  # (8, 3)
                        v_pinv[cols, :] = (
                            w_oc[None, :, None, :] * bp[:, None, :, :]
                        ).reshape(cols.size, 8 * n_oct * 3)
                return pts_all, np.ascontiguousarray(v_pinv, dtype=np.float64)

    candidates: list[tuple[int, int]] = []
    if pde_order == 2:
        for bump in (0, 1, 2, 3, 4):
            candidates.append((m_out_base + bump, 0))
        candidates.append((m_out_base + 2, max(m_out_base - 2, 3)))
        candidates.append((m_out_base + 3, max(m_out_base - 1, 4)))
    else:
        n_scalar_in = max((p - 1) * (p - 1), 1)
        m_in_base = max(math.ceil(math.sqrt(n_scalar_in / 6.0)) + 1, 3)
        for bump in (0, 1, 2, 3, 4):
            candidates.append((m_out_base + bump, m_in_base + bump))

    for m_out, m_in in candidates:
        pts = _gl_two_shell_nodes_3d(m_out, m_in)
        if is_vec:
            assert isinstance(basis_obj, VectorLegendrePDEBasis)
            v_raw = eval_navier_orthonormal_basis(basis_obj, pts)
            v_mat = v_raw.reshape(-1, n_modes)
        else:
            from volumential.fmm.taylor_m2l.legendre_basis import (
                LegendreBasisSpec,
                eval_legendre_basis,
            )

            assert isinstance(basis_obj, LegendreBasisSpec)
            v_mat = eval_legendre_basis(basis_obj, pts)
        if v_mat.shape[0] < n_modes:
            continue
        q_m, r_m = np.linalg.qr(v_mat, mode="reduced")
        s_r = np.linalg.svd(r_m, compute_uv=False)
        if s_r.size == n_modes and float(s_r[-1]) >= 1e-3 * max(
            float(s_r[0]), 1e-300
        ):
            v_pinv = np.ascontiguousarray(
                solve_triangular(r_m, q_m.T, lower=False), dtype=np.float64
            )
            return pts, v_pinv

    # Guaranteed-orthonormal volume Gauss-Legendre fallback (only for extreme p)
    q = p + 1
    t_gl, w_gl = leggauss(q)
    u_1d = 0.5 * t_gl
    w_1d = 0.5 * w_gl
    gx, gy, gz = np.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
    wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
    pts = np.ascontiguousarray(
        np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), dtype=np.float64
    )
    w_all = (wx * wy * wz).ravel()
    if is_vec:
        assert isinstance(basis_obj, VectorLegendrePDEBasis)
        v_raw = eval_navier_orthonormal_basis(basis_obj, pts)
        v_mat = v_raw.reshape(-1, n_modes)
        w_rep = np.repeat(w_all, 3)
        v_pinv = np.ascontiguousarray(v_mat.T * w_rep[None, :], dtype=np.float64)
    else:
        from volumential.fmm.taylor_m2l.legendre_basis import (
            LegendreBasisSpec,
            eval_legendre_basis,
        )

        assert isinstance(basis_obj, LegendreBasisSpec)
        v_mat = eval_legendre_basis(basis_obj, pts)
        v_pinv = np.ascontiguousarray(v_mat.T * w_all[None, :], dtype=np.float64)
    return pts, v_pinv


# ---------------------------------------------------------------------------
# 4. Shared Exact 3D Uniform Octree & Interaction Lists
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LevelInteractionList:
    """Grouped List-2 far-field box pairs at one octree level."""

    level: int
    box_extent: float
    offsets: np.ndarray
    pair_tgts: tuple[np.ndarray, ...]
    pair_srcs: tuple[np.ndarray, ...]

    @property
    def n_offsets(self) -> int:
        """Number of unique integer displacement offsets at this level."""
        return int(self.offsets.shape[0])

    @property
    def n_pairs(self) -> int:
        """Total number of List-2 ``(target_box, source_box)`` pairs."""
        return int(sum(int(arr.size) for arr in self.pair_tgts))


@dataclass(frozen=True)
class UniformOctree3D:
    """Shared deterministic 3D uniform octree used identically by all solvers.

    Stores sorted point permutations into leaf buckets, per-level box centers,
    parent-to-child octant mappings, leaf List-1 near-field neighbor lists,
    and per-level List-2 far-field interaction lists grouped by integer
    displacement offset.
    """

    nlevels: int
    root_center: np.ndarray
    root_extent: float
    points_orig: np.ndarray
    points_sorted: np.ndarray
    perm: np.ndarray
    inv_perm: np.ndarray
    leaf_starts: np.ndarray
    leaf_ends: np.ndarray
    level_extents: tuple[float, ...]
    level_centers: tuple[np.ndarray, ...]
    level_list2: tuple[LevelInteractionList, ...]
    leaf_list1_neighbors: tuple[np.ndarray, ...]

    @property
    def n_points(self) -> int:
        """Total number of 3D points stored in the octree."""
        return int(self.points_orig.shape[0])

    @property
    def n_leaves(self) -> int:
        """Number of leaf boxes (:math:`8^{\\text{nlevels}}`)."""
        return 1 << (3 * self.nlevels)

    @property
    def leaf_extent(self) -> float:
        """Side length of every leaf box."""
        return self.level_extents[-1]


def _encode_grid_index(ix: int, iy: int, iz: int, n_side: int) -> int:
    """Map 3D integer grid coordinates ``(ix, iy, iz)`` to a linear box ID."""
    return (ix * n_side + iy) * n_side + iz


def _build_near_offsets_for_pde(pde: NonClassicalPDESpec) -> np.ndarray:
    """Return all integer displacements ``(dx, dy, dz)`` in the PDE near-field."""
    if pde.metric_inv is None:
        return np.array(
            [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=np.int32,
        )
    r_a = pde.box_circumradius_metric()
    # Conservative search box guaranteed to cover every non-well-separated offset
    eig_min_inv = float(np.min(np.linalg.eigvalsh(pde.metric_inv)))
    max_k = max(2, math.ceil(pde.mac_ratio * r_a / math.sqrt(eig_min_inv)) + 1)
    near: list[tuple[int, int, int]] = []
    for dx in range(-max_k, max_k + 1):
        for dy in range(-max_k, max_k + 1):
            for dz in range(-max_k, max_k + 1):
                off_d = np.array([dx, dy, dz], dtype=np.float64)
                if not pde.is_well_separated(off_d):
                    near.append((dx, dy, dz))
    return np.asarray(near, dtype=np.int32)


def build_uniform_octree_3d(
    points: np.ndarray,
    pde: NonClassicalPDESpec,
    *,
    nlevels: int,
    root_center: Sequence[float] | None = None,
    root_extent: float | None = None,
) -> UniformOctree3D:
    """Build a uniform 3D octree of depth *nlevels* with exact PDE List-1/List-2.

    Every solver (Direct Summation, :class:`ProxySurfaceKIFMM3D`, and
    :class:`OrthonormalPDEFMM3D`) consumes this exact object so that near-field
    and far-field partitions are strictly identical.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    nlev = int(nlevels)
    if nlev < 2:
        raise ValueError(f"nlevels must be >= 2 for FMM List-2, got {nlevels!r}")

    if root_center is None:
        lo = np.min(pts, axis=0)
        hi = np.max(pts, axis=0)
        rc = 0.5 * (lo + hi)
    else:
        rc = np.asarray(root_center, dtype=np.float64)
        if rc.shape != (3,):
            raise ValueError(f"root_center must have shape (3,), got {rc.shape}")
    if root_extent is None:
        span = float(np.max(np.abs(pts - rc[None, :]))) * 2.0
        re = max(span * (1.0 + 1e-6), 1e-12)
    else:
        re = float(root_extent)

    n_side_leaf = 1 << nlev
    h_leaf = re / float(n_side_leaf)
    origin = rc - 0.5 * re
    rel = (pts - origin[None, :]) / h_leaf
    ijk = np.clip(np.floor(rel).astype(np.int64), 0, n_side_leaf - 1)
    leaf_ids = (ijk[:, 0] * n_side_leaf + ijk[:, 1]) * n_side_leaf + ijk[:, 2]

    perm = np.argsort(leaf_ids, kind="stable").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(pts.shape[0], dtype=np.int64)
    pts_sorted = np.ascontiguousarray(pts[perm], dtype=np.float64)
    n_leaves = 1 << (3 * nlev)
    counts = np.bincount(leaf_ids, minlength=n_leaves)
    leaf_ends = np.cumsum(counts, dtype=np.int64)
    leaf_starts = leaf_ends - counts

    level_extents: list[float] = []
    level_centers: list[np.ndarray] = []
    for lev in range(nlev + 1):
        ns = 1 << lev
        h_l = re / float(ns)
        level_extents.append(h_l)
        c_1d = (
            origin[None, :]
            + (np.arange(ns, dtype=np.float64)[:, None] + 0.5) * h_l
        )
        gx, gy, gz = np.meshgrid(
            c_1d[:, 0], c_1d[:, 1], c_1d[:, 2], indexing="ij"
        )
        centers_l = np.ascontiguousarray(
            np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), dtype=np.float64
        )
        level_centers.append(centers_l)

    # Exact recursive near-field / List-2 definition:
    # Level 0: near(0) = {0}.
    # Level l >= 1: a pair (t, s) is in List-2(l) iff parent(s) is in
    # near(parent(t)) AND s is not in near(t) under the PDE admissibility check.
    near_offs = _build_near_offsets_for_pde(pde)
    near_set = {(int(d[0]), int(d[1]), int(d[2])) for d in near_offs}

    # Precompute level-by-level candidate List-2 offsets from parent's near-field:
    # parent_off in near_set => child_off = 2*parent_off + (c_t - c_s) with
    # c_t, c_s in {0, 1}^3. Generate exact per-level List-2 pairs directly.
    level_list2: list[LevelInteractionList] = []
    # Track exact near-neighbor coordinates per box at level l-1 (implicitly via
    # near_set clamped to grid bounds, which is exact for a uniform tree).
    for lev in range(nlev + 1):
        ns = 1 << lev
        h_l = level_extents[lev]
        if lev < 2:
            level_list2.append(
                LevelInteractionList(
                    level=lev,
                    box_extent=h_l,
                    offsets=np.zeros((0, 3), dtype=np.int32),
                    pair_tgts=(),
                    pair_srcs=(),
                )
            )
            continue

        # Collect (tgt, src) pairs grouped by integer offset (tx-sx, ty-sy, tz-sz)
        off_buckets: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
        # A box t=(tx,ty,tz) has parent pt=(tx//2, ty//2, tz//2).
        # Source s=(sx,sy,sz) has parent ps=(sx//2, sy//2, sz//2).
        # (t, s) in List-2 <=> (pt - ps) in near_set AND (t - s) not in near_set.
        # Enumerate all candidate child offsets d = t - s.
        cand_offs: set[tuple[int, int, int]] = set()
        for pdx, pdy, pdz in near_set:
            for rx in (-1, 0, 1):
                for ry in (-1, 0, 1):
                    for rz in (-1, 0, 1):
                        d_cand = (2 * pdx + rx, 2 * pdy + ry, 2 * pdz + rz)
                        if d_cand not in near_set:
                            cand_offs.add(d_cand)

        # Build vectorized pairs for each candidate offset
        tx_all = np.arange(ns, dtype=np.int32)
        gx, gy, gz = np.meshgrid(tx_all, tx_all, tx_all, indexing="ij")
        tx_f = gx.ravel()
        ty_f = gy.ravel()
        tz_f = gz.ravel()
        t_ids_all = (tx_f * ns + ty_f) * ns + tz_f
        ptx_f = tx_f >> 1
        pty_f = ty_f >> 1
        ptz_f = tz_f >> 1

        for dx, dy, dz in sorted(cand_offs):
            sx = tx_f - dx
            sy = ty_f - dy
            sz = tz_f - dz
            valid = (
                (sx >= 0)
                & (sx < ns)
                & (sy >= 0)
                & (sy < ns)
                & (sz >= 0)
                & (sz < ns)
            )
            if not np.any(valid):
                continue
            v_idx = np.flatnonzero(valid)
            psx = sx[v_idx] >> 1
            psy = sy[v_idx] >> 1
            psz = sz[v_idx] >> 1
            pdx = ptx_f[v_idx] - psx
            pdy = pty_f[v_idx] - psy
            pdz = ptz_f[v_idx] - psz
            if pde.metric_inv is None:
                p_near = (
                    (np.abs(pdx) <= 1) & (np.abs(pdy) <= 1) & (np.abs(pdz) <= 1)
                )
            else:
                p_offs = np.column_stack([pdx, pdy, pdz]).astype(np.float64)
                p_linf = np.max(np.abs(p_offs), axis=1)
                p_da = np.sqrt(
                    np.einsum("ni,ij,nj->n", p_offs, pde.metric_inv, p_offs)
                )
                thresh = pde.mac_ratio * pde.box_circumradius_metric() - 1e-12
                p_near = (p_linf < 2.0) | (p_da < thresh)
            if not np.any(p_near):
                continue
            sel = v_idx[p_near]
            s_ids = (sx[sel] * ns + sy[sel]) * ns + sz[sel]
            off_buckets[(dx, dy, dz)] = (
                t_ids_all[sel].astype(np.int32).tolist(),
                s_ids.astype(np.int32).tolist(),
            )

        sorted_offs = sorted(off_buckets)
        offs_arr = (
            np.asarray(sorted_offs, dtype=np.int32)
            if sorted_offs
            else np.zeros((0, 3), dtype=np.int32)
        )
        p_tgts = tuple(
            np.asarray(off_buckets[k][0], dtype=np.int32) for k in sorted_offs
        )
        p_srcs = tuple(
            np.asarray(off_buckets[k][1], dtype=np.int32) for k in sorted_offs
        )
        level_list2.append(
            LevelInteractionList(
                level=lev,
                box_extent=h_l,
                offsets=offs_arr,
                pair_tgts=p_tgts,
                pair_srcs=p_srcs,
            )
        )

    # Exact leaf List-1 neighbor lists
    ns_leaf = 1 << nlev
    leaf_list1: list[np.ndarray] = []
    for tx in range(ns_leaf):
        for ty in range(ns_leaf):
            for tz in range(ns_leaf):
                nbrs: list[int] = []
                for dx, dy, dz in near_offs:
                    sx = tx - int(dx)
                    sy = ty - int(dy)
                    sz = tz - int(dz)
                    if 0 <= sx < ns_leaf and 0 <= sy < ns_leaf and 0 <= sz < ns_leaf:
                        nbrs.append(_encode_grid_index(sx, sy, sz, ns_leaf))
                leaf_list1.append(np.asarray(nbrs, dtype=np.int32))

    return UniformOctree3D(
        nlevels=nlev,
        root_center=rc,
        root_extent=re,
        points_orig=pts,
        points_sorted=pts_sorted,
        perm=perm,
        inv_perm=inv_perm,
        leaf_starts=leaf_starts,
        leaf_ends=leaf_ends,
        level_extents=tuple(level_extents),
        level_centers=tuple(level_centers),
        level_list2=tuple(level_list2),
        leaf_list1_neighbors=tuple(leaf_list1),
    )


def _evaluate_list1_near_field(
    tree: UniformOctree3D,
    pde: NonClassicalPDESpec,
    charges_sorted: np.ndarray,
    *,
    exclude_self: bool = True,
) -> np.ndarray:
    """Evaluate exact leaf List-1 near-field interactions on *tree*.

    Shared identically by :class:`ProxySurfaceKIFMM3D` and
    :class:`OrthonormalPDEFMM3D` so that near-field timing and accuracy are
    100% apples-to-apples.
    """
    n_pts = tree.n_points
    dc = pde.n_components
    pot_sorted = (
        np.zeros((n_pts, dc), dtype=np.float64)
        if dc > 1
        else np.zeros(n_pts, dtype=np.float64)
    )
    pts_s = tree.points_sorted
    starts = tree.leaf_starts
    ends = tree.leaf_ends

    for t_box in range(tree.n_leaves):
        ts = int(starts[t_box])
        te = int(ends[t_box])
        if ts == te:
            continue
        t_pts = pts_s[ts:te]
        nbrs = tree.leaf_list1_neighbors[t_box]
        # Gather all near-field source slices once per target leaf for fast BLAS
        src_idx_chunks: list[np.ndarray] = []
        for s_box in nbrs:
            ss = int(starts[int(s_box)])
            se = int(ends[int(s_box)])
            if ss < se:
                src_idx_chunks.append(np.arange(ss, se, dtype=np.int64))
        if not src_idx_chunks:
            continue
        src_idx = np.concatenate(src_idx_chunks)
        s_pts = pts_s[src_idx]
        s_chg = charges_sorted[src_idx]
        disp = t_pts[:, None, :] - s_pts[None, :, :]  # (nt, ns, 3)

        if exclude_self:
            # Zero out self-interaction (same sorted index) before kernel eval
            t_global = np.arange(ts, te, dtype=np.int64)[:, None]
            self_mask = t_global == src_idx[None, :]
            if np.any(self_mask):
                disp = disp.copy()
                disp[self_mask, :] = 1.0  # safe dummy nonzero displacement
            g_mat = pde.kernel_eval(disp)
            if np.any(self_mask):
                if dc == 1:
                    g_mat[self_mask] = 0.0
                else:
                    g_mat[self_mask, :, :] = 0.0
        else:
            g_mat = pde.kernel_eval(disp)

        if dc == 1:
            pot_sorted[ts:te] = g_mat @ s_chg
        else:
            # g_mat: (nt, ns, 3, 3), s_chg: (ns, 3) -> (nt, 3)
            nt = te - ts
            ns_loc = src_idx.size
            pot_sorted[ts:te] = (
                g_mat.transpose(0, 2, 1, 3).reshape(nt * dc, ns_loc * dc)
                @ s_chg.reshape(ns_loc * dc)
            ).reshape(nt, dc)

    return pot_sorted


# ---------------------------------------------------------------------------
# 5. Baseline A — Exact Direct Summation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectEvalResult:
    """Result and timing metadata for exact :math:`O(N^2)` direct summation."""

    potential: np.ndarray
    target_indices: np.ndarray
    elapsed_s: float
    estimated_full_n_s: float


def direct_evaluate_3d(
    points: np.ndarray,
    charges: np.ndarray,
    pde: NonClassicalPDESpec,
    *,
    target_indices: np.ndarray | None = None,
    exclude_self: bool = True,
    chunk_size: int = 256,
) -> DirectEvalResult:
    """Evaluate exact :math:`O(N^2)` free-space potential for *pde*.

    When *target_indices* is provided, evaluates the exact sum over all
    :math:`N` sources at the specified target subset and reports both the
    measured subset wall time and the scaled full-:math:`N` wall-time estimate.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    chg = np.ascontiguousarray(charges, dtype=np.float64)
    n_src = pts.shape[0]
    dc = pde.n_components
    if target_indices is None:
        t_idx = np.arange(n_src, dtype=np.int64)
    else:
        t_idx = np.ascontiguousarray(target_indices, dtype=np.int64).ravel()
    n_tgt = int(t_idx.size)
    out = (
        np.zeros((n_tgt, dc), dtype=np.float64)
        if dc > 1
        else np.zeros(n_tgt, dtype=np.float64)
    )

    t0 = time.perf_counter()
    for i0 in range(0, n_tgt, int(chunk_size)):
        i1 = min(n_tgt, i0 + int(chunk_size))
        t_sub = t_idx[i0:i1]
        t_pts = pts[t_sub]
        disp = t_pts[:, None, :] - pts[None, :, :]
        if exclude_self:
            self_mask = t_sub[:, None] == np.arange(n_src, dtype=np.int64)[None, :]
            if np.any(self_mask):
                disp[self_mask, :] = 1.0
            g_blk = pde.kernel_eval(disp)
            if np.any(self_mask):
                if dc == 1:
                    g_blk[self_mask] = 0.0
                else:
                    g_blk[self_mask, :, :] = 0.0
        else:
            g_blk = pde.kernel_eval(disp)

        if dc == 1:
            out[i0:i1] = g_blk @ chg
        else:
            nt = i1 - i0
            out[i0:i1] = (
                g_blk.transpose(0, 2, 1, 3).reshape(nt * dc, n_src * dc)
                @ chg.reshape(n_src * dc)
            ).reshape(nt, dc)

    elapsed = time.perf_counter() - t0
    est_full = elapsed * (float(n_src) / max(float(n_tgt), 1.0))
    return DirectEvalResult(
        potential=out,
        target_indices=t_idx,
        elapsed_s=elapsed,
        estimated_full_n_s=est_full,
    )


# ---------------------------------------------------------------------------
# 6. Shared Result Container for FMM Solvers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NonClassicalFMMResult:
    """End-to-end potential and full cost/accuracy breakdown for a 3D FMM solve."""

    method: str
    pde_name: str
    potential: np.ndarray
    setup_s: float
    near_s: float
    far_s: float
    total_s: float
    n_basis: int
    m2l_flops: int
    order: int
    n_points: int
    nlevels: int
    extra: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# 7. Baseline B — Proxy-Surface Kernel-Independent FMM (Ying--Biros--Zorin)
# ---------------------------------------------------------------------------


def kifmm_cube_surface_points(p_ki: int, half_side: float) -> np.ndarray:
    """Return Ying--Biros--Zorin cube proxy-surface nodes of half-side *half_side*.

    Places an equispaced :math:`p_{\\text{ki}} \\times p_{\\text{ki}}` grid on
    each of the 6 cube faces without duplicating edges or vertices, yielding
    exactly :math:`6(p_{\\text{ki}} - 1)^2 + 2` nodes.
    """
    p = int(p_ki)
    if p < 2:
        raise ValueError(f"p_ki must be >= 2, got {p_ki!r}")
    t = np.linspace(-1.0, 1.0, p)
    pts: list[tuple[float, float, float]] = []
    seen: set[tuple[int, int, int]] = set()
    for ax in range(3):
        for s_idx in (0, p - 1):
            for i in range(p):
                for j in range(p):
                    ijk = [0, 0, 0]
                    ijk[ax] = s_idx
                    other = [a for a in range(3) if a != ax]
                    ijk[other[0]] = i
                    ijk[other[1]] = j
                    key = (ijk[0], ijk[1], ijk[2])
                    if key not in seen:
                        seen.add(key)
                        pts.append(
                            (
                                float(t[key[0]]),
                                float(t[key[1]]),
                                float(t[key[2]]),
                            )
                        )
    arr = np.asarray(pts, dtype=np.float64) * float(half_side)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _kifmm_shell_nodes(
    p_ki: int,
    pde_order: int,
    *,
    two_shell_for_order4: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-box ``(equiv_nodes, check_nodes)`` for KIFMM."""
    if pde_order == 4 and two_shell_for_order4:
        p2 = max(3, int(p_ki) - 2)
        y_eq = np.vstack(
            [
                kifmm_cube_surface_points(p_ki, 0.5 * 1.05),
                kifmm_cube_surface_points(p2, 0.5 * 1.25),
            ]
        )
        y_chk = np.vstack(
            [
                kifmm_cube_surface_points(p_ki, 0.5 * 2.95),
                kifmm_cube_surface_points(p2, 0.5 * 2.70),
            ]
        )
        return np.ascontiguousarray(y_eq), np.ascontiguousarray(y_chk)
    return (
        kifmm_cube_surface_points(p_ki, 0.5 * 1.05),
        kifmm_cube_surface_points(p_ki, 0.5 * 2.95),
    )


def _eval_kernel_block_matrix(
    pde: NonClassicalPDESpec,
    tgt_pts: np.ndarray,
    src_pts: np.ndarray,
) -> np.ndarray:
    """Evaluate kernel matrix ``(n_tgt * dc, n_src * dc)`` between point sets."""
    disp = tgt_pts[:, None, :] - src_pts[None, :, :]
    g_raw = pde.kernel_eval(disp)
    dc = pde.n_components
    if dc == 1:
        return np.ascontiguousarray(g_raw, dtype=np.float64)
    nt = tgt_pts.shape[0]
    ns = src_pts.shape[0]
    return np.ascontiguousarray(
        g_raw.transpose(0, 2, 1, 3).reshape(nt * dc, ns * dc), dtype=np.float64
    )


def _factor_tikhonov_svd(
    mat: np.ndarray,
    reg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return factored SVD Tikhonov pseudoinverse ``(U, s_filt, Vh)``."""
    u_m, s_m, vh_m = np.linalg.svd(mat, full_matrices=False)
    s0 = float(s_m[0]) if s_m.size else 1.0
    lam = float(reg) * max(s0, 1e-300)
    s_filt = s_m / (s_m * s_m + lam * lam)
    return (
        np.ascontiguousarray(u_m, dtype=np.float64),
        np.ascontiguousarray(s_filt, dtype=np.float64),
        np.ascontiguousarray(vh_m, dtype=np.float64),
    )


def _apply_factored_svd_rows(
    u_m: np.ndarray,
    s_filt: np.ndarray,
    vh_m: np.ndarray,
    rhs_rows: np.ndarray,
) -> np.ndarray:
    """Apply ``K^+`` to each row of ``rhs_rows (B, n_chk) -> (B, n_eq)`` stably."""
    # (K^+ @ x)^T = ((x^T @ U) * s_filt) @ Vh
    return ((rhs_rows @ u_m) * s_filt[None, :]) @ vh_m


def select_kifmm_order(pde: NonClassicalPDESpec, tol: float) -> int:
    """Return calibrated KIFMM surface order :math:`p_{\\text{ki}}` for *tol*."""
    t = float(tol)
    if pde.name == "advection_diffusion_3d":
        if t >= 1e-6:
            return 7
        if t >= 1e-9:
            return 10
        return 13
    if pde.name == "anisotropic_diffusion_3d":
        if t >= 1e-6:
            return 7
        if t >= 1e-9:
            return 10
        return 13
    if pde.pde_order == 4:
        if t >= 1e-6:
            return 6
        if t >= 1e-9:
            return 10
        return 13
    if pde.n_components == 3:
        if t >= 1e-6:
            return 8
        if t >= 1e-9:
            return 10
        return 13
    if t >= 1e-6:
        return 6
    if t >= 1e-9:
        return 9
    return 12


@dataclass
class _KIFMMLevelOps:
    """Precomputed factored KIFMM operators for one tree level."""

    box_extent: float
    uc_u: np.ndarray
    uc_filt: np.ndarray
    uc_vh: np.ndarray
    dc_u: np.ndarray
    dc_filt: np.ndarray
    dc_vh: np.ndarray
    m2m_check_mats: tuple[np.ndarray, ...] | None
    l2l_check_mats: tuple[np.ndarray, ...] | None
    m2l_mats: dict[tuple[int, int, int], np.ndarray]


class ProxySurfaceKIFMM3D:
    """Proxy-surface Kernel-Independent FMM (Ying--Biros--Zorin) on a 3D octree.

    Uses factored-SVD Tikhonov regularization for machine-stable convergence up
    to ``1e-12``, two concentric shells automatically for 4th-order PDEs,
    offset-batched BLAS GEMM M2L translations, and the exact same
    :class:`UniformOctree3D` and near-field List-1 evaluator as
    :class:`OrthonormalPDEFMM3D`.
    """

    def __init__(
        self,
        tree: UniformOctree3D,
        pde: NonClassicalPDESpec,
        *,
        p_ki: int | None = None,
        tol: float = 1e-9,
        reg: float = 1e-14,
        two_shell_for_order4: bool = True,
    ) -> None:
        """Precompute KIFMM proxy-surface operators for *tree* and *pde*."""
        t0 = time.perf_counter()
        self.tree = tree
        self.pde = pde
        self.tol = float(tol)
        self.p_ki = select_kifmm_order(pde, self.tol) if p_ki is None else int(p_ki)
        self.reg = float(reg)
        self.two_shell_for_order4 = bool(two_shell_for_order4)

        self.y_eq_unit, self.y_chk_unit = _kifmm_shell_nodes(
            self.p_ki,
            pde.pde_order,
            two_shell_for_order4=self.two_shell_for_order4,
        )
        self.n_surf_pts = int(self.y_eq_unit.shape[0])
        self.n_basis = self.n_surf_pts * pde.n_components

        # Precompute unit-box (or per-level) operators
        self._unit_uc: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._unit_dc: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._unit_m2m_chk: tuple[np.ndarray, ...] | None = None
        self._unit_l2l_chk: tuple[np.ndarray, ...] | None = None
        self._unit_m2l: dict[tuple[int, int, int], np.ndarray] = {}
        self._level_ops: dict[int, _KIFMMLevelOps] = {}

        if pde.is_homogeneous:
            self._build_homogeneous_ops()
        else:
            self._build_inhomogeneous_ops()

        self.setup_s = time.perf_counter() - t0

    def _child_shift_vec(self, oct_id: int) -> np.ndarray:
        """Return dimensionless center offset of child *oct_id* inside its parent."""
        return np.array(
            [
                0.25 if ((oct_id >> 2) & 1) else -0.25,
                0.25 if ((oct_id >> 1) & 1) else -0.25,
                0.25 if (oct_id & 1) else -0.25,
            ],
            dtype=np.float64,
        )

    def _build_homogeneous_ops(self) -> None:
        """Build unit-box KIFMM operators once and reuse across all levels."""
        pde = self.pde
        ye = self.y_eq_unit
        yc = self.y_chk_unit
        k_uc = _eval_kernel_block_matrix(pde, yc, ye)
        k_dc = _eval_kernel_block_matrix(pde, ye, yc)
        self._unit_uc = _factor_tikhonov_svd(k_uc, self.reg)
        self._unit_dc = _factor_tikhonov_svd(k_dc, self.reg)

        m2m_list: list[np.ndarray] = []
        l2l_list: list[np.ndarray] = []
        for oct_id in range(8):
            c_sh = self._child_shift_vec(oct_id)
            child_ye = c_sh[None, :] + 0.5 * ye
            child_xchk = c_sh[None, :] + 0.5 * ye
            m2m_list.append(_eval_kernel_block_matrix(pde, yc, child_ye))
            l2l_list.append(_eval_kernel_block_matrix(pde, child_xchk, yc))
        self._unit_m2m_chk = tuple(m2m_list)
        self._unit_l2l_chk = tuple(l2l_list)

        # Collect every unique List-2 offset across all levels
        all_offs: set[tuple[int, int, int]] = set()
        for l2 in self.tree.level_list2:
            for row in l2.offsets:
                all_offs.add((int(row[0]), int(row[1]), int(row[2])))
        for off in sorted(all_offs):
            neg = (-off[0], -off[1], -off[2])
            if pde.is_self_adjoint and neg in self._unit_m2l:
                self._unit_m2l[off] = np.ascontiguousarray(
                    self._unit_m2l[neg].T, dtype=np.float64
                )
                continue
            off_v = np.asarray(off, dtype=np.float64)
            self._unit_m2l[off] = _eval_kernel_block_matrix(
                pde, off_v[None, :] + ye, ye
            )

    def _build_inhomogeneous_ops(self) -> None:
        """Build level-specific KIFMM operators for inhomogeneous PDEs."""
        pde = self.pde
        ye = self.y_eq_unit
        yc = self.y_chk_unit
        for lev in range(1, self.tree.nlevels + 1):
            h_l = self.tree.level_extents[lev]
            ye_l = h_l * ye
            yc_l = h_l * yc
            uc = _factor_tikhonov_svd(
                _eval_kernel_block_matrix(pde, yc_l, ye_l), self.reg
            )
            dc = _factor_tikhonov_svd(
                _eval_kernel_block_matrix(pde, ye_l, yc_l), self.reg
            )
            m2m_c: tuple[np.ndarray, ...] | None = None
            l2l_c: tuple[np.ndarray, ...] | None = None
            if lev < self.tree.nlevels:
                m2m_list: list[np.ndarray] = []
                l2l_list: list[np.ndarray] = []
                for oct_id in range(8):
                    c_sh = h_l * self._child_shift_vec(oct_id)
                    child_ye = c_sh[None, :] + (0.5 * h_l) * ye
                    m2m_list.append(_eval_kernel_block_matrix(pde, yc_l, child_ye))
                    l2l_list.append(_eval_kernel_block_matrix(pde, child_ye, yc_l))
                m2m_c = tuple(m2m_list)
                l2l_c = tuple(l2l_list)

            m2l_d: dict[tuple[int, int, int], np.ndarray] = {}
            l2 = self.tree.level_list2[lev]
            for row in l2.offsets:
                off = (int(row[0]), int(row[1]), int(row[2]))
                neg = (-off[0], -off[1], -off[2])
                if pde.is_self_adjoint and neg in m2l_d:
                    m2l_d[off] = np.ascontiguousarray(
                        m2l_d[neg].T, dtype=np.float64
                    )
                    continue
                off_v = h_l * np.asarray(off, dtype=np.float64)
                m2l_d[off] = _eval_kernel_block_matrix(
                    pde, off_v[None, :] + ye_l, ye_l
                )
            self._level_ops[lev] = _KIFMMLevelOps(
                box_extent=h_l,
                uc_u=uc[0],
                uc_filt=uc[1],
                uc_vh=uc[2],
                dc_u=dc[0],
                dc_filt=dc[1],
                dc_vh=dc[2],
                m2m_check_mats=m2m_c,
                l2l_check_mats=l2l_c,
                m2l_mats=m2l_d,
            )

    def _get_svd_uc(
        self, lev: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(U, s_filt, Vh, inv_scale)`` for upward solve at *lev*."""
        if self.pde.is_homogeneous:
            assert self._unit_uc is not None
            h_l = self.tree.level_extents[lev]
            inv_scale = h_l ** (-self.pde.homogeneity_power)
            return self._unit_uc[0], self._unit_uc[1], self._unit_uc[2], inv_scale
        op = self._level_ops[lev]
        return op.uc_u, op.uc_filt, op.uc_vh, 1.0

    def _get_svd_dc(
        self, lev: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Return ``(U, s_filt, Vh, inv_scale)`` for downward solve at *lev*."""
        if self.pde.is_homogeneous:
            assert self._unit_dc is not None
            h_l = self.tree.level_extents[lev]
            inv_scale = h_l ** (-self.pde.homogeneity_power)
            return self._unit_dc[0], self._unit_dc[1], self._unit_dc[2], inv_scale
        op = self._level_ops[lev]
        return op.dc_u, op.dc_filt, op.dc_vh, 1.0

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        exclude_self: bool = True,
        include_near_field: bool = True,
    ) -> NonClassicalFMMResult:
        """Evaluate the 3D potential via Proxy-Surface KIFMM with exact breakdown."""
        tree = self.tree
        pde = self.pde
        dc = pde.n_components
        chg = np.ascontiguousarray(charges, dtype=np.float64)
        chg_sorted = chg[tree.perm]
        n_b = self.n_basis
        nlev = tree.nlevels

        # 1. Near-field List-1
        t_near0 = time.perf_counter()
        if include_near_field:
            pot_sorted = _evaluate_list1_near_field(
                tree, pde, chg_sorted, exclude_self=exclude_self
            )
        else:
            pot_sorted = (
                np.zeros((tree.n_points, dc), dtype=np.float64)
                if dc > 1
                else np.zeros(tree.n_points, dtype=np.float64)
            )
        near_s = time.perf_counter() - t_near0

        # 2. Far-field KIFMM: P2M -> M2M -> M2L -> L2L -> L2P
        t_far0 = time.perf_counter()
        mults: dict[int, np.ndarray] = {}

        # P2M at leaf level
        n_leaves = tree.n_leaves
        h_leaf = tree.leaf_extent
        leaf_centers = tree.level_centers[nlev]
        chk_rhs = np.zeros((n_leaves, n_b), dtype=np.float64)
        yc_leaf = h_leaf * self.y_chk_unit
        starts = tree.leaf_starts
        ends = tree.leaf_ends
        pts_s = tree.points_sorted
        for b in range(n_leaves):
            s0 = int(starts[b])
            s1 = int(ends[b])
            if s0 == s1:
                continue
            rel_pts = pts_s[s0:s1] - leaf_centers[b][None, :]
            g_p2c = _eval_kernel_block_matrix(pde, yc_leaf, rel_pts)
            chk_rhs[b] = g_p2c @ chg_sorted[s0:s1].reshape(-1)
        uu, fu, vhu, inv_sc = self._get_svd_uc(nlev)
        mults[nlev] = _apply_factored_svd_rows(uu, fu, vhu, chk_rhs * inv_sc)

        # Upward M2M pass (lev = nlev-1 down to 2)
        for lev in range(nlev - 1, 1, -1):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            n_par = ns_p**3
            par_chk = np.zeros((n_par, n_b), dtype=np.float64)
            m_child = mults[lev + 1].reshape(ns_c, ns_c, ns_c, n_b)
            if pde.is_homogeneous:
                assert self._unit_m2m_chk is not None
                # Ratio of parent box_extent to unit box cancels inv_sc!
                h_scale = 1.0
                m2m_mats = self._unit_m2m_chk
            else:
                op_p = self._level_ops[lev]
                assert op_p.m2m_check_mats is not None
                h_scale = 1.0
                m2m_mats = op_p.m2m_check_mats
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                sub_m = m_child[ox::2, oy::2, oz::2, :].reshape(n_par, n_b)
                par_chk += (sub_m @ m2m_mats[oct_id].T) * h_scale
            uu_p, fu_p, vhu_p, inv_sc_p = self._get_svd_uc(lev)
            # For homogeneous kernels, G(h_p*yc, h_p*child_ye) = h_p^a * G_unit
            # and K_uc(h_p)^+ = h_p^{-a} * K_uc_unit^+, so h_p^a cancels.
            mult_scale = 1.0 if pde.is_homogeneous else inv_sc_p
            mults[lev] = _apply_factored_svd_rows(
                uu_p, fu_p, vhu_p, par_chk * mult_scale
            )

        # M2L pass across levels 2..nlev (accumulate on check surface, solve once)
        locals_eq: dict[int, np.ndarray] = {}
        m2l_flops = 0
        for lev in range(2, nlev + 1):
            n_box = 1 << (3 * lev)
            l2 = tree.level_list2[lev]
            chk_loc = np.zeros((n_box, n_b), dtype=np.float64)
            m_lev = mults[lev]
            if pde.is_homogeneous:
                m2l_dict = self._unit_m2l
                h_l = tree.level_extents[lev]
                # G(h*d + h*ye, h*ye) = h^a * G_unit and K_dc(h)^+ = h^{-a} K_dc^+,
                # so the h^a factors cancel identically in M2L.
                m2l_scale = 1.0
                _ = h_l
            else:
                m2l_dict = self._level_ops[lev].m2l_mats
                m2l_scale = 1.0
            for idx_o in range(l2.n_offsets):
                off_t = (
                    int(l2.offsets[idx_o, 0]),
                    int(l2.offsets[idx_o, 1]),
                    int(l2.offsets[idx_o, 2]),
                )
                tgts = l2.pair_tgts[idx_o]
                srcs = l2.pair_srcs[idx_o]
                g_off = m2l_dict[off_t]
                # Batched BLAS DGEMM for all pairs sharing this List-2 offset
                contrib = (m_lev[srcs] @ g_off.T) * m2l_scale
                np.add.at(chk_loc, tgts, contrib)
                m2l_flops += 2 * int(tgts.size) * n_b * n_b
            ud, fd, vhd, _ = self._get_svd_dc(lev)
            locals_eq[lev] = _apply_factored_svd_rows(ud, fd, vhd, chk_loc)
            # Include the per-box factored-SVD check-to-equivalent cost in M2L FLOPs
            m2l_flops += 4 * n_box * n_b * n_b

        # Downward L2L pass (lev = 2 up to nlev-1)
        for lev in range(2, nlev):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            n_par = ns_p**3
            loc_p = locals_eq[lev]
            loc_c_view = locals_eq[lev + 1].reshape(ns_c, ns_c, ns_c, n_b)
            ud_c, fd_c, vhd_c, _ = self._get_svd_dc(lev + 1)
            if pde.is_homogeneous:
                assert self._unit_l2l_chk is not None
                l2l_mats = self._unit_l2l_chk
                # G(h_p*child_xchk, h_p*yc) = h_p^a * G_unit and
                # K_dc(h_p/2)^+ = (h_p/2)^{-a} * K_dc_unit^+ => net 2^a.
                l2l_scale = 2.0 ** pde.homogeneity_power
            else:
                op_p = self._level_ops[lev]
                assert op_p.l2l_check_mats is not None
                l2l_mats = op_p.l2l_check_mats
                l2l_scale = 1.0
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                chk_c = (loc_p @ l2l_mats[oct_id].T) * l2l_scale
                add_eq = _apply_factored_svd_rows(ud_c, fd_c, vhd_c, chk_c)
                loc_c_view[ox::2, oy::2, oz::2, :] += add_eq.reshape(
                    ns_p, ns_p, ns_p, n_b
                )

        # L2P at leaf level
        loc_leaf = locals_eq[nlev]
        x_eq_leaf = h_leaf * self.y_chk_unit
        for b in range(n_leaves):
            s0 = int(starts[b])
            s1 = int(ends[b])
            if s0 == s1:
                continue
            rel_pts = pts_s[s0:s1] - leaf_centers[b][None, :]
            g_l2p = _eval_kernel_block_matrix(pde, rel_pts, x_eq_leaf)
            val = g_l2p @ loc_leaf[b]
            if dc == 1:
                pot_sorted[s0:s1] += val
            else:
                pot_sorted[s0:s1] += val.reshape(s1 - s0, dc)

        far_s = time.perf_counter() - t_far0
        pot_orig = np.ascontiguousarray(pot_sorted[tree.inv_perm], dtype=np.float64)
        return NonClassicalFMMResult(
            method="kifmm",
            pde_name=pde.name,
            potential=pot_orig,
            setup_s=self.setup_s,
            near_s=near_s,
            far_s=far_s,
            total_s=self.setup_s + near_s + far_s,
            n_basis=self.n_basis,
            m2l_flops=m2l_flops,
            order=self.p_ki,
            n_points=tree.n_points,
            nlevels=tree.nlevels,
            extra={
                "baseline_kind": "internal_ybz_kifmm",
                "p_ki": self.p_ki,
                "n_surf_pts": self.n_surf_pts,
                "two_shell": bool(pde.pde_order == 4 and self.two_shell_for_order4),
                "reg": self.reg,
            },
        )


# ---------------------------------------------------------------------------
# 8. Our Method — Unified PDE-Conforming Orthonormal-Basis FMM
# ---------------------------------------------------------------------------

#: The six elements of the symmetric group :math:`S_3`.
_S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 0, 2),
    (0, 2, 1),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
)

#: Canonical :math:`B_3` maps sending the closed ``+z`` cone to each of 6 cones.
_CONE_B3_MAPS: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((0, 1, 2), (1, 1, 1)),    # cid=0: +z
    ((0, 1, 2), (1, 1, -1)),   # cid=1: -z
    ((0, 2, 1), (1, 1, 1)),    # cid=2: +y
    ((0, 2, 1), (1, -1, 1)),   # cid=3: -y
    ((2, 1, 0), (1, 1, 1)),    # cid=4: +x
    ((2, 1, 0), (-1, 1, 1)),   # cid=5: -x
)


def b3_canonical_orbit(
    offset: tuple[int, int, int],
) -> tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]:
    """Map an integer 3D offset to its canonical :math:`B_3` octahedral orbit.

    Returns ``(canon, perm, signs)`` where ``0 <= canon[0] <= canon[1] <=
    canon[2]``, ``perm`` is a permutation in :math:`S_3`, and ``signs`` is a
    triple in :math:`\\{-1, +1\\}^3` such that
    ``offset[i] == signs[i] * canon[perm[i]]`` for ``i in (0, 1, 2)``.

    Under this action, all 316 standard 3D List-2 offsets collapse to exactly
    16 canonical orbits.
    """
    dx, dy, dz = int(offset[0]), int(offset[1]), int(offset[2])
    abs_v = (abs(dx), abs(dy), abs(dz))
    order = sorted((0, 1, 2), key=lambda i: (abs_v[i], i))
    canon = (abs_v[order[0]], abs_v[order[1]], abs_v[order[2]])
    perm_list = [0, 0, 0]
    for k, ax in enumerate(order):
        perm_list[ax] = k
    perm = (perm_list[0], perm_list[1], perm_list[2])
    signs = (
        1 if dx >= 0 else -1,
        1 if dy >= 0 else -1,
        1 if dz >= 0 else -1,
    )
    return canon, perm, signs


def _classify_cone_3d(off: tuple[int, int, int]) -> int:
    """Classify a 3D List-2 integer offset into one of 6 half-space cones."""
    dx, dy, dz = off
    adx, ady, adz = abs(dx), abs(dy), abs(dz)
    if adz >= ady and adz >= adx:
        return 0 if dz > 0 else 1
    if ady >= adx:
        return 2 if dy > 0 else 3
    return 4 if dx > 0 else 5


def _cone_pullback_to_plus_z(
    off: tuple[int, int, int], cid: int
) -> tuple[int, int, int]:
    """Pull an offset in cone *cid* back into the closed ``+z`` cone."""
    perm, signs = _CONE_B3_MAPS[cid]
    # All 6 cone permutations are involutions: (R_g^T d)_k = s_p * d_p.
    return (
        signs[perm[0]] * off[perm[0]],
        signs[perm[1]] * off[perm[1]],
        signs[perm[2]] * off[perm[2]],
    )


class _B3BasisRep:
    """Exact orthogonal :math:`B_3` representation on a parity-blocked basis.

    Exploits the fact that all 8 coordinate sign reflections act as exact
    :math:`\\pm 1` diagonal matrices on the 8 parity sectors, while the 6
    axis permutations in :math:`S_3` act as 8-block-sparse orthogonal matrices
    permuting parity sectors.
    """

    def __init__(
        self, basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis
    ) -> None:
        """Build the 8-block-sparse :math:`B_3` representation for *basis_obj*."""
        self.basis_obj = basis_obj
        self.n_modes = basis_obj.n_modes
        parities = _extract_mode_parities(basis_obj)
        if parities is None:
            raise ValueError(
                "B3 basis representation requires full 3-axis reflection parity"
            )
        self.mode_parities = parities
        self.sec_cols: tuple[np.ndarray, ...] = tuple(
            np.flatnonzero(parities == c) for c in range(8)
        )
        self._sign_diags: dict[tuple[int, int, int], np.ndarray] = {}
        self._perm_blocks: dict[
            tuple[int, int, int], tuple[tuple[int, np.ndarray], ...]
        ] = {}
        self._build_all_s3_blocks()

    def _build_all_s3_blocks(self) -> None:
        """Precompute 8-block-sparse orthogonal permutation blocks for all S3."""
        bas = self.basis_obj
        is_vec = isinstance(bas, VectorLegendrePDEBasis)
        full_ids = tuple((int(a), int(b), int(g)) for a, b, g in bas.full_ids)
        full_idx = {tup: i for i, tup in enumerate(full_ids)}
        ids_arr = np.asarray(full_ids, dtype=np.int32)
        nf = len(full_ids)
        pars_scalar = (
            (ids_arr[:, 0] & 1)
            | ((ids_arr[:, 1] & 1) << 1)
            | ((ids_arr[:, 2] & 1) << 2)
        )
        scalar_rows = [np.flatnonzero(pars_scalar == c) for c in range(8)]
        q = np.asarray(bas.q_mat, dtype=np.float64)

        for perm in _S3_PERMS:
            inv_p = [0, 0, 0]
            for i, p_i in enumerate(perm):
                inv_p[p_i] = i
            row_map = np.array(
                [
                    full_idx[(tup[inv_p[0]], tup[inv_p[1]], tup[inv_p[2]])]
                    for tup in full_ids
                ],
                dtype=np.int64,
            )
            blocks: list[tuple[int, np.ndarray]] = []
            for code in range(8):
                dst_code = (
                    (((code >> inv_p[0]) & 1))
                    | (((code >> inv_p[1]) & 1) << 1)
                    | (((code >> inv_p[2]) & 1) << 2)
                )
                c_src = self.sec_cols[code]
                c_dst = self.sec_cols[dst_code]
                if c_src.size == 0:
                    blocks.append(
                        (dst_code, np.zeros((0, c_dst.size), dtype=np.float64))
                    )
                    continue
                if perm == (0, 1, 2):
                    blocks.append(
                        (dst_code, np.eye(c_src.size, dtype=np.float64))
                    )
                    continue
                if is_vec:
                    r_src = np.concatenate(
                        [
                            comp * nf + scalar_rows[code ^ (1 << comp)]
                            for comp in range(3)
                        ]
                    )
                    r_dst = np.concatenate(
                        [
                            perm[comp] * nf
                            + row_map[scalar_rows[code ^ (1 << comp)]]
                            for comp in range(3)
                        ]
                    )
                else:
                    r_src = scalar_rows[code]
                    r_dst = row_map[r_src]
                q_s = q[r_src][:, c_src]
                q_d = q[r_dst][:, c_dst]
                blocks.append(
                    (dst_code, np.ascontiguousarray(q_s.T @ q_d, dtype=np.float64))
                )
            self._perm_blocks[perm] = tuple(blocks)

    def sign_diag(self, signs: tuple[int, int, int]) -> np.ndarray:
        """Return ``(n_modes,)`` exact ``+1/-1`` diagonal for reflection *signs*."""
        key = (
            1 if signs[0] >= 0 else -1,
            1 if signs[1] >= 0 else -1,
            1 if signs[2] >= 0 else -1,
        )
        cached = self._sign_diags.get(key)
        if cached is not None:
            return cached
        p = self.mode_parities
        d = np.ones(self.n_modes, dtype=np.float64)
        if key[0] < 0:
            d[(p & 1) != 0] *= -1.0
        if key[1] < 0:
            d[(p & 2) != 0] *= -1.0
        if key[2] < 0:
            d[(p & 4) != 0] *= -1.0
        d.setflags(write=False)
        self._sign_diags[key] = d
        return d

    def apply_perm_left(
        self, mat: np.ndarray, perm: tuple[int, int, int]
    ) -> np.ndarray:
        """Compute ``U_perm @ mat`` using 8-block-sparse parity multiplication."""
        if perm == (0, 1, 2):
            return mat.copy()
        out = np.empty_like(mat)
        blocks = self._perm_blocks[perm]
        for code in range(8):
            c_src = self.sec_cols[code]
            if c_src.size == 0:
                continue
            dst_code, blk = blocks[code]
            c_dst = self.sec_cols[dst_code]
            out[c_src, :] = blk @ mat[c_dst, :]
        return out

    def apply_left(
        self,
        mat: np.ndarray,
        perm: tuple[int, int, int],
        signs: tuple[int, int, int],
    ) -> np.ndarray:
        """Compute ``U_g @ mat = D_signs @ U_perm @ mat``."""
        res = self.apply_perm_left(mat, perm)
        if signs != (1, 1, 1):
            d = self.sign_diag(signs)
            res = res * d[:, None]
        return np.ascontiguousarray(res, dtype=np.float64)

    def apply_m2l(
        self,
        t_canon: np.ndarray,
        perm: tuple[int, int, int],
        signs: tuple[int, int, int],
    ) -> np.ndarray:
        """Transform canonical M2L ``T(d0)`` to ``T(R_g d0) = U_g T(d0) U_g^T``."""
        if perm == (0, 1, 2):
            out = t_canon
        else:
            tmp = self.apply_perm_left(t_canon, perm)
            out = self.apply_perm_left(tmp.T, perm).T
        if signs != (1, 1, 1):
            d = self.sign_diag(signs)
            out = (out * d[:, None]) * d[None, :]
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class _ConeSVDM2L:
    """Compressed 6-cone SVD M2L operator for one half-space cone."""

    u_mat: np.ndarray  # (n_tgt, r_l)
    v_mat: np.ndarray  # (n_src, r_r)
    core_by_offset: dict[tuple[int, int, int], np.ndarray]  # (r_l, r_r)
    rank_left: int
    rank_right: int


def _compress_cone_m2l_svd(
    t_dict: dict[tuple[int, int, int], np.ndarray],
    tol: float,
) -> _ConeSVDM2L:
    """Compress all M2L matrices in one half-space cone via thin left/right SVD."""
    keys = sorted(t_dict)
    t_stack = np.stack([t_dict[k] for k in keys], axis=0)  # (M, nt, ns)
    _, n_tgt, n_src = t_stack.shape

    m_left = t_stack.transpose(1, 0, 2).reshape(n_tgt, -1)
    r_left = np.asarray(np.linalg.qr(m_left.T, mode="r"))
    u_raw, su, _ = np.linalg.svd(r_left.T, full_matrices=False)
    thresh_u = 0.05 * float(tol) * max(float(su[0]) if su.size else 0.0, 1e-300)
    r_l = max(1, int(np.sum(su > thresh_u)))
    u_mat = np.ascontiguousarray(u_raw[:, :r_l], dtype=np.float64)

    m_right = t_stack.transpose(2, 0, 1).reshape(n_src, -1)
    r_right = np.asarray(np.linalg.qr(m_right.T, mode="r"))
    v_raw, sv, _ = np.linalg.svd(r_right.T, full_matrices=False)
    thresh_v = 0.05 * float(tol) * max(float(sv[0]) if sv.size else 0.0, 1e-300)
    r_r = max(1, int(np.sum(sv > thresh_v)))
    v_mat = np.ascontiguousarray(v_raw[:, :r_r], dtype=np.float64)

    core_by_offset: dict[tuple[int, int, int], np.ndarray] = {}
    for k in keys:
        core_by_offset[k] = np.ascontiguousarray(
            (u_mat.T @ t_dict[k]) @ v_mat, dtype=np.float64
        )
    return _ConeSVDM2L(
        u_mat=u_mat,
        v_mat=v_mat,
        core_by_offset=core_by_offset,
        rank_left=r_l,
        rank_right=r_r,
    )


def select_orthonormal_order(pde: NonClassicalPDESpec, tol: float) -> int:
    """Return calibrated PDE-conforming orthonormal order *p* for *tol*."""
    t = float(tol)
    if pde.name == "anisotropic_diffusion_3d":
        if t >= 1e-6:
            return 7
        if t >= 1e-9:
            return 11
        return 16
    if pde.name == "advection_diffusion_3d":
        if t >= 1e-6:
            return 9
        if t >= 1e-9:
            return 14
        return 21
    if pde.pde_order == 4:
        if t >= 1e-6:
            return 6
        if t >= 1e-9:
            return 10
        return 16
    if pde.n_components == 3:
        if t >= 1e-6:
            return 9
        if t >= 1e-9:
            return 14
        return 19
    if t >= 1e-6:
        return 7
    if t >= 1e-9:
        return 10
    return 15


def _batched_collocation_m2l_scalar(
    pde: NonClassicalPDESpec,
    offsets: Sequence[tuple[int, int, int]],
    pts_t: np.ndarray,
    pts_s: np.ndarray,
    w_t: np.ndarray,
    w_s_t: np.ndarray,
    box_extent: float,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Build scalar M2L/core matrices ``(w_t @ G(off) @ w_s_t)`` via batched BLAS."""
    out: dict[tuple[int, int, int], np.ndarray] = {}
    if not offsets:
        return out
    b_ext = float(box_extent)
    r_l, k_t = w_t.shape
    k_s, r_r = w_s_t.shape
    # Keep temporary displacement tensor <= ~48 MiB for L3 cache efficiency
    chunk_sz = max(1, min(32, int(2_000_000 // max(k_t * k_s, 1))))
    offs_arr = np.asarray(offsets, dtype=np.float64)
    base_diff = pts_t[:, None, :] - pts_s[None, :, :]  # (k_t, k_s, 3)

    for i0 in range(0, len(offsets), chunk_sz):
        i1 = min(len(offsets), i0 + chunk_sz)
        batch_b = i1 - i0
        disp = b_ext * (offs_arr[i0:i1, None, None, :] + base_diff[None, :, :, :])
        g_batch = np.asarray(pde.kernel_eval(disp), dtype=np.float64)
        # Single large BLAS DGEMM across the whole offset chunk
        tmp = (
            w_t @ g_batch.transpose(1, 0, 2).reshape(k_t, batch_b * k_s)
        ).reshape(r_l, batch_b, k_s)
        cores = (
            tmp.transpose(1, 0, 2).reshape(batch_b * r_l, k_s) @ w_s_t
        ).reshape(batch_b, r_l, r_r)
        for j in range(batch_b):
            out[offsets[i0 + j]] = np.ascontiguousarray(cores[j], dtype=np.float64)
    return out


def _build_m2l_dict_for_basis(
    pde: NonClassicalPDESpec,
    basis: OrthonormalPDEBasis,
    offsets: Sequence[tuple[int, int, int]],
    box_extent: float,
    *,
    use_b3_orbits: bool = True,
) -> tuple[dict[tuple[int, int, int], np.ndarray], int]:
    """Build exact M2L matrices in the orthonormal PDE basis.

    Returns ``(t_dict, n_canonical_builds)``. When *use_b3_orbits* is ``True``
    and *pde* is isotropic self-adjoint with full-parity basis, builds only the
    canonical :math:`B_3` orbit representatives (16 instead of 316) and maps
    every remaining offset via exact orthogonal :math:`B_3` basis maps.
    """
    pts_t, v_pinv_t = _build_pde_collocation(basis.target_basis, pde.pde_order)
    same_basis = basis.source_basis is basis.target_basis
    if same_basis:
        pts_s, v_pinv_s = pts_t, v_pinv_t
    else:
        pts_s, v_pinv_s = _build_pde_collocation(basis.source_basis, pde.pde_order)
    v_pinv_s_t = np.ascontiguousarray(v_pinv_s.T, dtype=np.float64)
    b_ext = float(box_extent)

    can_b3 = (
        use_b3_orbits
        and pde.is_isotropic
        and pde.is_self_adjoint
        and same_basis
        and (_extract_mode_parities(basis.target_basis) is not None)
    )
    if can_b3:
        b3 = _B3BasisRep(basis.target_basis)
        canon_map: dict[
            tuple[int, int, int],
            tuple[
                tuple[int, int, int],
                tuple[int, int, int],
                tuple[int, int, int],
            ],
        ] = {}
        canon_set: set[tuple[int, int, int]] = set()
        for off in offsets:
            c_off, perm, signs = b3_canonical_orbit(off)
            canon_map[off] = (c_off, perm, signs)
            canon_set.add(c_off)
        canon_sorted = sorted(canon_set)
        if pde.n_components == 1:
            t_canon = _batched_collocation_m2l_scalar(
                pde, canon_sorted, pts_t, pts_s, v_pinv_t, v_pinv_s_t, b_ext
            )
        else:
            t_canon = {}
            for c_off in canon_sorted:
                off_v = np.asarray(c_off, dtype=np.float64)
                g_mat = _eval_kernel_block_matrix(
                    pde, b_ext * (off_v[None, :] + pts_t), b_ext * pts_s
                )
                t_canon[c_off] = np.ascontiguousarray(
                    (v_pinv_t @ g_mat) @ v_pinv_s_t, dtype=np.float64
                )
        t_dict: dict[tuple[int, int, int], np.ndarray] = {}
        for off in offsets:
            c_off, perm, signs = canon_map[off]
            t_dict[off] = b3.apply_m2l(t_canon[c_off], perm, signs)
        return t_dict, len(canon_sorted)

    use_sym = pde.is_self_adjoint and same_basis
    if pde.n_components == 1:
        unique_offs: list[tuple[int, int, int]] = []
        seen_set: set[tuple[int, int, int]] = set()
        for off in offsets:
            neg = (-off[0], -off[1], -off[2])
            if use_sym and neg in seen_set:
                continue
            seen_set.add(off)
            unique_offs.append(off)
        t_dict = _batched_collocation_m2l_scalar(
            pde, unique_offs, pts_t, pts_s, v_pinv_t, v_pinv_s_t, b_ext
        )
        if use_sym:
            for off in offsets:
                if off not in t_dict:
                    neg = (-off[0], -off[1], -off[2])
                    t_dict[off] = np.ascontiguousarray(
                        t_dict[neg].T, dtype=np.float64
                    )
        return t_dict, len(unique_offs)

    t_dict = {}
    n_built = 0
    for off in offsets:
        neg = (-off[0], -off[1], -off[2])
        if use_sym and neg in t_dict:
            t_dict[off] = np.ascontiguousarray(t_dict[neg].T, dtype=np.float64)
            continue
        off_v = np.asarray(off, dtype=np.float64)
        g_mat = _eval_kernel_block_matrix(
            pde, b_ext * (off_v[None, :] + pts_t), b_ext * pts_s
        )
        t_dict[off] = np.ascontiguousarray(
            (v_pinv_t @ g_mat) @ v_pinv_s_t, dtype=np.float64
        )
        n_built += 1
    return t_dict, n_built


def _build_cone_svd_b3_orbits(
    pde: NonClassicalPDESpec,
    basis: OrthonormalPDEBasis,
    offsets: Sequence[tuple[int, int, int]],
    box_extent: float,
    tol: float,
) -> tuple[dict[int, _ConeSVDM2L], int]:
    """Build 6-cone SVD M2L operators for an isotropic PDE via 16 B3 orbits.

    Computes collocation M2L matrices ONLY for the canonical :math:`B_3` orbits
    (16 for standard 316 List-2 offsets), compresses ONLY the single ``+z``
    cone via 3 decoupled :math:`(p_x, p_y)` parity blocks (using exact
    inversion symmetry :math:`V_0 = D_{(-1,-1,-1)} U_0` and ``swap_xy``
    isomorphism between ``(1, 0)`` and ``(0, 1)``), and derives all 6 cones
    with shared core matrices—delivering ~15x--20x faster setup and ~19x less
    table construction work at exact machine parity.
    """
    b3 = _B3BasisRep(basis.target_basis)
    nm = basis.n_modes
    b_ext = float(box_extent)

    # 1. Identify canonical B3 orbits across all required offsets
    canon_set: set[tuple[int, int, int]] = set()
    cones_offs: dict[int, list[tuple[int, int, int]]] = {}
    for off in offsets:
        c_off, _, _ = b3_canonical_orbit(off)
        canon_set.add(c_off)
        cones_offs.setdefault(_classify_cone_3d(off), []).append(off)
    canon_sorted = sorted(canon_set)

    # 2. Build ONLY the canonical orbit M2L matrices (16 instead of 316!)
    pts_t, v_pinv_t = _build_pde_collocation(basis.target_basis, pde.pde_order)
    v_pinv_t_t = np.ascontiguousarray(v_pinv_t.T, dtype=np.float64)
    if pde.n_components == 1:
        t_canon = _batched_collocation_m2l_scalar(
            pde, canon_sorted, pts_t, pts_t, v_pinv_t, v_pinv_t_t, b_ext
        )
    else:
        t_canon = {}
        for c_off in canon_sorted:
            off_v = np.asarray(c_off, dtype=np.float64)
            g_mat = _eval_kernel_block_matrix(
                pde, b_ext * (off_v[None, :] + pts_t), b_ext * pts_t
            )
            t_canon[c_off] = np.ascontiguousarray(
                (v_pinv_t @ g_mat) @ v_pinv_t_t, dtype=np.float64
            )

    # 3. Form positive-quadrant matrices in closed +z cone (<= 26 matrices)
    swap_xy = (1, 0, 2)
    t_pos_z: dict[tuple[int, int, int], np.ndarray] = {}
    weights_pos_z: dict[tuple[int, int, int], float] = {}
    for a, b, c in canon_sorted:
        w = (1.0 if a == 0 else 2.0) * (1.0 if b == 0 else 2.0)
        t_pos_z[(a, b, c)] = t_canon[(a, b, c)]
        weights_pos_z[(a, b, c)] = math.sqrt(w)
        if a != b:
            t_pos_z[(b, a, c)] = b3.apply_m2l(t_canon[(a, b, c)], swap_xy, (1, 1, 1))
            weights_pos_z[(b, a, c)] = math.sqrt(w)

    pos_keys = sorted(t_pos_z)

    # 4. Exact 4-block (px, py) parity-decoupled left SVD of closed +z cone!
    # Block (0, 1) is isomorphic to (1, 0) via swap_xy -> only 3 tiny SVDs!
    xy_par = b3.mode_parities & 3
    xy_rows = [np.flatnonzero(xy_par == xy_c) for xy_c in range(4)]

    u_blks_raw: dict[int, np.ndarray] = {}
    s_blks_raw: dict[int, np.ndarray] = {}
    for xy_c in (0, 3, 1):
        rows = xy_rows[xy_c]
        if rows.size == 0:
            u_blks_raw[xy_c] = np.zeros((0, 0), dtype=np.float64)
            s_blks_raw[xy_c] = np.zeros(0, dtype=np.float64)
            continue
        chunks = [weights_pos_z[k] * t_pos_z[k][rows, :] for k in pos_keys]
        m_blk = np.hstack(chunks)
        r_blk = np.asarray(np.linalg.qr(m_blk.T, mode="r"))
        u_b, s_b, _ = np.linalg.svd(r_blk.T, full_matrices=False)
        u_blks_raw[xy_c] = u_b
        s_blks_raw[xy_c] = s_b

    # Derive block (0, 1) [xy_c = 2] from block (1, 0) [xy_c = 1] via swap_xy
    if xy_rows[2].size > 0 and xy_rows[1].size > 0:
        u10_full = np.zeros((nm, u_blks_raw[1].shape[1]), dtype=np.float64)
        u10_full[xy_rows[1], :] = u_blks_raw[1]
        u01_full = b3.apply_perm_left(u10_full, swap_xy)
        u_blks_raw[2] = np.ascontiguousarray(
            u01_full[xy_rows[2], :], dtype=np.float64
        )
        s_blks_raw[2] = s_blks_raw[1].copy()
    else:
        u_blks_raw[2] = np.zeros((xy_rows[2].size, 0), dtype=np.float64)
        s_blks_raw[2] = np.zeros(0, dtype=np.float64)

    s_max = max(
        (float(s_b[0]) for s_b in s_blks_raw.values() if s_b.size > 0),
        default=1.0,
    )
    thresh = 0.05 * float(tol) * max(s_max, 1e-300)

    r_per_blk: list[int] = []
    for xy_c in range(4):
        s_b = s_blks_raw[xy_c]
        r_c = int(np.sum(s_b > thresh)) if s_b.size > 0 else 0
        r_per_blk.append(r_c)
    if sum(r_per_blk) == 0:
        # Guarantee rank >= 1
        for xy_c in range(4):
            if s_blks_raw[xy_c].size > 0:
                r_per_blk[xy_c] = 1
                break

    r_total = sum(r_per_blk)
    u0 = np.zeros((nm, r_total), dtype=np.float64)
    u0_xy_par = np.empty(r_total, dtype=np.int32)
    col_off = 0
    for xy_c in range(4):
        r_c = r_per_blk[xy_c]
        if r_c == 0:
            continue
        u0[xy_rows[xy_c], col_off : col_off + r_c] = u_blks_raw[xy_c][:, :r_c]
        u0_xy_par[col_off : col_off + r_c] = xy_c
        col_off += r_c
    u0 = np.ascontiguousarray(u0, dtype=np.float64)

    # Exact inversion symmetry: T(d)^T = D_inv T(d) D_inv => V_0 = D_inv U_0!
    d_inv = b3.sign_diag((-1, -1, -1))
    v0 = np.ascontiguousarray(u0 * d_inv[:, None], dtype=np.float64)

    # 5. Compute compressed cores ONLY for positive-quadrant offsets (<= 26),
    # then expand to all sign flips in closed +z cone via trivial sign scaling!
    core_pos: dict[tuple[int, int, int], np.ndarray] = {}
    for k in pos_keys:
        core_pos[k] = np.ascontiguousarray(
            (u0.T @ t_pos_z[k]) @ v0, dtype=np.float64
        )

    xy_sign_vecs: dict[tuple[int, int], np.ndarray] = {}
    for sx in (1, -1):
        for sy in (1, -1):
            sv = np.ones(r_total, dtype=np.float64)
            if sx < 0:
                sv[(u0_xy_par & 1) != 0] *= -1.0
            if sy < 0:
                sv[(u0_xy_par & 2) != 0] *= -1.0
            xy_sign_vecs[(sx, sy)] = sv

    core_closed_z: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_core_z(off_z: tuple[int, int, int]) -> np.ndarray:
        cached = core_closed_z.get(off_z)
        if cached is not None:
            return cached
        dx, dy, dz = off_z
        sx = 1 if dx >= 0 else -1
        sy = 1 if dy >= 0 else -1
        base = core_pos[(abs(dx), abs(dy), dz)]
        if sx == 1 and sy == 1:
            core_closed_z[off_z] = base
            return base
        sv = xy_sign_vecs[(sx, sy)]
        c_mat = np.ascontiguousarray(
            (base * sv[:, None]) * sv[None, :], dtype=np.float64
        )
        core_closed_z[off_z] = c_mat
        return c_mat

    # 6. Derive ALL 6 cones from Cone 0 via exact B3 maps (sharing core arrays!)
    cones_out: dict[int, _ConeSVDM2L] = {}
    for cid, off_list in cones_offs.items():
        perm_c, signs_c = _CONE_B3_MAPS[cid]
        if cid == 0:
            u_c, v_c = u0, v0
        else:
            u_c = b3.apply_left(u0, perm_c, signs_c)
            v_c = b3.apply_left(v0, perm_c, signs_c)
        core_map: dict[tuple[int, int, int], np.ndarray] = {}
        for off in off_list:
            off_z = _cone_pullback_to_plus_z(off, cid)
            core_map[off] = _get_core_z(off_z)
        cones_out[cid] = _ConeSVDM2L(
            u_mat=u_c,
            v_mat=v_c,
            core_by_offset=core_map,
            rank_left=r_total,
            rank_right=r_total,
        )
    return cones_out, len(canon_sorted)


def _sample_cone_proxy_points(
    cone_offs: Sequence[tuple[int, int, int]],
    n_modes: int,
    metric_inv: np.ndarray | None,
) -> np.ndarray:
    """Generate deterministic proxy-shell source points spanning *cone_offs*.

    Places quasi-random Chebyshev-clustered points on the box faces of the
    List-2 boxes in the cone, concentrating extra density on the nearest
    inner-shell offsets so that a single proxy-shell evaluation captures the
    entire cone range to machine precision.
    """
    offs_arr = np.asarray(cone_offs, dtype=np.float64)
    if metric_inv is None:
        dists = np.linalg.norm(offs_arr, axis=1)
    else:
        dists = np.sqrt(np.einsum("ni,ij,nj->n", offs_arr, metric_inv, offs_arr))
    order = np.argsort(dists, kind="stable")
    n_offs = len(cone_offs)

    # Target ~2.2 * n_modes + 64 proxy points, guaranteeing >= 1 per offset
    n_target = max(int(2.2 * n_modes) + 64, min(n_offs * 2, 3 * n_modes + 128))
    n_near = min(n_offs, 36)
    counts = np.ones(n_offs, dtype=np.int64)
    if n_target > n_offs:
        rem = n_target - n_offs
        # Allocate 70% of extra points to the closest shell, 30% uniformly
        extra_near = int(0.7 * rem)
        extra_all = rem - extra_near
        counts[:n_near] += extra_near // max(n_near, 1)
        counts[: (extra_near % max(n_near, 1))] += 1
        counts += extra_all // n_offs
        counts[: (extra_all % n_offs)] += 1

    # Deterministic 2D Kronecker sequence mapped to Chebyshev nodes on [-0.5, 0.5]
    phi1 = 0.7548776662466927
    phi2 = 0.5698402909980532
    pts_chunks: list[np.ndarray] = []
    seq_idx = 1
    for rank_i in range(n_offs):
        k = int(counts[rank_i])
        off = offs_arr[int(order[rank_i])]
        # Identify axis with largest |off| so first samples hit the inner-facing face
        dom_ax = int(np.argmax(np.abs(off)))
        dom_sgn = -0.5 if off[dom_ax] >= 0.0 else 0.5
        other_ax = [a for a in range(3) if a != dom_ax]
        idx_arr = np.arange(seq_idx, seq_idx + k, dtype=np.float64)
        seq_idx += k
        # Chebyshev clustering near box edges captures corner/edge singularities
        t1 = -0.5 * np.cos(math.pi * np.mod(idx_arr * phi1, 1.0))
        t2 = -0.5 * np.cos(math.pi * np.mod(idx_arr * phi2, 1.0))
        loc = np.empty((k, 3), dtype=np.float64)
        # Alternate between inner face (2/3 of samples) and side/opposite faces (1/3)
        for j in range(k):
            mod6 = j % 6
            if mod6 < 4:
                loc[j, dom_ax] = dom_sgn
                loc[j, other_ax[0]] = t1[j]
                loc[j, other_ax[1]] = t2[j]
            elif mod6 == 4:
                ax_s = other_ax[0]
                loc[j, ax_s] = -0.5 if off[ax_s] >= 0.0 else 0.5
                loc[j, dom_ax] = t1[j]
                loc[j, other_ax[1]] = t2[j]
            else:
                ax_s = other_ax[1]
                loc[j, ax_s] = -0.5 if off[ax_s] >= 0.0 else 0.5
                loc[j, dom_ax] = t1[j]
                loc[j, other_ax[0]] = t2[j]
        pts_chunks.append(off[None, :] + loc)
    return np.ascontiguousarray(np.vstack(pts_chunks), dtype=np.float64)


def _inversion_involution_matrix(basis_obj: LegendreBasisSpec) -> np.ndarray:
    """Return exact symmetric orthogonal inversion matrix ``U_inv = Q^T S Q``."""
    ids_arr = np.asarray(basis_obj.full_ids, dtype=np.int32)
    row_signs = np.where((np.sum(ids_arr, axis=1) & 1) == 0, 1.0, -1.0)
    q = np.asarray(basis_obj.q_mat, dtype=np.float64)
    u_inv = q.T @ (q * row_signs[:, None])
    return np.ascontiguousarray(u_inv, dtype=np.float64)


def _build_advdiff_yukawa_b3_factors(
    pts: np.ndarray,
    offsets: Sequence[tuple[int, int, int]],
    box_extent: float,
    b_norm: float,
    tol: float,
) -> tuple[
    dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
    dict[tuple[tuple[int, int, int], tuple[int, int, int]], np.ndarray],
]:
    """Factor isotropic Yukawa part of advection--diffusion on 16 B3 orbits.

    Splits :math:`G_{\\text{adv}}(\\mathbf{r}) = e^{\\mathbf{b}\\cdot\\mathbf{r}}
    K_{\\text{Yuk}}(r)` where :math:`K_{\\text{Yuk}}(r) = e^{-\\|\\mathbf{b}\\| r}
    / (4\\pi r)` is :math:`B_3`-isotropic. Computes and SVD-factors
    :math:`K_{\\text{Yuk}}(\\mathbf{d}_0) \\approx A_{\\mathbf{d}_0}
    B_{\\mathbf{d}_0}^T` ONLY on the canonical :math:`B_3` orbits (16 instead of
    316), plus exact node-index pullbacks for all needed :math:`B_3` elements.
    """
    b_ext = float(box_extent)
    inv_4pi = 1.0 / (4.0 * math.pi)
    pt_map = {
        (
            round(float(p[0]), 11),
            round(float(p[1]), 11),
            round(float(p[2]), 11),
        ): i
        for i, p in enumerate(pts)
    }
    canon_set: set[tuple[int, int, int]] = set()
    g_set: set[tuple[tuple[int, int, int], tuple[int, int, int]]] = set()
    for off in offsets:
        c_off, perm, signs = b3_canonical_orbit(off)
        canon_set.add(c_off)
        g_set.add((perm, signs))

    # Build node pullback permutations idx_inv so pts[idx_inv[i]] == R_g^T pts[i]
    inv_perms: dict[
        tuple[tuple[int, int, int], tuple[int, int, int]], np.ndarray
    ] = {}
    for perm, signs in g_set:
        inv_p = [0, 0, 0]
        for i, pi in enumerate(perm):
            inv_p[pi] = i
        s_inv = np.array(
            [signs[inv_p[0]], signs[inv_p[1]], signs[inv_p[2]]],
            dtype=np.float64,
        )
        mapped = pts[:, inv_p] * s_inv[None, :]
        idx_arr = np.empty(pts.shape[0], dtype=np.int64)
        for i, row in enumerate(mapped):
            key = (
                round(float(row[0]), 11),
                round(float(row[1]), 11),
                round(float(row[2]), 11),
            )
            idx_arr[i] = pt_map[key]
        inv_perms[(perm, signs)] = idx_arr

    # Evaluate and SVD-factor K_Yuk ONLY on the canonical B3 orbits (16!)
    base_diff = pts[:, None, :] - pts[None, :, :]
    cut = 0.005 * float(tol)
    factors: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    for c_off in sorted(canon_set):
        off_v = np.asarray(c_off, dtype=np.float64)
        disp = b_ext * (off_v[None, None, :] + base_diff)
        r = np.sqrt(
            disp[..., 0] ** 2 + disp[..., 1] ** 2 + disp[..., 2] ** 2
        )
        k_mat = inv_4pi * np.exp(-b_norm * r) / r
        u_k, s_k, vh_k = np.linalg.svd(k_mat, full_matrices=False)
        rk = max(
            1,
            int(np.sum(s_k > cut * max(float(s_k[0]) if s_k.size else 0.0, 1e-300))),
        )
        a_fac = np.ascontiguousarray(u_k[:, :rk] * s_k[None, :rk], dtype=np.float64)
        b_fac = np.ascontiguousarray(vh_k[:rk, :].T, dtype=np.float64)
        factors[c_off] = (a_fac, b_fac)
    return factors, inv_perms


def _build_cone_svd_proxy_shell(
    pde: NonClassicalPDESpec,
    basis: OrthonormalPDEBasis,
    offsets: Sequence[tuple[int, int, int]],
    box_extent: float,
    tol: float,
) -> tuple[dict[int, _ConeSVDM2L], int]:
    """Build 6-cone SVD M2L operators via proxy-shell range finder + batched BLAS.

    Designed for non-isotropic PDEs (rotated anisotropic diffusion and
    advection--diffusion):

    1. Evaluates a single compact proxy-shell matrix per cone to extract the
       compressed cone subspaces :math:`(U_c, V_c)` directly without forming
       full :math:`N_m \\times N_m` M2L matrices or running huge stacked QR/SVDs.
    2. Exploits exact spatial-inversion symmetry (:math:`U_{\\text{inv}}`)
       when available (e.g., rotated anisotropic diffusion), cutting the cone
       count from 6 to 3 and avoiding right-side SVD completely.
    3. Projects the collocation pseudoinverses into the low-rank cone spaces
       (:math:`W_t = U_c^T V_{\\text{pinv},t}`, :math:`W_s = V_c^T
       V_{\\text{pinv},s}`) and forms all compressed cone cores directly via
       chunked batched Level-3 BLAS with zero subsampling aliasing.
    """
    b_ext = float(box_extent)
    pts_t, v_pinv_t = _build_pde_collocation(basis.target_basis, pde.pde_order)
    same_basis = basis.source_basis is basis.target_basis
    if same_basis:
        pts_s, v_pinv_s = pts_t, v_pinv_t
    else:
        pts_s, v_pinv_s = _build_pde_collocation(basis.source_basis, pde.pde_order)

    from volumential.fmm.taylor_m2l.legendre_basis import LegendreBasisSpec

    assert isinstance(basis.target_basis, LegendreBasisSpec)
    assert isinstance(basis.source_basis, LegendreBasisSpec)

    cones_offs: dict[int, list[tuple[int, int, int]]] = {}
    for off in offsets:
        cones_offs.setdefault(_classify_cone_3d(off), []).append(off)

    use_inv = pde.is_inversion_symmetric() and same_basis
    u_inv = _inversion_involution_matrix(basis.target_basis) if use_inv else None

    cones_out: dict[int, _ConeSVDM2L] = {}
    n_cone_builds = 0
    svd_cut_factor = 0.02 * float(tol)

    # Advection-diffusion splits into e^{b.r} * isotropic Yukawa K_Yuk(r),
    # enabling exact 16-orbit B3 Yukawa factorization on symmetric face nodes.
    adv_yukawa: (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
            dict[tuple[tuple[int, int, int], tuple[int, int, int]], np.ndarray],
        ]
        | None
    ) = None
    if (
        pde.name == "advection_diffusion_3d"
        and pde.metadata is not None
        and pts_t.shape == pts_s.shape
        and np.array_equal(pts_t, pts_s)
    ):
        b_vec = np.asarray(pde.metadata["drift"], dtype=np.float64)
        b_norm = float(pde.metadata["drift_norm"])
        try:
            yuk_facs, yuk_perms = _build_advdiff_yukawa_b3_factors(
                pts_t, offsets, b_ext, b_norm, tol
            )
            exp_t = np.exp(b_ext * (pts_t @ b_vec))
            exp_s = np.exp(-b_ext * (pts_t @ b_vec))
            adv_yukawa = (b_vec, exp_t, exp_s, yuk_facs, yuk_perms)
            n_cone_builds = len(yuk_facs)
        except KeyError:
            adv_yukawa = None

    # Process cones in paired order (0,1), (2,3), (4,5) so inversion pairs reuse work
    for cid in range(6):
        off_list = cones_offs.get(cid)
        if not off_list:
            continue
        if use_inv and (cid & 1) == 1 and (cid - 1) in cones_out:
            assert u_inv is not None
            pos_cp = cones_out[cid - 1]
            # Check that every negated offset exists in the paired positive cone
            if all((-o[0], -o[1], -o[2]) in pos_cp.core_by_offset for o in off_list):
                u_neg = np.ascontiguousarray(u_inv @ pos_cp.u_mat, dtype=np.float64)
                v_neg = np.ascontiguousarray(u_inv @ pos_cp.v_mat, dtype=np.float64)
                core_neg = {
                    o: pos_cp.core_by_offset[(-o[0], -o[1], -o[2])]
                    for o in off_list
                }
                cones_out[cid] = _ConeSVDM2L(
                    u_mat=u_neg,
                    v_mat=v_neg,
                    core_by_offset=core_neg,
                    rank_left=pos_cp.rank_left,
                    rank_right=pos_cp.rank_right,
                )
                continue

        # 1. Proxy-shell range finder for U_c (target subspace):
        # T(d) evaluates G(h(d + x_t) - h y_s) = G(h x_t - h(y_s - d)), so
        # source proxy points lie in -d + [-1/2, 1/2]^3.
        neg_offs = [(-o[0], -o[1], -o[2]) for o in off_list]
        y_proxy_src = _sample_cone_proxy_points(
            neg_offs, basis.n_modes, pde.metric_inv
        )
        g_pt = _eval_kernel_block_matrix(pde, b_ext * pts_t, b_ext * y_proxy_src)
        p_t = v_pinv_t @ g_pt
        u_raw, su, _ = np.linalg.svd(p_t, full_matrices=False)
        r_l = max(
            1,
            int(
                np.sum(
                    su
                    > svd_cut_factor * max(float(su[0]) if su.size else 0.0, 1e-300)
                )
            ),
        )
        u_mat = np.ascontiguousarray(u_raw[:, :r_l], dtype=np.float64)

        # 2. Right subspace V_c (inversion involution or symmetric proxy shell):
        # T(d)^T evaluates G(h(d + x_t) - h y_s), so targets lie in d+[-1/2,1/2]^3.
        if use_inv:
            assert u_inv is not None
            v_mat_sub = np.ascontiguousarray(u_inv @ u_mat, dtype=np.float64)
            r_r = r_l
        else:
            x_proxy_tgt = _sample_cone_proxy_points(
                off_list, basis.n_source_modes, pde.metric_inv
            )
            g_ps = _eval_kernel_block_matrix(pde, b_ext * x_proxy_tgt, b_ext * pts_s)
            p_s = v_pinv_s @ g_ps.T
            v_raw, sv, _ = np.linalg.svd(p_s, full_matrices=False)
            r_r = max(
                1,
                int(
                    np.sum(
                        sv
                        > svd_cut_factor
                        * max(float(sv[0]) if sv.size else 0.0, 1e-300)
                    )
                ),
            )
            v_mat_sub = np.ascontiguousarray(v_raw[:, :r_r], dtype=np.float64)

        # 3. Direct low-rank projected collocation (factored Yukawa B3 or batched)
        w_t = np.ascontiguousarray(u_mat.T @ v_pinv_t, dtype=np.float64)
        w_s = np.ascontiguousarray(v_mat_sub.T @ v_pinv_s, dtype=np.float64)
        if adv_yukawa is not None:
            b_vec, exp_t, exp_s, yuk_facs, yuk_perms = adv_yukawa
            w_t_eff = np.ascontiguousarray(w_t * exp_t[None, :], dtype=np.float64)
            w_s_eff = np.ascontiguousarray(w_s * exp_s[None, :], dtype=np.float64)
            core_map = {}
            for off in off_list:
                c_off, perm, signs = b3_canonical_orbit(off)
                idx_inv = yuk_perms[(perm, signs)]
                a_fac, b_fac = yuk_facs[c_off]
                scale = math.exp(
                    b_ext
                    * (
                        b_vec[0] * off[0]
                        + b_vec[1] * off[1]
                        + b_vec[2] * off[2]
                    )
                )
                lhs = w_t_eff @ a_fac[idx_inv, :]
                rhs = w_s_eff @ b_fac[idx_inv, :]
                core_map[off] = np.ascontiguousarray(
                    scale * (lhs @ rhs.T), dtype=np.float64
                )
        else:
            w_s_t = np.ascontiguousarray(w_s.T, dtype=np.float64)
            core_map = _batched_collocation_m2l_scalar(
                pde, off_list, pts_t, pts_s, w_t, w_s_t, b_ext
            )
            n_cone_builds += len(off_list)
        cones_out[cid] = _ConeSVDM2L(
            u_mat=u_mat,
            v_mat=v_mat_sub,
            core_by_offset=core_map,
            rank_left=r_l,
            rank_right=r_r,
        )
    return cones_out, n_cone_builds


@dataclass
class _OrthoLevelOps:
    """Precomputed orthonormal PDE-conforming FMM operators for one level."""

    basis: OrthonormalPDEBasis
    m2m_src: np.ndarray | None  # (8, n_modes_parent, n_modes_child)
    l2l_tgt: np.ndarray | None  # (8, n_modes_child, n_modes_parent)
    m2l_dense: dict[tuple[int, int, int], np.ndarray] | None
    m2l_cones: dict[int, _ConeSVDM2L] | None


class OrthonormalPDEFMM3D:
    """Unified PDE-conforming orthonormal-basis 3D FMM for non-classical PDEs.

    Uses zero classical spherical harmonics: builds the strictly orthonormal
    Legendre PDE nullspace (:math:`\\kappa_2(Q) = 1.000`) directly from the
    constant-coefficient PDE operator (scalar via
    :func:`~volumential.fmm.taylor_m2l.legendre_basis.build_legendre_pde_basis`
    or coupled 3D vector via :func:`build_navier_orthonormal_basis`), exact
    8-orthant M2M/L2L translations, exact octahedral :math:`B_3` 16-orbit
    symmetry for isotropic PDEs, and proxy-shell skeleton batched-BLAS M2L
    construction for non-isotropic PDEs on the exact same
    :class:`UniformOctree3D` as :class:`ProxySurfaceKIFMM3D`.
    """

    def __init__(
        self,
        tree: UniformOctree3D,
        pde: NonClassicalPDESpec,
        *,
        order: int | None = None,
        tol: float = 1e-9,
        m2l_compression: Literal["svd", "dense"] = "svd",
        use_b3_orbits: bool = True,
        use_proxy_shell: bool = True,
    ) -> None:
        """Precompute orthonormal PDE basis and M2M/M2L/L2L operators."""
        if m2l_compression not in ("svd", "dense"):
            raise ValueError(
                f"m2l_compression must be 'svd' or 'dense', got {m2l_compression!r}"
            )
        t0 = time.perf_counter()
        self.tree = tree
        self.pde = pde
        self.tol = float(tol)
        self.order = (
            select_orthonormal_order(pde, self.tol) if order is None else int(order)
        )
        self.m2l_compression = m2l_compression
        self.use_b3_orbits = bool(use_b3_orbits)
        self.use_proxy_shell = bool(use_proxy_shell)
        self.n_canonical_m2l_builds = 0
        self.used_b3_orbits = False
        self.used_proxy_shell = False

        self._unit_basis: OrthonormalPDEBasis | None = None
        self._unit_m2m_src: np.ndarray | None = None
        self._unit_l2l_tgt: np.ndarray | None = None
        self._unit_m2l_dense: dict[tuple[int, int, int], np.ndarray] | None = None
        self._unit_m2l_cones: dict[int, _ConeSVDM2L] | None = None
        self._level_ops: dict[int, _OrthoLevelOps] = {}

        if pde.is_homogeneous:
            self._build_homogeneous_ops()
            assert self._unit_basis is not None
            self.n_basis = self._unit_basis.n_modes
        else:
            self._build_inhomogeneous_ops()
            self.n_basis = self._level_ops[tree.nlevels].basis.n_modes

        self.setup_s = time.perf_counter() - t0

    def _build_m2l_ops_for_offsets(
        self,
        basis: OrthonormalPDEBasis,
        offsets: Sequence[tuple[int, int, int]],
        box_extent: float,
    ) -> tuple[
        dict[tuple[int, int, int], np.ndarray] | None,
        dict[int, _ConeSVDM2L] | None,
    ]:
        """Build dense or 6-cone SVD M2L operators using the fastest exact path."""
        pde = self.pde
        same_basis = basis.source_basis is basis.target_basis
        can_b3 = (
            self.use_b3_orbits
            and pde.is_isotropic
            and pde.is_self_adjoint
            and same_basis
            and (_extract_mode_parities(basis.target_basis) is not None)
        )
        if self.m2l_compression == "dense":
            t_dict, n_built = _build_m2l_dict_for_basis(
                pde,
                basis,
                offsets,
                box_extent=box_extent,
                use_b3_orbits=can_b3,
            )
            self.n_canonical_m2l_builds += n_built
            if can_b3:
                self.used_b3_orbits = True
            return t_dict, None

        if can_b3:
            cones, n_built = _build_cone_svd_b3_orbits(
                pde, basis, offsets, box_extent=box_extent, tol=self.tol
            )
            self.n_canonical_m2l_builds += n_built
            self.used_b3_orbits = True
            return None, cones

        if (
            self.use_proxy_shell
            and pde.n_components == 1
            and len(offsets) >= 24
        ):
            cones, n_built = _build_cone_svd_proxy_shell(
                pde, basis, offsets, box_extent=box_extent, tol=self.tol
            )
            self.n_canonical_m2l_builds += n_built
            self.used_proxy_shell = True
            return None, cones

        t_dict, n_built = _build_m2l_dict_for_basis(
            pde,
            basis,
            offsets,
            box_extent=box_extent,
            use_b3_orbits=False,
        )
        self.n_canonical_m2l_builds += n_built
        cones_raw: dict[int, dict[tuple[int, int, int], np.ndarray]] = {}
        for off, mat in t_dict.items():
            cones_raw.setdefault(_classify_cone_3d(off), {})[off] = mat
        cones = {
            cid: _compress_cone_m2l_svd(sub_d, self.tol)
            for cid, sub_d in cones_raw.items()
        }
        return None, cones

    def _octant_grid_to_legendre_oct(self, oct_id: int) -> int:
        """Map grid child index ``(ox<<2)|(oy<<1)|oz`` to Legendre octant bit."""
        # Grid child: ox=0 -> -1/4, ox=1 -> +1/4.
        # Legendre all-orthant M2M: bit ax == 0 -> +1/4, bit ax == 1 -> -1/4.
        ox = (oct_id >> 2) & 1
        oy = (oct_id >> 1) & 1
        oz = oct_id & 1
        bit0 = 0 if ox == 1 else 1
        bit1 = 0 if oy == 1 else 1
        bit2 = 0 if oz == 1 else 1
        return bit0 | (bit1 << 1) | (bit2 << 2)

    def _reorder_m2m_to_grid_octants(self, t_leg: np.ndarray) -> np.ndarray:
        """Reorder Legendre all-orthant M2M ``(8, np, nc)`` to grid octant order."""
        out = np.empty_like(t_leg)
        for grid_oct in range(8):
            out[grid_oct] = t_leg[self._octant_grid_to_legendre_oct(grid_oct)]
        return np.ascontiguousarray(out, dtype=np.float64)

    def _build_homogeneous_ops(self) -> None:
        """Build unit-box orthonormal basis, M2M/L2L, and M2L operators once."""
        pde = self.pde
        bas = build_orthonormal_pde_basis(pde, self.order, box_extent=1.0)
        self._unit_basis = bas

        if isinstance(bas.target_basis, VectorLegendrePDEBasis):
            t_leg = build_navier_all_orthant_m2m(bas.target_basis)
        else:
            from volumential.fmm.taylor_m2l.legendre_basis import (
                build_legendre_all_orthant_m2m,
            )

            t_leg = build_legendre_all_orthant_m2m(
                bas.target_basis, bas.target_basis
            )
        m2m_grid = self._reorder_m2m_to_grid_octants(t_leg)
        self._unit_m2m_src = m2m_grid
        self._unit_l2l_tgt = np.ascontiguousarray(
            np.transpose(m2m_grid, (0, 2, 1)), dtype=np.float64
        )

        all_offs: set[tuple[int, int, int]] = set()
        for l2 in self.tree.level_list2:
            for row in l2.offsets:
                all_offs.add((int(row[0]), int(row[1]), int(row[2])))
        m2l_dense, m2l_cones = self._build_m2l_ops_for_offsets(
            bas, sorted(all_offs), box_extent=1.0
        )
        self._unit_m2l_dense = m2l_dense
        self._unit_m2l_cones = m2l_cones

    def _build_inhomogeneous_ops(self) -> None:
        """Build level-dependent orthonormal basis, M2M/L2L, and M2L operators."""
        pde = self.pde
        nlev = self.tree.nlevels
        bases: dict[int, OrthonormalPDEBasis] = {}
        for lev in range(2, nlev + 1):
            bases[lev] = build_orthonormal_pde_basis(
                pde, self.order, box_extent=self.tree.level_extents[lev]
            )
        for lev in range(2, nlev + 1):
            bas_l = bases[lev]
            m2m_src: np.ndarray | None = None
            l2l_tgt: np.ndarray | None = None
            if lev < nlev:
                from volumential.fmm.taylor_m2l.legendre_basis import (
                    LegendreBasisSpec,
                    build_legendre_all_orthant_m2m,
                )

                bas_c = bases[lev + 1]
                assert isinstance(bas_l.source_basis, LegendreBasisSpec)
                assert isinstance(bas_c.source_basis, LegendreBasisSpec)
                assert isinstance(bas_l.target_basis, LegendreBasisSpec)
                assert isinstance(bas_c.target_basis, LegendreBasisSpec)
                t_src_leg = build_legendre_all_orthant_m2m(
                    bas_l.source_basis, bas_c.source_basis
                )
                m2m_src = self._reorder_m2m_to_grid_octants(t_src_leg)
                if pde.is_self_adjoint:
                    l2l_tgt = np.ascontiguousarray(
                        np.transpose(m2m_src, (0, 2, 1)), dtype=np.float64
                    )
                else:
                    t_tgt_leg = build_legendre_all_orthant_m2m(
                        bas_l.target_basis, bas_c.target_basis
                    )
                    l2l_tgt = np.ascontiguousarray(
                        np.transpose(
                            self._reorder_m2m_to_grid_octants(t_tgt_leg), (0, 2, 1)
                        ),
                        dtype=np.float64,
                    )

            l2 = self.tree.level_list2[lev]
            offs_l = [
                (int(row[0]), int(row[1]), int(row[2])) for row in l2.offsets
            ]
            m2l_dense, m2l_cones = self._build_m2l_ops_for_offsets(
                bas_l, offs_l, box_extent=self.tree.level_extents[lev]
            )
            self._level_ops[lev] = _OrthoLevelOps(
                basis=bas_l,
                m2m_src=m2m_src,
                l2l_tgt=l2l_tgt,
                m2l_dense=m2l_dense,
                m2l_cones=m2l_cones,
            )

    def _basis_at_level(self, lev: int) -> OrthonormalPDEBasis:
        """Return the orthonormal PDE basis for tree level *lev*."""
        if self.pde.is_homogeneous:
            assert self._unit_basis is not None
            return self._unit_basis
        return self._level_ops[lev].basis

    def average_svd_rank(self) -> float | None:
        """Return mean 6-cone SVD rank when ``m2l_compression='svd'``."""
        if self.m2l_compression != "svd":
            return None
        ranks: list[float] = []
        if self.pde.is_homogeneous:
            assert self._unit_m2l_cones is not None
            for cp in self._unit_m2l_cones.values():
                ranks.append(0.5 * (cp.rank_left + cp.rank_right))
        else:
            for op in self._level_ops.values():
                if op.m2l_cones:
                    for cp in op.m2l_cones.values():
                        ranks.append(0.5 * (cp.rank_left + cp.rank_right))
        return float(np.mean(ranks)) if ranks else None

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        exclude_self: bool = True,
        include_near_field: bool = True,
    ) -> NonClassicalFMMResult:
        """Evaluate the 3D potential via Unified Orthonormal-Basis PDE FMM."""
        tree = self.tree
        pde = self.pde
        dc = pde.n_components
        chg = np.ascontiguousarray(charges, dtype=np.float64)
        chg_sorted = chg[tree.perm]
        n_m = self.n_basis
        nlev = tree.nlevels

        # 1. Near-field List-1 (exact same evaluator as KIFMM!)
        t_near0 = time.perf_counter()
        if include_near_field:
            pot_sorted = _evaluate_list1_near_field(
                tree, pde, chg_sorted, exclude_self=exclude_self
            )
        else:
            pot_sorted = (
                np.zeros((tree.n_points, dc), dtype=np.float64)
                if dc > 1
                else np.zeros(tree.n_points, dtype=np.float64)
            )
        near_s = time.perf_counter() - t_near0

        # 2. Far-field Orthonormal PDE FMM: P2M -> M2M -> M2L -> L2L -> L2P
        t_far0 = time.perf_counter()
        mults: dict[int, np.ndarray] = {}

        # P2M at leaf level: M_b = sum_{j in b} B_src((x_j - c_b) / h_leaf) * q_j
        n_leaves = tree.n_leaves
        h_leaf = tree.leaf_extent
        inv_h_leaf = 1.0 / h_leaf
        leaf_centers = tree.level_centers[nlev]
        bas_leaf = self._basis_at_level(nlev)
        starts = tree.leaf_starts
        ends = tree.leaf_ends
        pts_s = tree.points_sorted

        # Vectorized global P2M across all leaf points in one basis evaluation!
        leaf_box_of_pt = np.repeat(
            np.arange(n_leaves, dtype=np.int64), ends - starts
        )
        u_leaf_all = (pts_s - leaf_centers[leaf_box_of_pt]) * inv_h_leaf
        b_src_all = bas_leaf.eval_source(u_leaf_all)
        if dc == 1:
            weighted = b_src_all * chg_sorted[:, None]
        else:
            # b_src_all: (N, 3, n_m), chg_sorted: (N, 3) -> (N, n_m)
            weighted = np.einsum("ncm,nc->nm", b_src_all, chg_sorted)
        # Sum per leaf box via add.reduceat on contiguous sorted buckets
        m_leaf = np.zeros((n_leaves, n_m), dtype=np.float64)
        non_empty = np.flatnonzero(ends > starts)
        if non_empty.size > 0:
            m_leaf[non_empty] = np.add.reduceat(
                weighted, starts[non_empty], axis=0
            )
        mults[nlev] = m_leaf

        # Upward M2M pass (lev = nlev-1 down to 2)
        for lev in range(nlev - 1, 1, -1):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            n_par = ns_p**3
            m_par = np.zeros((n_par, n_m), dtype=np.float64)
            m_child = mults[lev + 1].reshape(ns_c, ns_c, ns_c, n_m)
            m2m_mats = (
                self._unit_m2m_src
                if pde.is_homogeneous
                else self._level_ops[lev].m2m_src
            )
            assert m2m_mats is not None
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                sub_m = m_child[ox::2, oy::2, oz::2, :].reshape(n_par, n_m)
                m_par += sub_m @ m2m_mats[oct_id].T
            mults[lev] = m_par

        # M2L pass across levels 2..nlev
        locals_lvl: dict[int, np.ndarray] = {}
        m2l_flops = 0
        for lev in range(2, nlev + 1):
            n_box = 1 << (3 * lev)
            l2 = tree.level_list2[lev]
            loc_l = np.zeros((n_box, n_m), dtype=np.float64)
            m_lev = mults[lev]
            h_scale = (
                (tree.level_extents[lev] ** pde.homogeneity_power)
                if pde.is_homogeneous
                else 1.0
            )

            if self.m2l_compression == "dense":
                m2l_dict = (
                    self._unit_m2l_dense
                    if pde.is_homogeneous
                    else self._level_ops[lev].m2l_dense
                )
                assert m2l_dict is not None
                for idx_o in range(l2.n_offsets):
                    off_t = (
                        int(l2.offsets[idx_o, 0]),
                        int(l2.offsets[idx_o, 1]),
                        int(l2.offsets[idx_o, 2]),
                    )
                    tgts = l2.pair_tgts[idx_o]
                    srcs = l2.pair_srcs[idx_o]
                    t_mat = m2l_dict[off_t]
                    contrib = (m_lev[srcs] @ t_mat.T) * h_scale
                    np.add.at(loc_l, tgts, contrib)
                    m2l_flops += 2 * int(tgts.size) * n_m * n_m
            else:
                cones_dict = (
                    self._unit_m2l_cones
                    if pde.is_homogeneous
                    else self._level_ops[lev].m2l_cones
                )
                assert cones_dict is not None
                # Group level offsets by cone
                cone_off_indices: dict[int, list[int]] = {}
                for idx_o in range(l2.n_offsets):
                    off_t = (
                        int(l2.offsets[idx_o, 0]),
                        int(l2.offsets[idx_o, 1]),
                        int(l2.offsets[idx_o, 2]),
                    )
                    cone_off_indices.setdefault(_classify_cone_3d(off_t), []).append(
                        idx_o
                    )
                for cid, idx_list in cone_off_indices.items():
                    cp = cones_dict[cid]
                    # Project source multipoles ONCE into cone's low-rank space
                    m_comp = m_lev @ cp.v_mat  # (n_box, r_r)
                    l_comp = np.zeros((n_box, cp.rank_left), dtype=np.float64)
                    m2l_flops += 2 * n_box * n_m * cp.rank_right
                    for idx_o in idx_list:
                        off_t = (
                            int(l2.offsets[idx_o, 0]),
                            int(l2.offsets[idx_o, 1]),
                            int(l2.offsets[idx_o, 2]),
                        )
                        tgts = l2.pair_tgts[idx_o]
                        srcs = l2.pair_srcs[idx_o]
                        c_mat = cp.core_by_offset[off_t]
                        contrib = (m_comp[srcs] @ c_mat.T) * h_scale
                        np.add.at(l_comp, tgts, contrib)
                        m2l_flops += (
                            2 * int(tgts.size) * cp.rank_left * cp.rank_right
                        )
                    loc_l += l_comp @ cp.u_mat.T
                    m2l_flops += 2 * n_box * n_m * cp.rank_left

            locals_lvl[lev] = loc_l

        # Downward L2L pass (lev = 2 up to nlev-1)
        for lev in range(2, nlev):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            loc_p = locals_lvl[lev]
            loc_c_view = locals_lvl[lev + 1].reshape(ns_c, ns_c, ns_c, n_m)
            l2l_mats = (
                self._unit_l2l_tgt
                if pde.is_homogeneous
                else self._level_ops[lev].l2l_tgt
            )
            assert l2l_mats is not None
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                loc_c_view[ox::2, oy::2, oz::2, :] += (
                    loc_p @ l2l_mats[oct_id].T
                ).reshape(ns_p, ns_p, ns_p, n_m)

        # Vectorized global L2P at leaf level
        loc_leaf = locals_lvl[nlev]
        if bas_leaf.target_basis is bas_leaf.source_basis:
            b_tgt_all = b_src_all
        else:
            b_tgt_all = bas_leaf.eval_target(u_leaf_all)
        loc_of_pt = loc_leaf[leaf_box_of_pt]  # (N, n_m)
        if dc == 1:
            pot_sorted += np.sum(b_tgt_all * loc_of_pt, axis=1)
        else:
            pot_sorted += np.einsum("ncm,nm->nc", b_tgt_all, loc_of_pt)

        far_s = time.perf_counter() - t_far0
        pot_orig = np.ascontiguousarray(pot_sorted[tree.inv_perm], dtype=np.float64)
        return NonClassicalFMMResult(
            method=f"orthonormal_pde_{self.m2l_compression}",
            pde_name=pde.name,
            potential=pot_orig,
            setup_s=self.setup_s,
            near_s=near_s,
            far_s=far_s,
            total_s=self.setup_s + near_s + far_s,
            n_basis=self.n_basis,
            m2l_flops=m2l_flops,
            order=self.order,
            n_points=tree.n_points,
            nlevels=tree.nlevels,
            extra={
                "order": self.order,
                "m2l_compression": self.m2l_compression,
                "avg_svd_rank": self.average_svd_rank(),
                "used_b3_orbits": self.used_b3_orbits,
                "used_proxy_shell": self.used_proxy_shell,
                "n_canonical_m2l_builds": self.n_canonical_m2l_builds,
            },
        )


# ---------------------------------------------------------------------------
# 9. Error Metrics, Convergence Verification, and Benchmark Driver
# ---------------------------------------------------------------------------


def compute_potential_errors(
    approx: np.ndarray,
    exact: np.ndarray,
) -> dict[str, float]:
    """Compute relative :math:`L_2` and max-relative potential errors."""
    a = np.asarray(approx, dtype=np.float64)
    e = np.asarray(exact, dtype=np.float64)
    diff = a - e
    if e.ndim == 2:
        diff_n = np.linalg.norm(diff, axis=1)
        exact_n = np.linalg.norm(e, axis=1)
    else:
        diff_n = np.abs(diff)
        exact_n = np.abs(e)
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(e)), 1e-300))
    max_rel = float(np.max(diff_n) / max(float(np.max(exact_n)), 1e-300))
    return {"rel_l2_err": rel_l2, "max_rel_err": max_rel}


def verify_geometric_convergence(
    pde: NonClassicalPDESpec,
    orders: Sequence[int] = (4, 6, 8, 10, 12),
    *,
    offset: Sequence[float] | None = None,
    box_extent: float = 0.25,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify empirical error against the independent Cauchy analytic bound.

    Evaluates single-pair orthonormal M2L approximation error across *orders*
    on both interior points and worst-case cube-boundary/corner points (per the
    maximum / Green representation principle) at a worst-case admissible List-2
    offset, checks ``empirical_err(p) <= analytic_bound(p)`` strictly against
    the independent closed-form :func:`a_priori_error_bound`, and reports the
    log-linear empirical fit strictly as ``measured_decay_rate``.
    """
    off_arr = (
        pde.tightest_admissible_offset()
        if offset is None
        else np.asarray(offset, dtype=np.float64)
    )

    rng = np.random.default_rng(int(seed))
    # Combine interior points AND worst-case box boundary/corner points
    corners = np.array(
        [
            (sx, sy, sz)
            for sx in (-0.5, 0.5)
            for sy in (-0.5, 0.5)
            for sz in (-0.5, 0.5)
        ],
        dtype=np.float64,
    )
    face_centers = np.array(
        [
            (0.5, 0.0, 0.0),
            (-0.5, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, -0.5, 0.0),
            (0.0, 0.0, 0.5),
            (0.0, 0.0, -0.5),
        ],
        dtype=np.float64,
    )
    u_src = np.vstack(
        [corners, face_centers, rng.uniform(-0.48, 0.48, size=(24, 3))]
    )
    v_tgt = np.vstack(
        [corners, face_centers, rng.uniform(-0.48, 0.48, size=(24, 3))]
    )
    b_ext = float(box_extent)
    g_exact = _eval_kernel_block_matrix(
        pde, b_ext * (off_arr[None, :] + v_tgt), b_ext * u_src
    )
    dc = pde.n_components

    records: list[dict[str, Any]] = []
    off_key = (
        round(float(off_arr[0])),
        round(float(off_arr[1])),
        round(float(off_arr[2])),
    )
    d_sing, d_sing_lower = pde.analytic_singularity_distance(off_arr)
    rho_analytic = d_sing / max(pde.box_circumradius_metric(), 1e-300)

    for p_val in orders:
        p = int(p_val)
        bas = build_orthonormal_pde_basis(pde, p, box_extent=b_ext)
        t_dict, _ = _build_m2l_dict_for_basis(
            pde, bas, [off_key], box_extent=b_ext, use_b3_orbits=False
        )
        t_mat = t_dict[off_key]
        b_u = bas.eval_source(u_src)
        b_v = bas.eval_target(v_tgt)
        if dc == 1:
            g_app = (b_v @ t_mat) @ b_u.T
        else:
            bv_2d = b_v.reshape(-1, bas.n_modes)
            bu_2d = b_u.reshape(-1, bas.n_source_modes)
            g_app = (bv_2d @ t_mat) @ bu_2d.T
        rel_err = float(
            np.linalg.norm(g_app - g_exact)
            / max(float(np.linalg.norm(g_exact)), 1e-300)
        )
        # Also evaluate worst-case pointwise max relative error on boundary
        max_abs_err = float(np.max(np.abs(g_app - g_exact)))
        bound_rec = a_priori_error_bound(
            pde, p, offset=off_arr, box_extent=b_ext
        )
        analytic_bound = float(bound_rec["analytic_bound"])
        records.append(
            {
                "order": p,
                "n_modes": bas.n_modes,
                "rel_err": rel_err,
                "max_abs_err": max_abs_err,
                "analytic_bound": analytic_bound,
                "bound": analytic_bound,
                "bound_satisfied": bool(rel_err <= analytic_bound),
            }
        )

    ps = np.array([r["order"] for r in records], dtype=np.float64)
    log_e = np.log(np.maximum([r["rel_err"] for r in records], 1e-16))
    slope = float(np.polyfit(ps, log_e, 1)[0]) if len(records) >= 2 else 0.0
    measured_decay_rate = math.exp(slope)
    return {
        "pde_name": pde.name,
        "offset": [float(v) for v in off_arr],
        "box_extent": b_ext,
        "d_sing": d_sing,
        "d_sing_metric_lower": d_sing_lower,
        "rho_analytic": rho_analytic,
        "analytic_decay_factor": 1.0 / rho_analytic,
        "measured_decay_rate": measured_decay_rate,
        "all_bounds_satisfied": all(bool(r["bound_satisfied"]) for r in records),
        "records": records,
    }


def make_smooth_test_distribution(
    n_points: int,
    pde: NonClassicalPDESpec,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic 3D points in :math:`[-0.5, 0.5]^3` and charges."""
    rng = np.random.default_rng(int(seed))
    pts = rng.uniform(-0.495, 0.495, size=(int(n_points), 3))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    q0 = 1.0 + 0.5 * np.sin(4.0 * x - 3.0 * y + 2.0 * z)
    if pde.n_components == 1:
        return np.ascontiguousarray(pts), np.ascontiguousarray(q0)
    q1 = 0.7 + 0.4 * np.cos(3.0 * x + 2.0 * y - 4.0 * z)
    q2 = -0.5 + 0.6 * np.sin(2.0 * x + 5.0 * y + 3.0 * z)
    q_vec = np.column_stack([q0, q1, q2])
    return np.ascontiguousarray(pts), np.ascontiguousarray(q_vec)


def run_nonclassical_pde_comparison(
    pde: NonClassicalPDESpec,
    *,
    n_points: int = 4096,
    nlevels: int = 3,
    tol: float = 1e-9,
    order_ortho: int | None = None,
    p_ki: int | None = None,
    n_ref_targets: int = 256,
    seed: int = 42,
    include_kifmm: bool = True,
    include_dense_ortho: bool = False,
) -> dict[str, Any]:
    """Run an end-to-end apples-to-apples benchmark for one PDE and tolerance.

    Constructs ONE shared :class:`UniformOctree3D`, evaluates exact
    :func:`direct_evaluate_3d` reference on *n_ref_targets* stratified targets
    (or all targets when ``n_ref_targets >= n_points``), and runs both
    :class:`ProxySurfaceKIFMM3D` and :class:`OrthonormalPDEFMM3D` on the exact
    same points, charges, and octree.
    """
    pts, chg = make_smooth_test_distribution(n_points, pde, seed=seed)
    tree = build_uniform_octree_3d(
        pts, pde, nlevels=nlevels, root_center=(0.0, 0.0, 0.0), root_extent=1.0
    )

    if n_ref_targets >= n_points:
        ref_idx = np.arange(n_points, dtype=np.int64)
    else:
        step = max(1, n_points // int(n_ref_targets))
        ref_idx = np.arange(0, n_points, step, dtype=np.int64)[: int(n_ref_targets)]

    direct_res = direct_evaluate_3d(
        pts, chg, pde, target_indices=ref_idx, exclude_self=True
    )

    ortho_svd = OrthonormalPDEFMM3D(
        tree, pde, order=order_ortho, tol=tol, m2l_compression="svd"
    )
    res_ortho_svd = ortho_svd.evaluate(chg, exclude_self=True)
    err_ortho_svd = compute_potential_errors(
        res_ortho_svd.potential[ref_idx], direct_res.potential
    )

    out: dict[str, Any] = {
        "pde_name": pde.name,
        "n_points": int(n_points),
        "nlevels": int(nlevels),
        "tol": float(tol),
        "n_ref_targets": int(ref_idx.size),
        "direct": {
            "measured_subset_s": direct_res.elapsed_s,
            "estimated_full_n_s": direct_res.estimated_full_n_s,
        },
        "orthonormal_pde_svd": {
            "order": res_ortho_svd.order,
            "n_basis": res_ortho_svd.n_basis,
            "avg_svd_rank": ortho_svd.average_svd_rank(),
            "used_b3_orbits": ortho_svd.used_b3_orbits,
            "used_proxy_shell": ortho_svd.used_proxy_shell,
            "n_canonical_m2l_builds": ortho_svd.n_canonical_m2l_builds,
            "setup_s": res_ortho_svd.setup_s,
            "near_s": res_ortho_svd.near_s,
            "far_s": res_ortho_svd.far_s,
            "total_s": res_ortho_svd.total_s,
            "m2l_flops": res_ortho_svd.m2l_flops,
            **err_ortho_svd,
        },
    }

    if include_dense_ortho:
        ortho_dense = OrthonormalPDEFMM3D(
            tree, pde, order=ortho_svd.order, tol=tol, m2l_compression="dense"
        )
        res_ortho_d = ortho_dense.evaluate(chg, exclude_self=True)
        err_ortho_d = compute_potential_errors(
            res_ortho_d.potential[ref_idx], direct_res.potential
        )
        out["orthonormal_pde_dense"] = {
            "order": res_ortho_d.order,
            "n_basis": res_ortho_d.n_basis,
            "setup_s": res_ortho_d.setup_s,
            "near_s": res_ortho_d.near_s,
            "far_s": res_ortho_d.far_s,
            "total_s": res_ortho_d.total_s,
            "m2l_flops": res_ortho_d.m2l_flops,
            **err_ortho_d,
        }

    if include_kifmm:
        kifmm = ProxySurfaceKIFMM3D(tree, pde, p_ki=p_ki, tol=tol)
        res_ki = kifmm.evaluate(chg, exclude_self=True)
        err_ki = compute_potential_errors(
            res_ki.potential[ref_idx], direct_res.potential
        )
        out["kifmm"] = {
            "baseline_kind": "internal_ybz_kifmm",
            "p_ki": kifmm.p_ki,
            "n_basis": res_ki.n_basis,
            "setup_s": res_ki.setup_s,
            "near_s": res_ki.near_s,
            "far_s": res_ki.far_s,
            "total_s": res_ki.total_s,
            "m2l_flops": res_ki.m2l_flops,
            **err_ki,
        }
        out["basis_comparison"] = basis_dimension_comparison(
            pde, res_ortho_svd.order, kifmm.p_ki
        )
        out["speedups_vs_kifmm"] = {
            "far_speedup": float(res_ki.far_s / max(res_ortho_svd.far_s, 1e-12)),
            "total_speedup": float(
                res_ki.total_s / max(res_ortho_svd.total_s, 1e-12)
            ),
            "m2l_flop_reduction": float(
                res_ki.m2l_flops / max(float(res_ortho_svd.m2l_flops), 1.0)
            ),
            "basis_reduction": float(
                res_ki.n_basis / max(float(res_ortho_svd.n_basis), 1.0)
            ),
        }

    return out


__all__ = [
    "DEFAULT_ADVECTION_DRIFT",
    "DEFAULT_ANISOTROPIC_EIGENVALUES",
    "DEFAULT_MODIFIED_BIHARMONIC_KAPPA",
    "DEFAULT_NAVIER_MU",
    "DEFAULT_NAVIER_NU",
    "DirectEvalResult",
    "LevelInteractionList",
    "NonClassicalFMMResult",
    "NonClassicalPDESpec",
    "OrthonormalPDEBasis",
    "OrthonormalPDEFMM3D",
    "ProxySurfaceKIFMM3D",
    "UniformOctree3D",
    "VectorLegendrePDEBasis",
    "a_priori_error_bound",
    "b3_canonical_orbit",
    "basis_dimension_comparison",
    "build_navier_orthonormal_basis",
    "build_orthonormal_pde_basis",
    "build_uniform_octree_3d",
    "compute_potential_errors",
    "direct_evaluate_3d",
    "eval_navier_orthonormal_basis",
    "kifmm_cube_surface_points",
    "make_advection_diffusion_pde",
    "make_anisotropic_diffusion_pde",
    "make_biharmonic_pde",
    "make_modified_biharmonic_pde",
    "make_navier_elasticity_pde",
    "make_smooth_test_distribution",
    "run_nonclassical_pde_comparison",
    "select_kifmm_order",
    "select_orthonormal_order",
    "verify_geometric_convergence",
]
