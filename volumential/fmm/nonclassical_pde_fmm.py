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
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander

from volumential.fmm.taylor_m2l.basis import _canonical_full_multi_indices
from volumential.fmm.taylor_m2l.legendre_basis import (
    LegendreBasisSpec,
    _qr_nullspace_trailing,
    adjoint_pde_terms,
    build_legendre_all_orthant_m2m,
    build_legendre_pde_basis,
    eval_legendre_basis,
    legendre_shift_matrix_1d,
)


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
    metadata: dict[str, Any] | None = None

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

    def _eval_aniso(disp: np.ndarray) -> np.ndarray:
        quad = np.einsum("...i,ij,...j->...", disp, a_inv, disp)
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

    def _eval_advdiff(disp: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(disp, axis=-1)
        br = np.einsum("...i,i->...", disp, b_vec)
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


def a_priori_error_bound(
    pde: NonClassicalPDESpec,
    order: int,
    *,
    constant: float = 1.0,
) -> dict[str, float | int]:
    """Return the a priori geometric approximation bound :math:`C \\rho^{p+1}`.

    For a well-separated pair of 3D boxes under admissibility ratio
    :math:`\\rho = \\rho_{\\text{eff}} < 1` (:math:`\\sqrt{3}/3` for
    isotropic admissibility and :math:`\\rho_A` in the :math:`A^{-1}`-metric
    for rotated anisotropic diffusion), projecting the smooth far-field Green's
    function onto the orthonormal PDE-conforming subspace of degree :math:`p`
    satisfies :math:`\\|G - G_p\\| \\le C \\rho^{p + 1}` with basis dimension
    :math:`N_{\\text{PDE}}(p) = O(p^2)` rather than :math:`O(p^3)`.
    """
    p = int(order)
    rho = pde.admissibility_ratio_rho()
    bound = float(constant) * (rho ** (p + 1))
    dc = int(pde.n_components)
    m = int(pde.pde_order)
    n_pde = dc * (math.comb(p + 3, 3) - (math.comb(p - m + 3, 3) if p >= m else 0))
    return {
        "order": p,
        "n_pde_basis": n_pde,
        "rho": rho,
        "constant": float(constant),
        "error_bound": bound,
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
    ``ax``. The transpose ``T_m2m[oct_id].T`` is the exact L2L matrix.
    """
    p = basis.order
    nf = basis.n_full_scalar
    nm = basis.n_modes
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    s_pos = legendre_shift_matrix_1d(p, p, half_sign=1.0)
    s_neg = legendre_shift_matrix_1d(p, p, half_sign=-1.0)

    out = np.empty((8, nm, nm), dtype=np.float64)
    for oct_id in range(8):
        s_axes = [s_neg if ((oct_id >> ax) & 1) else s_pos for ax in range(3)]
        t_oct = np.zeros((nm, nm), dtype=np.float64)
        for comp in range(3):
            qc = basis.q_mat[comp * nf : (comp + 1) * nf, :]
            tc = np.zeros((p + 1, p + 1, p + 1, nm), dtype=np.float64)
            tc[fi[:, 0], fi[:, 1], fi[:, 2], :] = qc
            t1 = np.einsum("ai,abgm->ibgm", s_axes[0], tc, optimize=True)
            t2 = np.einsum("bj,ibgm->ijgm", s_axes[1], t1, optimize=True)
            t3 = np.einsum("gk,ijgm->ijkm", s_axes[2], t2, optimize=True)
            sq = t3[fi[:, 0], fi[:, 1], fi[:, 2], :]
            t_oct += qc.T @ sq
        out[oct_id] = t_oct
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
        return eval_legendre_basis(self.target_basis, pts)

    def eval_source(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate source basis at dimensionless coordinates ``pts (N, 3)``."""
        if isinstance(self.source_basis, VectorLegendrePDEBasis):
            return eval_navier_orthonormal_basis(self.source_basis, pts)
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


def _build_pde_collocation(
    basis_obj: LegendreBasisSpec | VectorLegendrePDEBasis,
    pde_order: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return minimal-point well-conditioned face collocation ``(pts, V_pinv)``.

    Uses a tight 1-shell Gauss--Legendre cube-face grid for 2nd-order PDEs and
    a tight 2-shell grid for 4th-order PDEs, keeping the collocation node count
    :math:`\\approx 1.5\\text{--}2.5 \\times N_{\\text{modes}}` for fast
    :math:`O(p^4)` M2L setup while ensuring :math:`\\kappa_2(V) \\le 10^7`.
    """
    p = int(basis_obj.order)
    is_vec = isinstance(basis_obj, VectorLegendrePDEBasis)
    n_scalar_2 = (p + 1) * (p + 1)
    m_out_base = max(math.ceil(math.sqrt(n_scalar_2 / 6.0)) + 1, 4)

    candidates: list[tuple[int, int]] = []
    if pde_order == 2:
        # 1-shell outer face grid first (fast and exact for 2nd-order PDEs),
        # escalating to a small inner shell only if conditioning requires it.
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
            v_raw = eval_navier_orthonormal_basis(basis_obj, pts)  # (Nc, 3, nm)
            v_mat = v_raw.reshape(-1, basis_obj.n_modes)
        else:
            v_mat = eval_legendre_basis(basis_obj, pts)
        if v_mat.shape[0] < basis_obj.n_modes:
            continue
        u_s, s_s, vh_s = np.linalg.svd(v_mat, full_matrices=False)
        if s_s.size == basis_obj.n_modes and float(s_s[-1]) >= 1e-3 * max(
            float(s_s[0]), 1e-300
        ):
            v_pinv = np.ascontiguousarray(
                (vh_s.T / s_s[None, :]) @ u_s.T, dtype=np.float64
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
        v_raw = eval_navier_orthonormal_basis(basis_obj, pts)
        v_mat = v_raw.reshape(-1, basis_obj.n_modes)
        w_rep = np.repeat(w_all, 3)
        v_pinv = np.ascontiguousarray(v_mat.T * w_rep[None, :], dtype=np.float64)
    else:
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
                "p_ki": self.p_ki,
                "n_surf_pts": self.n_surf_pts,
                "two_shell": bool(pde.pde_order == 4 and self.two_shell_for_order4),
                "reg": self.reg,
            },
        )


# ---------------------------------------------------------------------------
# 8. Our Method — Unified PDE-Conforming Orthonormal-Basis FMM
# ---------------------------------------------------------------------------


def _classify_cone_3d(off: tuple[int, int, int]) -> int:
    """Classify a 3D List-2 integer offset into one of 6 half-space cones."""
    dx, dy, dz = off
    adx, ady, adz = abs(dx), abs(dy), abs(dz)
    if adz >= ady and adz >= adx:
        return 0 if dz > 0 else 1
    if ady >= adx:
        return 2 if dy > 0 else 3
    return 4 if dx > 0 else 5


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


def _build_m2l_dict_for_basis(
    pde: NonClassicalPDESpec,
    basis: OrthonormalPDEBasis,
    offsets: Sequence[tuple[int, int, int]],
    box_extent: float,
) -> dict[tuple[int, int, int], np.ndarray]:
    """Build exact M2L matrices in the orthonormal PDE basis via face collocation."""
    pts_t, v_pinv_t = _build_pde_collocation(basis.target_basis, pde.pde_order)
    same_basis = basis.source_basis is basis.target_basis
    if same_basis:
        pts_s, v_pinv_s = pts_t, v_pinv_t
    else:
        pts_s, v_pinv_s = _build_pde_collocation(basis.source_basis, pde.pde_order)
    v_pinv_s_t = np.ascontiguousarray(v_pinv_s.T, dtype=np.float64)
    b_ext = float(box_extent)
    use_sym = pde.is_self_adjoint and same_basis
    t_dict: dict[tuple[int, int, int], np.ndarray] = {}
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
    return t_dict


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
    8-orthant M2M/L2L translations, and either 6-cone SVD-compressed or
    offset-batched dense BLAS M2L translations on the exact same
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
        t_dict = _build_m2l_dict_for_basis(
            pde, bas, sorted(all_offs), box_extent=1.0
        )
        if self.m2l_compression == "dense":
            self._unit_m2l_dense = t_dict
        else:
            cones: dict[int, dict[tuple[int, int, int], np.ndarray]] = {}
            for off, mat in t_dict.items():
                cones.setdefault(_classify_cone_3d(off), {})[off] = mat
            self._unit_m2l_cones = {
                cid: _compress_cone_m2l_svd(sub_d, self.tol)
                for cid, sub_d in cones.items()
            }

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
            t_dict = _build_m2l_dict_for_basis(
                pde, bas_l, offs_l, box_extent=self.tree.level_extents[lev]
            )
            m2l_dense: dict[tuple[int, int, int], np.ndarray] | None = None
            m2l_cones: dict[int, _ConeSVDM2L] | None = None
            if self.m2l_compression == "dense":
                m2l_dense = t_dict
            else:
                cones: dict[int, dict[tuple[int, int, int], np.ndarray]] = {}
                for off, mat in t_dict.items():
                    cones.setdefault(_classify_cone_3d(off), {})[off] = mat
                m2l_cones = {
                    cid: _compress_cone_m2l_svd(sub_d, self.tol)
                    for cid, sub_d in cones.items()
                }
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
    """Numerically verify :math:`O(\\rho^p)` convergence of the PDE basis.

    Tests single-pair M2L approximation error across *orders* on a worst-case
    admissible List-2 offset, fits the empirical geometric convergence factor
    :math:`\\hat{\\rho}`, and compares against :func:`a_priori_error_bound`.
    """
    if offset is None:
        if pde.metric_inv is None:
            off_arr = np.array([2.0, 0.0, 0.0], dtype=np.float64)
        else:
            # Find the tightest admissible List-2 offset in the PDE metric
            r_a = pde.box_circumradius_metric()
            max_k = max(3, math.ceil(pde.mac_ratio * r_a * 3.0) + 2)
            best_da = float("inf")
            off_arr = np.array([2.0, 0.0, 0.0], dtype=np.float64)
            for dx in range(-max_k, max_k + 1):
                for dy in range(-max_k, max_k + 1):
                    for dz in range(-max_k, max_k + 1):
                        cand = np.array([dx, dy, dz], dtype=np.float64)
                        if pde.is_well_separated(cand):
                            da = math.sqrt(float(cand @ pde.metric_inv @ cand))
                            if da < best_da:
                                best_da = da
                                off_arr = cand
    else:
        off_arr = np.asarray(offset, dtype=np.float64)

    rng = np.random.default_rng(int(seed))
    u_src = rng.uniform(-0.48, 0.48, size=(32, 3))
    v_tgt = rng.uniform(-0.48, 0.48, size=(32, 3))
    b_ext = float(box_extent)
    g_exact = _eval_kernel_block_matrix(
        pde, b_ext * (off_arr[None, :] + v_tgt), b_ext * u_src
    )
    dc = pde.n_components

    records: list[dict[str, float | int]] = []
    off_key = (
        round(float(off_arr[0])),
        round(float(off_arr[1])),
        round(float(off_arr[2])),
    )
    for p_val in orders:
        p = int(p_val)
        bas = build_orthonormal_pde_basis(pde, p, box_extent=b_ext)
        t_mat = _build_m2l_dict_for_basis(pde, bas, [off_key], box_extent=b_ext)[
            off_key
        ]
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
        records.append(
            {
                "order": p,
                "n_modes": bas.n_modes,
                "rel_err": rel_err,
                "bound": a_priori_error_bound(pde, p)["error_bound"],
            }
        )

    ps = np.array([r["order"] for r in records], dtype=np.float64)
    log_e = np.log(np.maximum([r["rel_err"] for r in records], 1e-16))
    slope = float(np.polyfit(ps, log_e, 1)[0]) if len(records) >= 2 else 0.0
    empirical_rho = math.exp(slope)
    return {
        "pde_name": pde.name,
        "offset": [float(v) for v in off_arr],
        "box_extent": b_ext,
        "theoretical_rho": pde.admissibility_ratio_rho(),
        "empirical_rho": empirical_rho,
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
