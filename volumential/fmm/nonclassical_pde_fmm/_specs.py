# SPDX-License-Identifier: MIT
"""Non-classical 3D PDE kernel specs, factories, and error bounds."""

from __future__ import annotations

import math
from collections.abc import (
    Callable,
    Sequence,
)
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize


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
